import gc
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common.metrics import load, metric, scale, weights

BATCH = ["appearances", "pctr_vs_item", "appearances_pct"]
PAST = ["prior_n", "prior_gain", "prior_rate"]
MODELS = ["basic", "context", "personal", "text", "all", "lambda", "xendcg", "cat", "contact"]
TEXT = [
    "query_length",
    "title_length",
    "word_coverage",
    "prefix_coverage",
    "phrase_match",
    "matching_numbers",
    "same_title",
    "title_chars",
    "query_chars",
    "title_clean",
    "jaccard",
    "trigram_recall",
    "trigram_iou",
    "missing_codes",
    "extra_codes",
    "starts",
    "exact",
    "caps",
    "bang",
    "hidden",
    "trigram_iou_pct",
    "word_coverage_pct",
]


def columns(d, name):
    if name == "basic":
        return ["pctr", "category", "price", "item_age_days"]
    exclude = ["group", "target"]
    if name in ["context", "personal", "text", "cat", "lambda", "xendcg", "contact"]:
        exclude += BATCH + PAST
    if name in ["context", "personal"]:
        exclude += TEXT
    if name == "context":
        exclude += [c for c in d if "user" in c] + [
            "same_interest",
            "last_seen",
            "history_fraction",
        ]
    return [c for c in d if c not in exclude]


def fit(d, name):
    x = d[columns(d, name)]
    y = d.target.to_numpy()
    if name == "cat":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=145,
            depth=6,
            learning_rate=0.095,
            random_seed=42,
            thread_count=5,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, (y > 0).astype(int), sample_weight=weights(d) * np.maximum(1, y))
        return model
    params = dict(
        objective="binary",
        learning_rate=0.065,
        num_leaves=17,
        min_data_in_leaf=200,
        lambda_l2=3,
        feature_fraction=0.88,
        max_bin=95,
        num_threads=5,
        verbosity=-1,
        seed=42,
        force_col_wise=True,
        deterministic=True,
    )
    kwargs = {}
    rounds = 95
    if name in ["lambda", "xendcg"]:
        params.update(
            objective="lambdarank" if name == "lambda" else "rank_xendcg",
            label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=13,
        )
        kwargs["group"] = np.bincount(d.group)
        label = y if name == "lambda" else np.where(y == 3, 2, y)
    else:
        label = (y > 0).astype(int)
        kwargs["weight"] = weights(d) * np.maximum(y, 1)
        if name == "contact":
            label = (y == 3).astype(int)
            params.update(num_leaves=7, min_data_in_leaf=450)
            rounds = 55
            kwargs["weight"] = weights(d)
    dataset = lgb.Dataset(
        x, label=label.astype("float32"), categorical_feature=["category"], **kwargs
    )
    return lgb.train(params, dataset, num_boost_round=rounds)


def predict(model, d, name):
    x = d[columns(d, name)]
    if name == "cat":
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=5)
    return model.predict(x, raw_score=True, num_threads=5)


def blend(d, scores):
    z = {name: scale(d, s) for name, s in scores.items()}
    avg = (z["text"] + z["cat"] + z["lambda"] + z["xendcg"]) / 4
    return dict(
        mean=avg,
        click_mix=0.45 * z["text"] + 0.35 * z["cat"] + 0.2 * z["all"],
        hybrid=0.75 * avg + 0.15 * z["all"] + 0.1 * z["pctr"],
        two_stage=0.94 * avg + 0.06 * z["contact"],
    )


def evaluate(day):
    train = load(range(day))
    val = load([day])
    scores = {"pctr": val.pctr.to_numpy()}
    for name in MODELS:
        model = fit(train, name)
        scores[name] = predict(model, val, name)
        print(day, name, metric(val, scores[name]).mean(), flush=True)
        del model
        gc.collect()
    scores.update(blend(val, scores))
    pd.DataFrame(scores).to_parquet(f"cache/scores{day}.parquet", index=False)
    report = pd.DataFrame({k: metric(val, v) for k, v in scores.items()})
    report.to_parquet(f"results/tabular/ndcg{day}.parquet", index=False)
    print(report.mean().sort_values(), flush=True)


if __name__ == "__main__":
    for day in sys.argv[1:]:
        evaluate(int(day))
