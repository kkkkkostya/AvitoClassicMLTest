import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.common.features import KEYS, data_path
from src.common.metrics import load, scale
from src.common.pack_submission import align_predictions, pack_submission
from src.tabular.listwise import extra_predict, train_extra
from src.tabular.models import fit, predict
from src.tabular.temporal import extend, fit_dynamic, forecast

DYNAMIC = ["earlier", "dynamic", "dynamic_soft"]
MIX = {
    "dynamic_mix": dict(dynamic=0.5, dynamic_soft=0.5),
    "mean": dict(text=0.25, cat=0.25, **{"lambda": 0.25}, xendcg=0.25),
    "click_mix": dict(text=0.45, cat=0.35, all=0.2),
    "hybrid": {
        "text": 0.1875,
        "cat": 0.1875,
        "lambda": 0.1875,
        "xendcg": 0.1875,
        "all": 0.15,
        "pctr": 0.1,
    },
    "two_stage": {"text": 0.235, "cat": 0.235, "lambda": 0.235, "xendcg": 0.235, "contact": 0.06},
    "duo": dict(all=0.5, softmax=0.5),
    "diverse": dict(all=0.35, softmax=0.35, cat=0.2, xendcg=0.1),
    "robust": dict(batch=0.3, past=0.3, cat=0.2, softmax=0.2),
}
EXTRA = ["batch", "past", "softmax"]


def results(day):
    return pd.concat(
        [
            pd.read_parquet(f"results/tabular/{kind}{day}.parquet")
            for kind in ["complete", "dynamic"]
        ],
        axis=1,
    )


def selection():
    dev = pd.concat([results(i) for i in [2, 3]])
    winner = dev.mean().idxmax()
    return dict(name=winner, components=MIX.get(winner, {winner: 1.0}))


def train():
    config = selection()
    print(config, flush=True)
    d = load(range(5))
    if set(config["components"]).intersection(DYNAMIC):
        d = extend(d, range(5))
    importance = []
    for name in config["components"]:
        if name == "pctr":
            continue
        if name in DYNAMIC:
            model = fit_dynamic(d, name)
        elif name in EXTRA:
            model = train_extra(d, name)
        else:
            model = fit(d, name)
        if name == "cat":
            model.save_model("models/cat.cbm")
            names, gains = model.feature_names_, model.feature_importances_
        else:
            model.save_model(f"models/{name}.txt")
            names, gains = model.feature_name(), model.feature_importance("gain")
        importance.append(pd.DataFrame(dict(model=name, feature=names, share=gains / gains.sum())))
        print(name, flush=True)
    if importance:
        pd.concat(importance).to_csv("results/tabular/importance.csv", index=False)
    Path("results/tabular/selection.json").write_text(json.dumps(config, indent=2))


def score(data):
    config = json.loads(Path("results/tabular/selection.json").read_text())
    models = {}
    for name in config["components"]:
        if name == "cat":
            from catboost import CatBoostClassifier

            models[name] = CatBoostClassifier().load_model("models/cat.cbm")
        elif name != "pctr":
            models[name] = lgb.Booster(model_file=f"models/{name}.txt")
    parts = []
    for day in range(8, 13):
        d = load([day])
        if set(models).intersection(DYNAMIC):
            d = extend(d, [day])
        keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=KEYS)
        keys["score"] = 0.0
        for name, w in config["components"].items():
            if name == "pctr":
                raw = d.pctr.to_numpy()
            elif name in DYNAMIC:
                raw = forecast(models[name], d, name)
            elif name in EXTRA:
                raw = extra_predict(models[name], d, name)
            else:
                raw = predict(models[name], d, name)
            keys["score"] += w * (scale(d, raw) if len(config["components"]) > 1 else raw)
        parts.append(keys)
    template = pd.read_csv(data_path(data, "sample_submission"), usecols=KEYS, dtype=str)
    answer = align_predictions(template, pd.concat(parts, ignore_index=True))
    answer.to_csv("submissions/tabular.csv", index=False)
    test = pd.read_csv(data_path(data, "test"), usecols=KEYS, dtype=str)
    packed = pack_submission(align_predictions(test, answer))
    Path("submissions/tabular-top10.txt").write_text(packed, encoding="ascii")
    print(len(answer), answer.search_id.nunique(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    if args.mode == "train":
        train()
    else:
        score(args.data)
