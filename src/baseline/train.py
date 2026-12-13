import argparse
import json
from pathlib import Path

import lightgbm as lgb

from src.baseline.features import data_path, features, ndcg, read_data


def fit(x, d, rounds):
    groups = d.groupby("search_id", sort=False).size().to_numpy()
    cats = [c for c in ["category", "location_id"] if c in x]
    dataset = lgb.Dataset(x, label=d.target, group=groups, categorical_feature=cats)
    params = dict(
        objective="lambdarank",
        label_gain=[0, 1, 2, 3],
        learning_rate=0.045,
        num_leaves=23,
        min_data_in_leaf=150,
        verbosity=-1,
        num_threads=6,
        seed=42,
        deterministic=True,
        force_col_wise=True,
        lambdarank_truncation_level=13,
    )
    return lgb.train(params, dataset, num_boost_round=rounds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="models/lambdarank.txt")
    args = parser.parse_args()
    d = read_data(data_path(args.data, "train"), training=True)
    valid = d.day == d.day.max()
    val = d.loc[valid]
    results = [{"stage": "pctr", "rounds": 0, "ndcg": ndcg(val, val.pctr)}]
    print(results[-1], flush=True)
    for stage in ["basic", "full"]:
        x = features(d, stage)
        model = fit(x.loc[~valid], d.loc[~valid], 160)
        for rounds in [40, 80, 160]:
            scores = model.predict(x.loc[valid], num_iteration=rounds, num_threads=6)
            results.append(dict(stage=stage, rounds=rounds, ndcg=ndcg(val, scores)))
            print(results[-1], flush=True)
    best = max(results, key=lambda exp: exp["ndcg"])
    if best["stage"] != "pctr":
        fit(features(d, best["stage"]), d, best["rounds"]).save_model(args.model)
    meta = dict(
        best=best,
        validation_day=int(val.day.max()),
        validation_searches=val.search_id.nunique(),
        experiments=results,
    )
    Path("results/baseline/metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
