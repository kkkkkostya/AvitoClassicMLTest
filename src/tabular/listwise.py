import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common.metrics import load, metric, scale, weights
from src.tabular.models import BATCH, PAST, columns, fit, predict


def listwise(d):
    group = d.group.to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    gain = d.target.to_numpy() * weights(d)
    mass = np.bincount(group, weights=gain)[group]

    def loss(raw, dataset):
        exp = np.exp(raw - np.maximum.reduceat(raw, start)[group])
        prob = exp / np.bincount(group, weights=exp)[group]
        return mass * prob - gain, np.maximum(mass * prob * (1 - prob), 1e-6)

    ds = lgb.Dataset(d[columns(d, "all")], label=d.target, categorical_feature=["category"])
    params = dict(
        objective=loss,
        learning_rate=0.06,
        num_leaves=15,
        min_data_in_leaf=200,
        lambda_l2=4,
        max_bin=95,
        feature_fraction=0.9,
        num_threads=5,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        seed=19,
    )
    return lgb.train(params, ds, num_boost_round=110)


def restricted(d, name):
    if name == "past":
        return d.drop(columns=BATCH)
    if name == "batch":
        return d.drop(columns=PAST)
    return d


def train_extra(d, name):
    return listwise(d) if name == "softmax" else fit(restricted(d, name), "all")


def extra_predict(model, d, name):
    return predict(model, restricted(d, name), "all")


def combine(d, s):
    z = {k: scale(d, s[k]) for k in ["all", "softmax", "cat", "xendcg", "batch", "past"]}
    return dict(
        duo=0.5 * (z["all"] + z["softmax"]),
        diverse=0.35 * z["all"] + 0.35 * z["softmax"] + 0.2 * z["cat"] + 0.1 * z["xendcg"],
        robust=0.3 * z["batch"] + 0.3 * z["past"] + 0.2 * z["cat"] + 0.2 * z["softmax"],
    )


if __name__ == "__main__":
    for day in map(int, sys.argv[1:]):
        train = load(range(day))
        val = load([day])
        scores = pd.read_parquet(f"cache/scores{day}.parquet")
        for name in ["batch", "past", "softmax"]:
            model = train_extra(train, name)
            scores[name] = extra_predict(model, val, name)
            print(day, name, metric(val, scores[name]).mean(), flush=True)
        for k, v in combine(val, scores).items():
            scores[k] = v
            print(day, k, metric(val, v).mean(), flush=True)
        scores.to_parquet(f"cache/complete{day}.parquet", index=False)
        pd.DataFrame({k: metric(val, v) for k, v in scores.items()}).to_parquet(
            f"results/tabular/complete{day}.parquet", index=False
        )
