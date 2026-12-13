import sys

import pandas as pd

from src.common.metrics import load, metric, scale
from src.tabular.listwise import listwise
from src.tabular.models import BATCH, PAST, fit, predict


def extend(frame, days):
    delta = pd.concat([pd.read_parquet(f"cache/delta{i}.parquet") for i in days], ignore_index=True)
    return pd.concat([frame, delta], axis=1)


def inputs(frame, name):
    if name == "earlier":
        drop = (
            BATCH
            + PAST
            + ["next_gap", "next_diff", "next_rel", "dispersion", "abs_delta", "pct_change"]
        )
        return frame.drop(columns=drop)
    return frame


def fit_dynamic(d, name):
    if name == "dynamic_soft":
        return listwise(d)
    return fit(inputs(d, name), "all")


def forecast(model, d, name):
    return predict(model, inputs(d, name), "all")


if __name__ == "__main__":
    for day in map(int, sys.argv[1:]):
        train = extend(load(range(day)), range(day))
        val = extend(load([day]), [day])
        scores = {}
        for name in ["earlier", "dynamic", "dynamic_soft"]:
            model = fit_dynamic(train, name)
            scores[name] = forecast(model, val, name)
            print(day, name, metric(val, scores[name]).mean(), flush=True)
        scores["dynamic_mix"] = 0.5 * (
            scale(val, scores["dynamic"]) + scale(val, scores["dynamic_soft"])
        )
        pd.DataFrame(scores).to_parquet(f"cache/dynamic{day}.parquet", index=False)
        pd.DataFrame({k: metric(val, v) for k, v in scores.items()}).to_parquet(
            f"results/tabular/dynamic{day}.parquet", index=False
        )
        del train, val
