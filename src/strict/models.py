import sys

import pandas as pd

from src.common.metrics import load, metric, scale
from src.tabular.listwise import listwise
from src.tabular.models import BATCH, PAST, fit, predict

BLOCKS = {
    "current": ["lex", "emb", "near"],
    "text": [],
    "earlier": ["causal"],
    "bm25": ["causal", "lex"],
    "bert": ["causal", "emb"],
    "combined": ["causal", "lex", "emb"],
    "neighbors": ["causal", "lex", "emb", "near"],
    "history_knn": ["causal", "lex", "emb", "near", "memory"],
}
SOFT = ["current", "combined", "neighbors", "history_knn"]


def matrix(days, method):
    d = load(days).drop(columns=BATCH + PAST)
    for prefix in BLOCKS[method]:
        block = pd.concat(
            [pd.read_parquet(f"cache/{prefix}{day}.parquet") for day in days], ignore_index=True
        )
        assert len(block) == len(d) and not set(block).intersection(d)
        d = pd.concat([d, block.astype("float32")], axis=1)
    return d


def train_model(d, objective):
    if objective == "soft":
        return listwise(d)
    return fit(d, "all")


def evaluate(day, method):
    days = range(day - 1)
    train = matrix(days, method)
    val = matrix([day], method)
    scores = {}
    if method == "text":
        scores["pctr"] = val.pctr
    if method == "bm25":
        scores["bm25_only"] = val.bm25
    if method == "bert":
        scores["cosine_only"] = val.cosine
    for objective in ["binary", "soft"] if method in SOFT else ["binary"]:
        model = train_model(train, objective)
        name = method if objective == "binary" else method + "_soft"
        scores[name] = predict(model, val, "all")
    if method in SOFT:
        scores[method + "_mix"] = (
            scale(val, scores[method]) + scale(val, scores[method + "_soft"])
        ) / 2
    pd.DataFrame(scores).to_parquet(f"cache/safe_{method}_{day}.parquet", index=False)
    report = pd.DataFrame({k: metric(val, s) for k, s in scores.items()})
    report.to_parquet(f"results/strict/safe_{method}_{day}.parquet", index=False)
    print(day, report.mean().round(7).to_dict(), flush=True)


if __name__ == "__main__":
    for day in [2, 3, 4]:
        for method in sys.argv[1:] or BLOCKS:
            evaluate(day, method)
