import numpy as np
import pandas as pd

from src.common.metrics import load, metric, scale
from src.tabular.item_dynamics import deltas
from src.tabular.temporal import extend, fit_dynamic, forecast


def thin():
    raw = pd.read_parquet(
        "cache/day4.parquet", columns=["item_id", "item_age_days", "pctr", "search_id"]
    )
    keys = pd.read_parquet("cache/keys4.parquet", columns=["search_id"])
    d = load([4])
    bucket = pd.util.hash_pandas_object(raw.search_id, index=False) % 3
    changes = []
    for _, part in raw.groupby(bucket):
        mask = keys.search_id.isin(part.search_id)
        block = deltas(part, keys[mask])
        match = part[part.search_id.isin(keys.loc[mask, "search_id"])]
        assert np.array_equal(match.search_id, keys.loc[mask, "search_id"])
        block.index = keys.index[mask]
        group = part.groupby("item_id", sort=False).pctr
        d.loc[mask, "appearances"] = (
            group.transform("size").loc[match.index].to_numpy(dtype="float32")
        )
        d.loc[mask, "pctr_vs_item"] = (
            match.pctr - group.transform("mean").loc[match.index]
        ).to_numpy(dtype="float32")
        changes.append(block)
    d["appearances_pct"] = d.groupby("group").appearances.rank(pct=True).astype("float32")
    return pd.concat([d, pd.concat(changes).sort_index()], axis=1)


if __name__ == "__main__":
    val = thin()
    train = extend(load(range(4)), range(4))
    scores = []
    for name in ["dynamic", "dynamic_soft"]:
        model = fit_dynamic(train, name)
        scores.append(scale(val, forecast(model, val, name)))
    report = pd.read_parquet("results/tabular/dynamic4.parquet")[["dynamic_mix"]]
    report["third"] = metric(val, np.mean(scores, axis=0))
    report["pctr"] = metric(val, val.pctr)
    report["repeat_share"] = (val.appearances > 1).mean()
    report.to_csv("results/tabular/stress.csv", index=False)
    print(report.mean(), flush=True)
