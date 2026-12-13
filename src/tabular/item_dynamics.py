import pandas as pd

DAYS = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]


def deltas(d, keys):
    rep = d[d.item_id.duplicated(keep=False)].sort_values(["item_id", "item_age_days"])
    g = rep.groupby("item_id", sort=False)
    pairs = pd.DataFrame(index=rep.index)
    for name, step in [("prev", 1), ("next", -1)]:
        gap = (rep.item_age_days - g.item_age_days.shift(step)).abs()
        diff = g.pctr.shift(step) - rep.pctr
        
        pairs[name + "_gap"] = gap.where(gap > 0)
        pairs[name + "_diff"] = diff.where(gap > 0)
        pairs[name + "_rel"] = pairs[name + "_diff"] / (0.01 + rep.pctr)
    pairs["dispersion"] = g.pctr.transform("max") - g.pctr.transform("min")
    pairs["abs_delta"] = (rep.pctr - g.pctr.transform("mean")).abs()
    pairs["pct_change"] = pairs.abs_delta / (rep.pctr + 0.01)
    out = pairs.reindex(d.index[d.search_id.isin(keys.search_id)]).reset_index(drop=True)
    assert len(out) == len(keys)
    return out.astype("float32")


if __name__ == "__main__":
    for day in DAYS:
        d = pd.read_parquet(
            f"cache/day{day}.parquet", columns=["item_id", "item_age_days", "pctr", "search_id"]
        )
        keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=["search_id"])
        deltas(d, keys).to_parquet(f"cache/delta{day}.parquet", index=False)
