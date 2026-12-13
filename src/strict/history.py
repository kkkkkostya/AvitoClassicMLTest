import pandas as pd

from src.strict.bm25 import DAYS


def build(day):
    raw = pd.read_parquet(
        f"cache/day{day}.parquet", columns=["search_id", "item_id", "item_age_days", "pctr"]
    )
    keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=["search_id", "item_id"])
    x = previous(raw, keys)
    x.astype("float32").to_parquet(f"cache/causal{day}.parquet", index=False)
    print(day, flush=True)


def previous(raw, keys):
    repeat = raw[raw.item_id.duplicated(keep=False)]
    events = repeat.groupby(["item_id", "item_age_days"], sort=True).pctr.mean().reset_index()
    prev = events.groupby("item_id", sort=False)[["item_age_days", "pctr"]].shift()
    events["prev_gap"] = events.item_age_days - prev.item_age_days
    events["prev_value"] = prev.pctr
    match = raw.loc[raw.search_id.isin(keys.search_id)].reset_index(drop=True)
    assert match[["search_id", "item_id"]].equals(keys)
    match = match.merge(
        events.drop(columns="pctr"),
        how="left",
        on=["item_id", "item_age_days"],
        validate="m:1",
        sort=False,
    )
    x = match[["prev_gap"]].copy()
    x["prev_diff"] = match.prev_value - match.pctr
    x["prev_rel"] = x.prev_diff / (0.01 + match.pctr)
    return x


if __name__ == "__main__":
    for day in DAYS:
        build(day)
