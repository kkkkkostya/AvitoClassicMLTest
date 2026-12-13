from functools import lru_cache

import numpy as np
import pandas as pd

from src.common.features import features, tokens


@lru_cache(maxsize=50000)
def parts(s):
    words = tokens(s)
    flat = "".join(words)
    grams = {flat[i : i + 3] for i in range(len(flat) - 2)}
    numbers = {w for w in words if any(c.isdigit() for c in w)}
    return flat, grams, numbers, set(words)


def text_match(q, t):
    a, left, nums, words = parts(q)
    b, right, other, title = parts(t)
    common = len(left & right)
    return (
        len(t),
        len(a),
        len(b),
        len(words & title) / max(1, len(words | title)),
        common / max(1, len(left)),
        common / max(1, len(left | right)),
        len(nums - other),
        len(other - nums),
        int(bool(a) and b.startswith(a)),
        int(bool(a) and a == b),
        sum(c.isupper() for c in t) / max(1, len(t)),
        t.count("!"),
        int("[скрыто]" in t),
    )


def make(day, prior):
    d = pd.read_parquet(f"cache/day{day}.parquet")
    ids = pd.util.hash_pandas_object(d.item_id, index=False)
    frequency = ids.map(ids.value_counts())
    avg = d.pctr.groupby(ids).transform("mean")
    if day < 5:
        current = d.target.groupby(ids).agg(["size", "sum"])
        keep = d.groupby("search_id").target.transform("max") > 0
        d = d.loc[keep].copy()
    else:
        current = None

    x = features(d)
    x["appearances"] = frequency.loc[d.index]
    x["pctr_vs_item"] = d.pctr - avg.loc[d.index]
    counts = prior.reindex(ids.loc[d.index]).fillna(0)
    x["prior_n"] = counts["size"].to_numpy()
    x["prior_gain"] = counts["sum"].to_numpy()
    x["prior_rate"] = (x.prior_gain + 0.12) / (x.prior_n + 6)
    g = d.groupby("search_id", sort=False)
    x["same_price"] = d.groupby(["search_id", "price"]).price.transform("size")
    x["same_title"] = d.groupby(["search_id", "title"]).price.transform("size")
    x["same_interest"] = d.groupby(["search_id", "user_logcat_views_7d"]).price.transform("size")
    x["abs_user"] = d.price_vs_user_logcat_median_7d.abs()
    x["abs_price"] = x.median_price_ratio.abs()
    x["price_zero"] = d.price.eq(0)
    x["pctr_std"] = g.pctr.transform("std")
    x["pctr_mean"] = g.pctr.transform("mean")
    x["z_pctr"] = (d.pctr - x.pctr_mean) / (x.pctr_std + 1e-5)
    x["pctr_ratio"] = d.pctr / (x.pctr_mean + 1e-5)
    x["age_ratio"] = np.log1p(d.item_age_days) - np.log1p(g.item_age_days.transform("median"))
    x["newest"] = d.item_age_days.eq(g.item_age_days.transform("min"))
    x["price_median"] = g.price.transform("median")
    x["last_seen"] = d.user_item_hours_since_view - d.user_logcat_hours_since_view
    x["history_fraction"] = d.user_item_views_7d / (1 + d.user_logcat_views_7d)
    names = [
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
    ]
    x[names] = np.asarray(
        [text_match(q, t) for q, t in zip(d["query"].fillna(""), d.title.fillna(""))],
        dtype="float32",
    )
    for col in [
        "abs_user",
        "abs_price",
        "trigram_iou",
        "word_coverage",
        "user_logcat_views_7d",
        "appearances",
    ]:
        x[col + "_pct"] = x[col].groupby(d.search_id).rank(pct=True)
    x = x.astype("float32")
    x["group"] = g.ngroup().astype("int32")
    x["target"] = d.target if day < 5 else -1
    x.to_parquet(f"cache/x{day}.parquet", index=False)
    d[["search_id", "item_id", "query", "title"]].to_parquet(
        f"cache/keys{day}.parquet", index=False
    )
    print(day, x.shape, flush=True)
    return current


if __name__ == "__main__":
    prior = pd.DataFrame(columns=["size", "sum"], dtype=float)
    for day in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        current = make(day, prior)
        if current is not None:
            prior = current if prior.empty else prior.add(current, fill_value=0)
