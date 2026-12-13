import re
from functools import lru_cache
from pathlib import Path

import numpy as np

KEYS = ["search_id", "item_id"]
HISTORY = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def data_path(directory, name):
    for suffix in [name + ".csv.gz", name + ".csv", f"{name}.csv/{name}.csv"]:
        path = Path(directory) / suffix
        if path.is_file():
            return path
    raise FileNotFoundError(name)


@lru_cache(maxsize=60000)
def tokens(text):
    return tuple(re.findall(r"[^\W_]+", text.lower().replace("ё", "е")))


def features(d):
    groups = d.groupby("search_id", sort=False)
    x = d[["pctr", "category", "price", "item_age_days"]].copy()
    x[HISTORY] = d[HISTORY]
    x["group_size"] = groups.item_id.transform("size")
    for col in ["pctr", "price", "item_age_days", "price_vs_user_logcat_median_7d"]:
        x[col + "_rank"] = groups[col].rank(pct=True)
    x["median_price_ratio"] = np.log1p(d.price.clip(lower=0)) - np.log1p(
        groups.price.transform("median").clip(lower=0)
    )
    x["pctr_gap"] = groups.pctr.transform("max") - d.pctr

    def match(query, title):
        q, t = tokens(query), tokens(title)
        words, prefixes = set(t), {w[:4] for w in t}
        return (
            len(q),
            len(t),
            sum(w in words for w in q) / max(len(q), 1),
            sum(w[:4] in prefixes for w in q) / max(len(q), 1),
            int(bool(q) and " ".join(q) in " ".join(t)),
            sum(w.isdigit() and w in words for w in q),
        )

    names = [
        "query_length",
        "title_length",
        "word_coverage",
        "prefix_coverage",
        "phrase_match",
        "matching_numbers",
    ]
    x[names] = np.asarray(
        [match(q, t) for q, t in zip(d["query"].fillna(""), d.title.fillna(""))], dtype=np.float32
    )
    return x


def ndcg(d, scores):
    order = d[KEYS + ["target"]].assign(score=np.asarray(scores))

    def dcg(column):
        ranked = order.sort_values(["search_id", column, "item_id"], ascending=[True, False, True])
        pos = ranked.groupby("search_id", sort=False).cumcount()
        top = pos < 10
        gains = ranked.target[top] / np.log2(pos[top] + 2)
        return gains.groupby(ranked.search_id[top]).sum()

    ideal = dcg("target")
    return (dcg("score") / ideal[ideal > 0]).mean()
