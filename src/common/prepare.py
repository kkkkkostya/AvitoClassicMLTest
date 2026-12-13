import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.features import KEYS, data_path

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
daily, missing, segments = [], [], []
seen, queries = pd.Index([], dtype="uint64"), set()
for split in ["train", "test"]:
    chunks = {}
    for i, part in enumerate(pd.read_csv(data_path(DATA, split), chunksize=180000)):
        for day, block in part.groupby("day"):
            path = f"cache/raw{day}_{i}.parquet"
            block.to_parquet(path, index=False)
            chunks.setdefault(day, []).append(path)
    for day, paths in sorted(chunks.items()):
        d = pd.read_parquet(paths).sort_values(KEYS, ignore_index=True)
        assert not d.duplicated(KEYS).any()
        d.to_parquet(f"cache/day{day}.parquet", index=False)
        for path in paths:
            Path(path).unlink()
        g = d.groupby("search_id", sort=False)
        ids = pd.util.hash_pandas_object(d.item_id, index=False)
        q = d.drop_duplicates("search_id")["query"].fillna("").str.lower()
        info = dict(
            day=day,
            rows=len(d),
            searches=len(g),
            items=ids.nunique(),
            queries=q.nunique(),
            prior_item=ids.isin(seen).mean(),
            prior_query=q.isin(queries).mean(),
            multi_location=(g.location_id.nunique() > 1).mean(),
            size35=(g.size() == 35).mean(),
            history=d.user_history_present.mean(),
            viewed=(d.user_item_views_7d > 0).mean(),
            pctr=d.pctr.mean(),
            price=d.price.median(),
            age=d.item_age_days.median(),
        )
        if split == "train":
            seen = seen.union(pd.Index(ids.unique()), sort=False)
            queries.update(q.unique())
            n = (d.target > 0).groupby(d.search_id).sum()
            info.update(
                active=(n > 0).sum(),
                single=(n == 1).sum(),
                opens=(d.target == 1).sum(),
                contacts=(d.target == 3).sum(),
            )
            for key, values in dict(
                category=d.category,
                seen_before=d.user_item_views_7d.clip(upper=2),
                pctr_bin=pd.qcut(d.pctr, 10, labels=False, duplicates="drop"),
                rank=g.pctr.rank(ascending=False, method="first").clip(upper=11),
                age_bin=pd.cut(d.item_age_days, [-np.inf, 1, 7, 30, 90, 365, np.inf]),
            ).items():
                stats = d.target.groupby(values, observed=True).agg(
                    rows="size", actions=lambda x: (x > 0).sum(), contacts=lambda x: (x == 3).sum()
                )
                stats.index.name = "value"
                segments.append(stats.reset_index().assign(feature=key, day=day))
        print(info, flush=True)
        daily.append(info)
        missing.append(dict(day=day, **d.drop(columns="day").isna().mean().to_dict()))
        del g, d, ids
pd.DataFrame(daily).to_csv("results/eda/days.csv", index=False)
pd.DataFrame(missing).to_csv("results/eda/missing.csv", index=False)
pd.concat(segments).to_csv("results/eda/segments.csv", index=False)
