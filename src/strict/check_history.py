import numpy as np
import pandas as pd

from src.common.features import ndcg
from src.common.metrics import metric
from src.strict.history import previous
from src.strict.models import matrix
from src.tabular.models import BATCH, PAST

data = pd.DataFrame(
    {
        "search_id": ["a", "b", "c", "d", "e"],
        "item_id": ["X", "X", "X", "X", "Y"],
        "item_age_days": [1.0, 2.0, 2.0, 3.0, 1.0],
        "pctr": [0.1, 0.2, 0.3, 0.4, 0.7],
    }
)
keys = data[["search_id", "item_id"]]
full = previous(data, keys)
assert np.allclose(full.prev_diff.iloc[1:4], [-0.1, -0.2, -0.15])
pd.testing.assert_frame_equal(previous(data.iloc[:3], keys.iloc[:3]), full.iloc[:3])
assert full.iloc[[0, 4]].isna().all().all()
for day in [0, 4, 12]:
    d = matrix([day], "history_knn")
    assert set(
        BATCH
        + PAST
        + ["next_gap", "next_diff", "next_rel", "dispersion", "abs_delta", "pct_change"]
    ).isdisjoint(d)
    assert d.prev_gap.dropna().gt(0).all()
    if day == 0:
        assert d.mem_sim.isna().all()
    print(day, len(d), flush=True)
d = matrix([4], "current")
assert not any(c.startswith(("prev_", "mem_")) for c in d.columns)
keys = pd.read_parquet("cache/keys4.parquet")
assert np.isclose(metric(d, d.cosine).mean(), ndcg(keys.assign(target=d.target), d.cosine))
print("Passed")
