import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
rows = []
for day in [2, 3, 4]:
    before = pd.read_parquet(f"results/strict/ablation_{day}.parquet")
    after = pd.read_parquet(f"results/strict/queries_{day}.parquet")
    for base, new in [
        ("bm25", "combined"),
        ("combined", "neighbors"),
        ("bm25", "neighbors"),
        ("lexical_soft", "neighbors_soft"),
        ("lexical_net", "network"),
        ("without_bert", "dense_net"),
    ]:
        reference = before[base] if base in before else after[base]
        delta = (after[new] - reference).to_numpy()
        assert np.isfinite(delta).all()
        lo, hi = np.quantile(
            [rng.choice(delta, len(delta)).mean() for _ in range(3000)], [0.025, 0.975]
        )
        rows.append(
            dict(
                day=day,
                base=base,
                model=new,
                baseline=reference.mean(),
                score=after[new].mean(),
                gain=delta.mean(),
                low=lo,
                high=hi,
            )
        )
table = pd.DataFrame(rows)
table.to_csv("results/strict/ablation.csv", index=False)
print(table.round(6).to_string(index=False))
