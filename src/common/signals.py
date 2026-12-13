import numpy as np
import pandas as pd

from src.common.metrics import load

rows = []
for day in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
    d = load([day])
    for key, mask in [
        ("repeat", d.appearances > 1),
        ("past", d.prior_n > 0),
        ("clicked", d.prior_gain > 0),
        ("unique", d.appearances == 1),
        ("low", d.pctr_vs_item < -0.05),
        ("high", d.pctr_vs_item > 0.05),
        ("same", d.abs_user == 0),
        ("distant", d.abs_user > 1),
        ("exact", d.exact == 1),
        ("none", d.trigram_recall == 0),
    ]:
        sub = d[mask]
        rows.append(
            dict(
                day=day,
                segment=key,
                rows=len(sub),
                share=mask.mean(),
                action=(sub.target > 0).mean() if day < 5 else np.nan,
                contact=(sub.target == 3).mean() if day < 5 else np.nan,
            )
        )
tab = pd.DataFrame(rows)
tab.to_csv("results/eda/signals.csv", index=False)
print(tab.pivot(index="day", columns="segment", values="share").round(3).to_string())
print(tab.groupby("segment").action.mean())
