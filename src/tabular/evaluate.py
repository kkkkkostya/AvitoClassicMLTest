import numpy as np
import pandas as pd

from src.common.features import ndcg
from src.common.metrics import load, positions
from src.tabular.train_predict import results, selection

tables = {i: results(i) for i in [2, 3, 4]}
winner = selection()["name"]
summary = pd.DataFrame({f"day{i}": v.mean() for i, v in tables.items()})
summary["dev"] = pd.concat([tables[2], tables[3]]).mean()
summary["delta4"] = summary.day4 - summary.day4.pctr
summary.sort_values("dev", ascending=False).to_csv(
    "results/tabular/metrics.csv", index_label="method"
)
print(summary.sort_values("dev", ascending=False).round(6), flush=True)
d = load([4])
keys = pd.read_parquet("cache/keys4.parquet")
scores = pd.concat(
    [pd.read_parquet(f"cache/{kind}4.parquet") for kind in ["complete", "dynamic"]], axis=1
)
assert np.isclose(ndcg(keys.assign(target=d.target), scores[winner]), summary.day4[winner])
g = d.groupby("group", sort=False)
per = tables[4][["pctr", winner]].copy()
per["delta"] = per[winner] - per.pctr
per["category"] = g.category.first()
per["history"] = g.user_history_present.max().fillna(0)
per["repeat"] = g.appearances.max() > 1
per["viewed"] = g.user_item_views_7d.max() > 0
per["contacts"] = g.target.max() == 3
per["multi"] = (d.target > 0).groupby(d.group).sum() > 1
per["size"] = pd.cut(g.size(), [0, 10, 30, 35, 100])
per["query_words"] = g.query_length.first().clip(upper=4)
per["change"] = g.pctr_vs_item.min() < -0.01
slices = []
for key in per.columns[3:]:
    table = per.groupby(key, observed=True).agg(
        n=("delta", "size"),
        baseline=("pctr", "mean"),
        final=(winner, "mean"),
        delta=("delta", "mean"),
        zero=(winner, lambda s: (s == 0).mean()),
    )
    table.index.name = "value"
    slices.append(table.reset_index().assign(segment=key))
pd.concat(slices).to_csv("results/tabular/slices.csv", index=False)
rng = np.random.default_rng(42)
stats = []
for baseline in ["pctr", "text", "all", "earlier", "dynamic", "dynamic_soft"]:
    delta = (tables[4][winner] - tables[4][baseline]).to_numpy()
    means = [rng.choice(delta, len(delta)).mean() for _ in range(3000)]
    stats.append(
        dict(
            reference=baseline,
            delta=delta.mean(),
            low=np.quantile(means, 0.025),
            high=np.quantile(means, 0.975),
            win=(delta > 0).mean(),
            loss=(delta < 0).mean(),
        )
    )
pd.DataFrame(stats).to_csv("results/tabular/bootstrap.csv", index=False)
details = keys.assign(
    target=d.target,
    group=d.group,
    pctr=d.pctr,
    price=d.price,
    item_views=d.user_item_views_7d,
    change=d.pctr_vs_item,
)
hits = []
for name in ["pctr", "text", "earlier", "all", winner]:
    pos = positions(d.group.to_numpy(), scores[name])
    details[name + "_pos"] = pos
    for target in [1, 3]:
        rank = pos[d.target == target]
        hits.append(
            dict(
                method=name,
                target=target,
                n=len(rank),
                top1=(rank == 1).mean(),
                top10=(rank <= 10).mean(),
                median=np.median(rank),
            )
        )
pd.DataFrame(hits).to_csv("results/tabular/hits.csv", index=False)
cases = []
for name, ids in [
    ("lost", per.delta.nsmallest(4).index),
    ("won", per.delta.nlargest(4).index),
    ("missed_contact", per[per.contacts & (per[winner] == 0)].index[:4]),
]:
    part = details[
        details.group.isin(ids)
        & ((details.target > 0) | (details[winner + "_pos"] <= 2) | (details.pctr_pos == 1))
    ].copy()
    cases.append(part.assign(case=name))
pd.concat(cases).sort_values(["case", "group", winner + "_pos"]).to_csv(
    "results/tabular/examples.csv", index=False
)
