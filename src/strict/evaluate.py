import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.features import ndcg
from src.common.metrics import load, metric, scale
from src.strict.models import BLOCKS, SOFT

MIX = {name + "_mix": {name: 0.5, name + "_soft": 0.5} for name in SOFT}
MIX.update(
    {
        "dense_net": {"neighbors": 0.35, "neighbors_soft": 0.35, "network": 0.30},
        "semantic_mix": {
            "combined": 0.25,
            "neighbors_soft": 0.25,
            "history_knn": 0.25,
            "network": 0.25,
        },
        "lex_dense": {"bm25": 0.3, "combined_soft": 0.35, "neighbors": 0.35},
    }
)


def fold(day):
    val = load([day])
    scores = pd.concat(
        [pd.read_parquet(f"cache/safe_{method}_{day}.parquet") for method in [*BLOCKS, "network"]],
        axis=1,
    )
    for name, components in MIX.items():
        scores[name] = sum(weight * scale(val, scores[m]) for m, weight in components.items())
    results = pd.DataFrame({name: metric(val, s) for name, s in scores.items()})
    results.to_parquet(f"results/strict/queries_{day}.parquet", index=False)
    return results, scores


def main():
    dev = pd.concat([fold(day)[0] for day in [2, 3]])
    winner = dev.mean().idxmax()
    config = {"name": winner, "members": MIX.get(winner, {winner: 1.0})}
    Path("results/strict/selection.json").write_text(json.dumps(config, indent=2))
    test, scores = fold(4)
    d = load([4])
    keys = pd.read_parquet("cache/keys4.parquet")
    assert np.isclose(ndcg(keys.assign(target=d.target), scores[winner]), test[winner].mean())
    report = pd.DataFrame(
        {
            f"day{i}": pd.read_parquet(f"results/strict/queries_{i}.parquet").mean()
            for i in [2, 3, 4]
        }
    )
    report["dev"] = dev.mean()
    report["gain4"] = report.day4 - report.day4.earlier
    report = report.sort_values("dev", ascending=False)
    print(report.round(6).to_string())
    report.to_csv("results/strict/metrics.csv", index_label="method")
    rng = np.random.default_rng(42)
    rows = []
    for a, b in [
        (winner, "earlier"),
        (winner, "bm25"),
        ("combined", "bm25"),
        ("neighbors", "combined"),
        ("history_knn", "neighbors"),
        ("bert", "earlier"),
        (winner, "pctr"),
    ]:
        diff = (test[a] - test[b]).to_numpy()
        means = [rng.choice(diff, len(diff)).mean() for _ in range(3000)]
        lo, hi = np.quantile(means, [0.025, 0.975])
        rows.append(
            dict(
                model=a,
                reference=b,
                gain=diff.mean(),
                low=lo,
                high=hi,
                win=(diff > 0).mean(),
                loss=(diff < 0).mean(),
            )
        )
    pd.DataFrame(rows).to_csv("results/strict/intervals.csv", index=False)
    segments = pd.DataFrame(
        {
            "contact": d.groupby("group").target.max() == 3,
            "history": d.groupby("group").user_history_present.max() == 1,
            "long_query": d.groupby("group").query_length.first() >= 4,
            "no_exact_words": d.groupby("group").word_coverage.max() < 1,
        }
    )
    cuts = []
    for col in segments:
        for value, idx in segments.groupby(col).groups.items():
            cut = test.loc[idx]
            cuts.append(
                dict(
                    segment=col,
                    value=value,
                    n=len(idx),
                    baseline=cut.earlier.mean(),
                    bm25=cut.bm25.mean(),
                    bert=cut.combined.mean(),
                    final=cut[winner].mean(),
                )
            )
    pd.DataFrame(cuts).to_csv("results/strict/slices.csv", index=False)
    from src.common.metrics import positions

    events = []
    for method in dict.fromkeys(["pctr", "earlier", "bm25", "combined", winner]):
        rank = positions(d.group.to_numpy(), scores[method])
        for y in [1, 3]:
            r = rank[d.target == y]
            events.append(
                dict(
                    method=method, target=y, n=len(r), hits=(r <= 10).sum(), recall=(r <= 10).mean()
                )
            )
    pd.DataFrame(events).to_csv("results/strict/events.csv", index=False)


if __name__ == "__main__":
    main()
