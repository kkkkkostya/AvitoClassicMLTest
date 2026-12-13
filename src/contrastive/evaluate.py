import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.features import ndcg
from src.common.metrics import metric, positions, scale
from src.contrastive.train import rows

WEIGHTS = [0.025, 0.05, 0.10]
VARIANTS = ["hard", "random", "pctr", "all"]


def ensemble(day, d):
    scores = pd.read_parquet(f"cache/safe_neighbors_{day}.parquet")
    neural = pd.read_parquet(f"cache/safe_network_{day}.parquet").network
    return (
        0.35 * scale(d, scores.neighbors)
        + 0.35 * scale(d, scores.neighbors_soft)
        + 0.3 * scale(d, neural)
    )


def rerank(d, baseline, frozen, tuned, kind, weight):
    signal = tuned if kind == "cos" else tuned - frozen
    return (1 - weight) * baseline + weight * scale(d, signal)


def evaluate(day):
    d, _, _ = rows(day)
    baseline = ensemble(day, d)
    frozen = pd.read_parquet(f"cache/emb{day}.parquet").cosine.to_numpy()
    scores = {"dense_net": baseline, "frozen": frozen}
    for w in WEIGHTS:
        scores[f"frozen_cos_{w}"] = rerank(d, baseline, frozen, frozen, "cos", w)
    for mode in VARIANTS:
        tuned = np.load(f"cache/ft_{mode}_{day}.npy")
        label = "pctr_hard" if mode == "pctr" else mode
        scores[label] = tuned
        for kind in ["cos", "delta"]:
            for w in WEIGHTS:
                scores[f"{label}_{kind}_{w}"] = rerank(d, baseline, frozen, tuned, kind, w)
    result = pd.DataFrame({k: metric(d, v) for k, v in scores.items()})
    previous = pd.read_parquet(f"results/strict/queries_{day}.parquet")
    np.testing.assert_allclose(result.dense_net, previous.dense_net, atol=1e-8)
    np.testing.assert_allclose(result.frozen, previous.cosine_only, atol=1e-8)
    result[["pctr", "earlier", "bm25"]] = previous[["pctr", "earlier", "bm25"]]
    result["without_bert"] = pd.read_parquet(f"results/strict/ablation_{day}.parquet").without_bert
    result.to_parquet(f"results/contrastive/queries_{day}.parquet", index=False)
    return result, scores


def main():
    dev = pd.concat([evaluate(i)[0] for i in [2, 3]])
    selected = dev.filter(regex="^(hard|pctr_hard|all)_(cos|delta)_").mean().idxmax()
    label, kind, weight = selected.rsplit("_", 2)
    mode = "pctr" if label == "pctr_hard" else label
    config = dict(mode=mode, method=selected, kind=kind, weight=float(weight), baseline="dense_net")
    Path("results/contrastive/selection.json").write_text(json.dumps(config, indent=2))
    test, scores = evaluate(4)
    d, _, _ = rows(4)
    keys = pd.read_parquet("cache/keys4.parquet", columns=["search_id", "item_id"])
    assert np.isclose(ndcg(keys.assign(target=d.target), scores[selected]), test[selected].mean())
    summary = pd.DataFrame(
        {
            f"day{i}": pd.read_parquet(f"results/contrastive/queries_{i}.parquet").mean()
            for i in [2, 3, 4]
        }
    )
    summary["dev"] = dev.mean()
    summary.to_csv("results/contrastive/metrics.csv", index_label="method")
    print(selected, summary.round(6).to_string(), flush=True)
    stats = []
    rng = np.random.default_rng(42)
    for a, b in [
        ("hard", "frozen"),
        ("random", "frozen"),
        ("hard", "random"),
        (selected, "dense_net"),
        (selected, "without_bert"),
        (selected, f"random_{kind}_{weight}"),
        ("pctr_hard", "frozen"),
        ("all", "frozen"),
        (selected, f"frozen_cos_{weight}"),
    ]:
        delta = (test[a] - test[b]).to_numpy()
        lo, hi = np.quantile(
            [rng.choice(delta, len(delta)).mean() for _ in range(3000)], [0.025, 0.975]
        )
        stats.append(
            dict(
                method=a,
                reference=b,
                gain=delta.mean(),
                low=lo,
                high=hi,
                win=(delta > 0).mean(),
                loss=(delta < 0).mean(),
            )
        )
    pd.DataFrame(stats).to_csv("results/contrastive/intervals.csv", index=False)
    hits = []
    for name in ["frozen", "hard", "random", "pctr_hard", "all", "dense_net", selected]:
        rank = positions(d.group.to_numpy(), scores[name])
        for y in [1, 3]:
            r = rank[d.target == y]
            hits.append(
                dict(method=name, target=y, n=len(r), hits=(r <= 10).sum(), recall=(r <= 10).mean())
            )
    pd.DataFrame(hits).to_csv("results/contrastive/events.csv", index=False)


if __name__ == "__main__":
    main()
