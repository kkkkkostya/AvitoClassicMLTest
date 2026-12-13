import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

from src.strict.bm25 import DAYS


class Vectors:
    def __init__(self, day):
        self.parts = [np.load(f"cache/bert{i}.npy", mmap_mode="r") for i in DAYS if i <= day]
        self.ends = np.cumsum([len(x) for x in self.parts])

    def take(self, indices):
        vectors = np.empty((len(indices), 312), np.float32)
        assert np.all((indices >= 0) & (indices < self.ends[-1]))
        start = 0
        for array, end in zip(self.parts, self.ends):
            mask = (indices >= start) & (indices < end)
            vectors[mask] = array[indices[mask] - start]
            start = end
        return vectors


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def within(day, store):
    ids = np.load(f"cache/ids{day}.npy")
    d = pd.read_parquet(f"cache/x{day}.parquet", columns=["group", "pctr", "price"])
    boundaries = np.r_[0, np.flatnonzero(np.diff(d.group)) + 1, len(d)]
    price = np.log1p(d.price.to_numpy())
    prob = d.pctr.to_numpy()
    values = np.zeros((len(d), 8), np.float32)
    for j in range(0, len(boundaries) - 1, 256):
        limits = boundaries[j : j + 257]
        begin, end = limits[0], limits[-1]
        q = store.take(ids[begin:end, 0])
        titles = store.take(ids[begin:end, 1])
        values[begin:end, 0] = np.einsum("ij,ij->i", q, titles)
        for a, b in zip(limits[:-1], limits[1:]):
            t = titles[a - begin : b - begin]
            if b - a < 2:
                continue
            sims = t @ t.T
            np.fill_diagonal(sims, -np.inf)
            idx = np.argsort(-sims, axis=1, kind="stable")[:, : min(b - a - 1, 5)]
            close = np.take_along_axis(sims, idx, axis=1)
            values[a:b, 1] = close[:, 0]
            values[a:b, 2] = close.mean(axis=1)
            values[a:b, 3] = price[a:b] - np.median(price[a:b][idx], axis=1)
            values[a:b, 4] = prob[a:b] - prob[a:b][idx].mean(axis=1)
            values[a:b, 5] = values[a:b, 0] - values[a:b, 0][idx].mean(axis=1)
            values[a:b, 6] = t @ unit(t.mean(axis=0))
            values[a:b, 7] = t @ unit(prob[a:b] @ t)
    x = pd.DataFrame(
        values,
        columns=[
            "cosine",
            "nn_max",
            "nn5",
            "nn_price",
            "nn_pctr",
            "nn_relevance",
            "centrality",
            "weighted_center",
        ],
    )
    emb = x[["cosine"]].copy()
    grouped = emb.cosine.groupby(d.group)
    emb["cos_rank"] = grouped.rank(pct=True)
    emb["cos_gap"] = grouped.transform("max") - emb.cosine
    emb["cos_centered"] = emb.cosine - grouped.transform("mean")
    emb.to_parquet(f"cache/emb{day}.parquet", index=False)
    x.drop(columns="cosine").to_parquet(f"cache/near{day}.parquet", index=False)


def memory(day, store):
    ids = np.load(f"cache/ids{day}.npy")
    d = pd.read_parquet(f"cache/x{day}.parquet", columns=["category", "price", "group"])
    result = np.full((len(ids), 4), np.nan, dtype="float32")
    history = []
    for past in range(min(5, day - 1)):
        df = pd.read_parquet(f"cache/x{past}.parquet", columns=["category", "price", "target"])
        pos = df.target.to_numpy() > 0
        df = df.loc[pos].copy()
        df[["qid", "tid"]] = np.load(f"cache/ids{past}.npy")[pos]
        history.append(df)
    if history:
        hist = pd.concat(history, ignore_index=True)
        for cat, index in d.groupby("category").indices.items():
            pool = hist[hist.category == cat]
            if pool.empty:
                continue
            qids, inv = np.unique(ids[index, 0], return_inverse=True)
            query = store.take(qids)
            prior = store.take(pool.qid.to_numpy())
            clicked = store.take(pool.tid.to_numpy())
            gains = pool.target.to_numpy()
            prices = np.log1p(pool.price.to_numpy())
            k = min(len(prior), 16)
            neighbors = []
            for start in range(0, len(query), 128):
                similarity = query[start : start + 128] @ prior.T
                ix = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
                neighbors.append(ix)
            selected = np.vstack(neighbors)
            cos = np.einsum("ij,ikj->ik", query, prior[selected])
            w = np.exp((cos - cos.max(axis=1, keepdims=True)) * 15) * gains[selected]
            w /= w.sum(axis=1, keepdims=True)
            proto = unit(np.einsum("ij,ijk->ik", w, clicked[selected]))
            ref = (prices[selected] * w).sum(axis=1)
            title = store.take(ids[index, 1])
            result[index, 0] = np.einsum("ij,ij->i", title, proto[inv])
            result[index, 1] = cos.max(axis=1)[inv]
            result[index, 2] = np.log1p(d.price.to_numpy()[index]) - ref[inv]
            result[index, 3] = np.abs(result[index, 2])
    x = pd.DataFrame(result, columns=["mem_sim", "mem_confidence", "mem_price", "mem_distance"])
    x["mem_rank"] = x.mem_sim.groupby(d.group).rank(pct=True)
    x.to_parquet(f"cache/memory{day}.parquet", index=False)


if __name__ == "__main__":
    for day in map(int, sys.argv[1:] or DAYS):
        store = Vectors(day)
        within(day, store)
        memory(day, store)
        print(day, flush=True)
