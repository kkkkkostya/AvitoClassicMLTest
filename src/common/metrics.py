import numpy as np
import pandas as pd


def load(days):
    frames = []
    offset = 0
    for day in days:
        frame = pd.read_parquet(f"cache/x{day}.parquet")
        frame["group"] += offset
        offset = int(frame.group.iloc[-1]) + 1
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def positions(group, score):
    order = np.lexsort((-np.asarray(score), group))
    sizes = np.bincount(group)
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order)) - np.repeat(np.cumsum(sizes) - sizes, sizes) + 1
    return pos


def metric(d, score):
    group = d.group.to_numpy()
    y = d.target.to_numpy()

    def dcg(s):
        pos = positions(group, s)
        return np.bincount(group, weights=np.where(pos <= 10, y / np.log2(1 + pos), 0))

    ideal = dcg(y)
    return dcg(score)[ideal > 0] / ideal[ideal > 0]


def scale(d, score):
    s = pd.Series(np.asarray(score))
    g = s.groupby(d.group, sort=False)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-6)).fillna(0).to_numpy()


def weights(d):
    pos = positions(d.group.to_numpy(), d.target.to_numpy())
    ideal = np.bincount(d.group, weights=np.where(pos <= 10, d.target / np.log2(1 + pos), 0))
    return 1 / ideal[d.group]
