import math
import sys
from collections import Counter

import pandas as pd

from src.common.features import tokens

DAYS = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]


def bm25(query, docs):
    n = len(docs)
    avg = max(1, sum(map(len, docs)) / n)
    counts = Counter(term for doc in docs for term in set(doc))
    idf = {w: math.log((n + 1) / (counts[w] + 0.5)) for w in set(query)}
    scores = []
    for doc in docs:
        norm = 1.2 * (0.25 + 0.75 * len(doc) / avg)
        score = 0.0
        for term in set(doc).intersection(idf):
            freq = doc.count(term)
            score += idf[term] * freq * 2.2 / (freq + norm)
        scores.append(score)
    return scores


def make(day):
    keys = pd.read_parquet(f"cache/keys{day}.parquet").fillna("")
    d = pd.read_parquet(f"cache/x{day}.parquet")
    scores = []
    stems = []
    for _, block in keys.groupby("search_id", sort=False):
        q = tokens(block["query"].iloc[0])
        docs = [tokens(t) for t in block.title]
        scores.extend(bm25(q, docs))
        stems.extend(bm25([w[:4] for w in q], [[w[:4] for w in doc] for doc in docs]))
    x = pd.DataFrame({"bm25": scores, "stem_bm25": stems})
    for col in ["bm25", "stem_bm25"]:
        g = x[col].groupby(d.group)
        x[col + "_rank"] = g.rank(pct=True)
        x[col + "_gap"] = g.transform("max") - x[col]
    x.to_parquet(f"cache/lex{day}.parquet", index=False)
    print(day, flush=True)


if __name__ == "__main__":
    for day in map(int, sys.argv[1:] or DAYS):
        make(day)
