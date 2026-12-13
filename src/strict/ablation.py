import sys

import pandas as pd

from src.common.metrics import metric, scale
from src.strict.choice_net import neural_score, train_network
from src.strict.models import matrix, train_model
from src.tabular.models import predict


def compare(day):
    train = matrix(range(day - 1), "bm25")
    val = matrix([day], "bm25")
    binary = pd.read_parquet(f"cache/safe_bm25_{day}.parquet").bm25.to_numpy()
    soft = predict(train_model(train, "soft"), val, "all")
    neural = neural_score(val, *train_network(train))
    mixed = 0.35 * scale(val, binary) + 0.35 * scale(val, soft) + 0.3 * scale(val, neural)
    result = pd.DataFrame(
        {
            "lexical_soft": metric(val, soft),
            "lexical_net": metric(val, neural),
            "without_bert": metric(val, mixed),
        }
    )
    result.to_parquet(f"results/strict/ablation_{day}.parquet", index=False)
    print(day, result.mean().round(6).to_dict(), flush=True)


if __name__ == "__main__":
    for day in map(int, sys.argv[1:] or [2, 3, 4]):
        compare(day)
