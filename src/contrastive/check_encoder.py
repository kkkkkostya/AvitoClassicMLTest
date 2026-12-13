import numpy as np
import pandas as pd
import torch

from src.common.metrics import metric
from src.contrastive.train import base, rows, score


def check():
    block = base().encoder.layer[-1]
    print("Обучаеые параметры", sum(p.numel() for p in block.parameters()), flush=True)
    records = []
    for day in [2, 3, 4]:
        d, ids, bounds = rows(day)
        frozen = pd.read_parquet(f"cache/emb{day}.parquet").cosine.to_numpy()
        original = score(day, block)
        assert np.isfinite(original).all()
        assert np.max(np.abs(original - frozen)) < 0.002
        records.append(
            dict(
                day=day,
                queries=len(bounds) - 1,
                train_end=day - 2,
                cached=metric(d, frozen).mean(),
                reencoded=metric(d, original).mean(),
                max_diff=np.max(np.abs(original - frozen)),
            )
        )
    pd.DataFrame(records).to_csv("results/contrastive/precision.csv", index=False)
    state = torch.load("models/ft_hard_day2.pt", weights_only=True, map_location="cpu")
    assert not torch.equal(state["attention.self.query.weight"], block.attention.self.query.weight)
    block.load_state_dict(state)
    np.testing.assert_allclose(score(4, block), np.load("cache/ft_hard_4.npy"), atol=1e-6)


if __name__ == "__main__":
    check()
