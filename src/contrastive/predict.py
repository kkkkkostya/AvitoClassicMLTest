import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.features import KEYS, data_path
from src.common.pack_submission import align_predictions, pack_submission
from src.contrastive.evaluate import rerank
from src.contrastive.train import base, rows, score


def export(data, config, name, baseline_path):
    model = base()
    block = model.encoder.layer[-1]
    checkpoint = Path("models") / f"ft_{config['mode']}_final.pt"
    block.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    pred = pd.read_csv(baseline_path, dtype={c: str for c in KEYS}, float_precision="round_trip")
    mapping = pred.set_index(KEYS, verify_integrity=True).score
    parts = []
    for day in range(8, 13):
        d, _, _ = rows(day)
        keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=KEYS)
        baseline = mapping.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        frozen = pd.read_parquet(f"cache/emb{day}.parquet").cosine.to_numpy()
        tuned = score(day, block)
        keys["score"] = rerank(d, baseline, frozen, tuned, config["kind"], config["weight"])
        assert np.isfinite(keys.score).all()
        parts.append(keys)
        print(day, flush=True)
    del mapping
    template = pd.read_csv(data_path(data, "sample_submission"), usecols=KEYS, dtype=str)
    answer = align_predictions(template, pd.concat(parts, ignore_index=True))
    if name == "contrastive":
        answer.to_csv("submissions/contrastive.csv", index=False)
    test = pd.read_csv(data_path(data, "test"), usecols=KEYS, dtype=str)
    packed = pack_submission(align_predictions(test, answer))
    Path(f"submissions/{name}-top10.txt").write_text(packed, encoding="ascii")
    print(len(answer), answer.search_id.nunique())


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "data"
    baseline_path = "submissions/strict.csv"

    if json.loads(Path("results/strict/selection.json").read_text())["name"] != "dense_net":
        from src.strict.evaluate import MIX
        from src.strict.train_predict import export as export_base
        from src.strict.train_predict import train

        train(MIX["dense_net"])
        export_base(data, MIX["dense_net"], "dense_net")
        baseline_path = "cache/dense_net.csv"
    export(
        data,
        json.loads(Path("results/contrastive/selection.json").read_text()),
        "contrastive",
        baseline_path,
    )
    table = pd.read_csv("results/contrastive/metrics.csv", index_col="method")
    candidates = table.loc[
        table.index.str.startswith(
            ("hard_cos_", "hard_delta_", "pctr_hard_cos_", "pctr_hard_delta_")
        )
    ]
    label, kind, weight = candidates.dev.idxmax().rsplit("_", 2)
    export(
        data,
        dict(mode="pctr" if label == "pctr_hard" else "hard", kind=kind, weight=float(weight)),
        "hard-negatives",
        baseline_path,
    )
