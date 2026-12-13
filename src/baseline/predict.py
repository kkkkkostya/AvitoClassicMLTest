import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baseline.features import KEYS, data_path, features, read_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="models/lambdarank.txt")
    parser.add_argument("--output", default="submissions/lambdarank.csv")
    parser.add_argument("--pctr", action="store_true", help="Use the original pctr score")
    args = parser.parse_args()
    best = (
        {"stage": "pctr"}
        if args.pctr
        else json.loads(Path("results/baseline/metrics.json").read_text(encoding="utf-8"))["best"]
    )
    path = data_path(args.data, "test")
    if args.pctr:
        d = pd.read_csv(path, usecols=KEYS + ["pctr"], dtype={k: str for k in KEYS})
    else:
        d = read_data(path)
    if best["stage"] == "pctr":
        scores = d.pctr.to_numpy()
    else:
        model = lgb.Booster(model_file=args.model)
        scores = model.predict(features(d, best["stage"]), validate_features=True, num_threads=6)
    template = pd.read_csv(
        data_path(args.data, "sample_submission"), usecols=KEYS, dtype={k: str for k in KEYS}
    )
    pred = template.merge(
        d[KEYS].assign(score=scores), on=KEYS, how="left", sort=False, validate="one_to_one"
    )
    if len(pred) != len(d) or not np.isfinite(pred.score).all():
        raise ValueError("Шаблон и тест должны содержать одинаковые пары, а тут есть прооблемы")
    pred.to_csv(args.output, columns=KEYS + ["score"], index=False)
    from src.common.pack_submission import align_predictions, pack_submission

    packed = pack_submission(align_predictions(d[KEYS], pred))
    output = Path(args.output)
    output.with_name(output.stem + "-top10.txt").write_text(packed, encoding="ascii")
    print(f"{args.output}: {len(pred):,} rows")


if __name__ == "__main__":
    main()
