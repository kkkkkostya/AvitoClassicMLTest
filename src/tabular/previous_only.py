import sys
from pathlib import Path

import pandas as pd

from src.common.features import KEYS, data_path
from src.common.metrics import load
from src.common.pack_submission import align_predictions, pack_submission
from src.tabular.temporal import extend, fit_dynamic, forecast

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
model = fit_dynamic(extend(load(range(5)), range(5)), "earlier")
model.save_model("models/earlier.txt")
parts = []
for day in range(8, 13):
    d = extend(load([day]), [day])
    keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=KEYS)
    keys["score"] = forecast(model, d, "earlier")
    parts.append(keys)
test = pd.read_csv(data_path(data, "test"), usecols=KEYS, dtype=str)
packed = pack_submission(align_predictions(test, pd.concat(parts, ignore_index=True)))
Path("submissions/earlier-top10.txt").write_text(packed, encoding="ascii")
