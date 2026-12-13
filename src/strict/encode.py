import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertModel, BertTokenizerFast

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(5)
tokenizer = BertTokenizerFast.from_pretrained("cache/rubert", local_files_only=True)
model = BertModel.from_pretrained(
    "cache/rubert", local_files_only=True, add_pooling_layer=False
).eval()
days = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
bank = {}
start = time.monotonic()
for day in days:
    keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=["query", "title"]).fillna("")
    unseen = [s for s in pd.unique(pd.concat([keys["query"], keys.title])) if s not in bank]
    unseen.sort(key=len)
    first = len(bank)
    bank.update((s, first + i) for i, s in enumerate(unseen))
    path = Path(f"cache/bert{day}.npy")
    
    digest = hashlib.sha256()
    for text in unseen:
        blob = text.encode("utf-8")
        digest.update(len(blob).to_bytes(4, "little"))
        digest.update(blob)
    stamp = path.with_suffix(".sha256")
    fingerprint = digest.hexdigest()
    if not path.exists() or not stamp.exists() or stamp.read_text() != fingerprint:
        output = np.lib.format.open_memmap(
            path.with_suffix(".tmp"), mode="w+", dtype="float16", shape=(len(unseen), 312)
        )
        with torch.inference_mode():
            for i in range(0, len(unseen), 256):
                batch = tokenizer(
                    unseen[i : i + 256],
                    max_length=32,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                cls = model(**batch).last_hidden_state[:, 0]
                output[i : i + len(cls)] = torch.nn.functional.normalize(cls).numpy()
                if i % 32768 == 0:
                    print(day, i, len(unseen), round(time.monotonic() - start), flush=True)
        del output
        path.with_suffix(".tmp").replace(path)
        stamp.write_text(fingerprint)
    indices = np.stack([[bank[t] for t in keys[col]] for col in ["query", "title"]], axis=1)
    np.save(f"cache/ids{day}.npy", indices)
    print("done", day, len(bank), flush=True)
