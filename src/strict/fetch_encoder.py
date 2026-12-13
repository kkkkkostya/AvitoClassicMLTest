from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
checksums = {
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
}
folder = Path("cache/rubert")
folder.mkdir(exist_ok=True)
for name in [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
]:
    out = folder / name
    if not out.exists() or (
        name in checksums and sha256(out.read_bytes()).hexdigest() != checksums[name]
    ):
        tmp = out.with_suffix(".part")
        urlretrieve(
            f"https://huggingface.co/cointegrated/rubert-tiny2/resolve/{REVISION}/{name}", tmp
        )
        if name in checksums and sha256(tmp.read_bytes()).hexdigest() != checksums[name]:
            raise ValueError(f"Checksum failed: {name}")
        tmp.replace(out)
    print(name, out.stat().st_size, flush=True)
