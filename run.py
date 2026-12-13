import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(module, *args):
    print(f"Running {module}", *args, flush=True)
    subprocess.run([sys.executable, "-u", "-m", "src." + module, *args], cwd=ROOT, check=True)


def prepare(data):
    run("common.prepare", data)
    run("common.build_features")
    run("common.signals")


def tabular(data):
    run("tabular.item_dynamics")
    for day in ("2", "3", "4"):
        for module in ("models", "listwise", "temporal"):
            run("tabular." + module, day)
    run("tabular.stress_test")
    run("tabular.train_predict", "train")
    run("tabular.train_predict", "predict", "--data", data)
    run("tabular.previous_only", data)
    run("tabular.evaluate")


def strict(data):
    for module in (
        "fetch_encoder",
        "history",
        "bm25",
        "encode",
        "neighbors",
        "check_history",
        "models",
        "choice_net",
        "evaluate",
        "ablation",
        "evaluate_ablation",
    ):
        run("strict." + module)
    for flags in ([], ["--lexical"]):
        run("strict.train_predict", "train", *flags)
        run("strict.train_predict", "predict", "--data", data, *flags)


def contrastive(data):
    run("contrastive.train")
    run("contrastive.check_encoder")
    run("contrastive.evaluate")
    run("contrastive.predict", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", choices=["pctr", "baseline", "eda", "tabular", "strict", "contrastive", "all"]
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--reuse-strict",
        action="store_true",
        help="Use existing strict caches, scores and fold metrics",
    )
    args = parser.parse_args()
    task = args.experiment
    if args.reuse_strict and task != "contrastive":
        parser.error("--reuse-strict requires contrastive")
    data = args.data.resolve()
    from src.common.features import data_path

    inputs = ["test", "sample_submission"]
    if task != "pctr" and not args.reuse_strict:
        inputs.append("train")
    for name in inputs:
        try:
            data_path(data, name)
        except FileNotFoundError:
            parser.error(f"Missing {name}.csv or {name}.csv.gz in {data}. See data/README.md")
    if args.reuse_strict:
        for path in [
            "cache/ids12.npy",
            "cache/safe_network_4.parquet",
            "results/strict/queries_4.parquet",
            "results/strict/ablation_4.parquet",
            "submissions/strict.csv",
        ]:
            if not (ROOT / path).is_file():
                parser.error(f"Missing {path}. Run without --reuse-strict first.")
    for folder in (
        "cache",
        "models",
        "submissions",
        "results/baseline",
        "results/eda",
        "results/tabular",
        "results/strict",
        "results/contrastive",
    ):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(ROOT / "cache")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "cache")
    if task in ("pctr", "baseline", "all"):
        run("baseline.predict", "--data", data, "--pctr", "--output", "submissions/pctr.csv")
    if task in ("baseline", "all"):
        run("baseline.train", "--data", data)
        run("baseline.predict", "--data", data)
    if task in ("eda", "tabular", "strict", "contrastive", "all") and not args.reuse_strict:
        prepare(data)
    if task in ("tabular", "all"):
        tabular(data)
    if task in ("strict", "contrastive", "all") and not args.reuse_strict:
        strict(data)
    if task in ("contrastive", "all"):
        contrastive(data)


if __name__ == "__main__":
    main()
