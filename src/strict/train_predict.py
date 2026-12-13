import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.common.features import KEYS, data_path
from src.common.metrics import scale
from src.common.pack_submission import align_predictions, pack_submission
from src.strict.models import matrix, train_model
from src.tabular.models import predict


def train(members):
    for name in members:
        if name in ["pctr", "cosine_only", "bm25_only"]:
            continue
        if name in ["network", "lexical_net"]:
            import torch

            from src.strict.choice_net import train_network

            model, stats = train_network(
                matrix(range(5), "neighbors" if name == "network" else "bm25")
            )
            torch.save((model.state_dict(), stats), f"models/strict_{name}.pt")
        else:
            d = matrix(range(5), name.removesuffix("_soft"))
            model = train_model(d, "soft" if name.endswith("_soft") else "binary")
            model.save_model(f"models/strict_{name}.txt")
            del d
        print("trained", name, flush=True)


def raw_scores(day, name):
    if name in ["network", "lexical_net"]:
        import torch

        from src.strict.choice_net import ChoiceNet, neural_score

        state, stats = torch.load(f"models/strict_{name}.pt", map_location="cpu", weights_only=True)
        model = ChoiceNet(len(stats[0]))
        model.load_state_dict(state)
        return neural_score(
            matrix([day], "neighbors" if name == "network" else "bm25"), model.eval(), stats
        )
    if name in ["pctr", "bm25_only", "cosine_only"]:
        col = {"pctr": "pctr", "bm25_only": "bm25", "cosine_only": "cosine"}[name]
        return matrix([day], "combined")[col].to_numpy()
    d = matrix([day], name.removesuffix("_soft"))
    model = lgb.Booster(model_file=f"models/strict_{name}.txt")
    assert model.feature_name() == list(d.drop(columns=["target", "group"]))
    return predict(model, d, "all")


def export(data, members, filename):
    frames = []
    for day in range(8, 13):
        keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=KEYS)
        group = pd.read_parquet(f"cache/x{day}.parquet", columns=["group"])
        keys["score"] = 0.0
        for name, w in members.items():
            raw = raw_scores(day, name)
            keys["score"] += w * (scale(group, raw) if len(members) > 1 else raw)
        frames.append(keys)
    template = pd.read_csv(data_path(data, "sample_submission"), usecols=KEYS, dtype=str)
    answer = align_predictions(template, pd.concat(frames, ignore_index=True))
    if filename == "dense_net":
        answer.to_csv("cache/dense_net.csv", index=False)
        return
    if filename == "strict":
        answer.to_csv("submissions/strict.csv", index=False)
    test = pd.read_csv(data_path(data, "test"), usecols=KEYS, dtype=str)
    packed = pack_submission(align_predictions(test, answer))
    Path(f"submissions/{filename}-top10.txt").write_text(packed, encoding="ascii")
    print(len(answer), answer.search_id.nunique(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "predict"])
    parser.add_argument("--data", default="data")
    parser.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    members = json.loads(Path("results/strict/selection.json").read_text())["members"]
    if args.lexical:
        members = {"bm25": 0.35, "bm25_soft": 0.35, "lexical_net": 0.30}
    if args.stage == "train":
        train(members)
    else:
        export(args.data, members, "lexical" if args.lexical else "strict")
