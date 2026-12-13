import os

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import BertModel, BertTokenizerFast

from src.common.metrics import metric
from src.strict.neighbors import Vectors

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(4)
ENCODER = "cache/rubert"
DAYS = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]


def base():
    return BertModel.from_pretrained(
        ENCODER, local_files_only=True, add_pooling_layer=False, attn_implementation="eager"
    ).eval()


def rows(day):
    d = pd.read_parquet(f"cache/x{day}.parquet", columns=["group", "target", "pctr"])
    ids = np.load(f"cache/ids{day}.npy")
    bounds = np.r_[0, np.flatnonzero(np.diff(d.group)) + 1, len(d)]
    assert np.array_equal(d.group, np.repeat(np.arange(len(bounds) - 1), np.diff(bounds)))
    return d, ids, bounds


@torch.no_grad()
def cache_queries(day, model, tokenizer):
    d, ids, bounds = rows(day)
    keys = pd.read_parquet(f"cache/keys{day}.parquet", columns=["query", "search_id"]).fillna("")
    assert keys.groupby("search_id")["query"].nunique().max() == 1
    queries = keys["query"].iloc[bounds[:-1]].tolist()
    hidden = []
    lengths = []
    for i in range(0, len(queries), 128):
        b = tokenizer(
            queries[i : i + 128], max_length=32, padding=True, truncation=True, return_tensors="pt"
        )
        states = model(**b, output_hidden_states=True).hidden_states[-2]
        lens = b.attention_mask.sum(1)
        hidden.append(states[b.attention_mask.bool()].half())
        lengths.append(lens)
    torch.save((torch.cat(hidden), torch.cat(lengths)), f"cache/queries{day}.pt")
    print("cached", day, len(queries), flush=True)


def state(day):
    h, l = torch.load(f"cache/queries{day}.pt", map_location="cpu", weights_only=True)
    return list(h.split(l.tolist()))


def embed(block, hidden, indices):
    seq = [hidden[i] for i in indices]
    padded = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True).float()
    length = torch.tensor([len(x) for x in seq])
    mask = torch.arange(padded.size(1))[None, :] >= length[:, None]
    output = block(padded, attention_mask=mask[:, None, None, :].float() * -10000)[0]
    return F.normalize(output[:, 0], dim=1)


def examples(day, mode):
    d, ids, bounds = rows(day)
    cosine = pd.read_parquet(f"cache/emb{day}.parquet").cosine.to_numpy()
    pctr = d.pctr.to_numpy()
    target = d.target.to_numpy()
    rng = np.random.default_rng(42 + day)
    groups = []
    hardness = []
    for group, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        pos = np.flatnonzero(target[a:b] > 0) + a
        neg = np.flatnonzero(target[a:b] == 0) + a
        neg = neg[~np.isin(ids[neg, 1], ids[pos, 1])]
        if not len(neg) or not len(pos):
            continue
        shuffled = rng.permutation(neg)
        if mode == "all":
            selected = neg
        elif mode in ["hard", "pctr"]:
            
            ctr = neg[np.argsort(-pctr[neg], kind="stable")]
            sem = neg[np.argsort(-cosine[neg], kind="stable")]
            hard = list(dict.fromkeys(np.column_stack([ctr, sem]).ravel()))[:4]
            if mode == "pctr":
                hard = ctr[:4].tolist()
            selected = np.array(list(dict.fromkeys([*hard, *shuffled]))[:8])
        else:
            selected = shuffled[:8]
        assert np.all(d.group.to_numpy()[selected] == group) and np.all(target[selected] == 0)
        hardness.append([len(selected), pctr[selected].mean(), cosine[selected].mean()])
        groups.append((group, np.r_[pos, selected], len(pos)))
    return groups, ids, target, np.mean(hardness, axis=0)


def train_day(day, block, opt, mode):
    groups, ids, y, stats = examples(day, mode)
    hidden = state(day)
    store = Vectors(day)
    order = np.random.default_rng(210 + day).permutation(len(groups))
    losses = []
    block.train()
    for start in range(0, len(order), 64):
        batch = [groups[i] for i in order[start : start + 64]]
        query = embed(block, hidden, [x[0] for x in batch])
        indices = np.concatenate([x[1] for x in batch])
        titles = torch.from_numpy(store.take(ids[indices, 1]))
        local = torch.repeat_interleave(
            torch.arange(len(batch)), torch.tensor([len(x[1]) for x in batch])
        )
        logits = (query[local] * titles).sum(1) / 0.07
        gain = torch.tensor(y[indices], dtype=torch.float32)
        
        negsum = torch.zeros(len(batch)).index_add_(0, local, logits.exp() * (gain == 0))
        total = torch.zeros(len(batch)).index_add_(0, local, gain)
        loss = (F.softplus(negsum.log()[local] - logits) * gain / total[local]).sum() / len(batch)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
        opt.step()
        losses.append(loss.item() * len(batch))
    record = dict(
        day=day,
        mode=mode,
        groups=len(groups),
        loss=sum(losses) / len(groups),
        negatives=stats[0],
        neg_pctr=stats[1],
        neg_cosine=stats[2],
    )
    print(record, flush=True)
    return record


@torch.no_grad()
def score(day, block):
    d, ids, bounds = rows(day)
    hidden = state(day)
    block.eval()
    q = torch.cat(
        [
            embed(block, hidden, range(i, min(i + 128, len(hidden))))
            for i in range(0, len(hidden), 128)
        ]
    ).numpy()
    store = Vectors(day)
    scores = np.empty(len(d), dtype=np.float32)
    for start in range(0, len(d), 10000):
        ix = slice(start, start + 10000)
        titles = store.take(ids[ix, 1])
        scores[ix] = np.einsum("ij,ij->i", q[d.group.to_numpy()[ix]], titles)
    return scores


def main():
    encoder = base()
    tok = BertTokenizerFast.from_pretrained(
        ENCODER, local_files_only=True, clean_up_tokenization_spaces=False
    )
    for day in DAYS:
        cache_queries(day, encoder, tok)
    train_modes(encoder, ["hard", "random", "pctr", "all"]).to_csv(
        "results/contrastive/training.csv", index=False
    )


def train_modes(encoder, modes):
    import copy

    reports = []
    original = encoder.encoder.layer[-1]
    for mode in modes:
        torch.manual_seed(42)
        block = copy.deepcopy(original)
        opt = torch.optim.AdamW(block.parameters(), lr=3e-5, weight_decay=0.01)
        for day in range(3 if mode == "random" else 5):
            reports.append(train_day(day, block, opt, mode))
            assert not torch.equal(
                block.attention.self.query.weight, original.attention.self.query.weight
            )
            if day <= 2:
                val = day + 2
                scores = score(val, block)
                np.save(f"cache/ft_{mode}_{val}.npy", scores)
                print(mode, val, metric(rows(val)[0], scores).mean(), flush=True)
                torch.save(block.state_dict(), f"models/ft_{mode}_day{day}.pt")
        if mode != "random":
            torch.save(block.state_dict(), f"models/ft_{mode}_final.pt")
    return pd.DataFrame(reports)


if __name__ == "__main__":
    main()
