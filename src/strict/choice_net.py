import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common.metrics import metric, weights
from src.strict.models import matrix

torch.set_num_threads(3)


def inputs(d):
    
    names = [
        "pctr",
        "pctr_mean",
        "pctr_ratio",
        "z_pctr",
        "pctr_rank",
        "pctr_gap",
        "item_age_days",
        "item_age_days_rank",
        "price",
        "price_rank",
        "median_price_ratio",
        "abs_user",
        "abs_user_pct",
        "user_item_views_7d",
        "user_item_hours_since_view",
        "user_logcat_views_7d",
        "user_logcat_view_share_7d",
        "price_vs_user_logcat_median_7d",
        "history_fraction",
        "word_coverage",
        "prefix_coverage",
        "word_coverage_pct",
        "title_length",
        "query_length",
        "missing_codes",
        "trigram_iou",
        "trigram_iou_pct",
        "trigram_recall",
        "exact",
        "starts",
        "bm25_rank",
        "stem_bm25_rank",
        "cosine",
        "cos_rank",
        "cos_centered",
        "cos_gap",
        "nn_max",
        "nn5",
        "nn_price",
        "nn_pctr",
        "nn_relevance",
        "centrality",
        "prev_diff",
        "prev_gap",
        "same_title",
        "group_size",
        "price_zero",
    ]
    if "cosine" not in d:
        names = [c for c in names if not c.startswith(("cos", "nn")) and c != "centrality"]
    x = d[names].copy()
    for col in [
        "price",
        "item_age_days",
        "user_item_hours_since_view",
        "user_logcat_views_7d",
        "same_title",
    ]:
        x[col] = np.log1p(x[col])
    x["has_previous"] = d.prev_gap.notna()
    x["seen_item"] = d.user_item_views_7d > 0
    x["has_budget"] = d.abs_user.notna()
    x["abs_prev"] = d.prev_diff.abs()
    return torch.from_numpy(x.fillna(0).to_numpy(dtype="float32"))


class ChoiceNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.category = nn.Embedding(128, 6)
        self.encode = nn.Sequential(
            nn.Linear(width + 6, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 32), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x, category, group, sizes):
        h = self.encode(torch.cat([x, self.category(category)], dim=1))
        context = h.new_zeros((len(sizes), h.shape[1])).index_add_(0, group, h) / sizes[:, None]
        return self.head(torch.cat([h, context[group]], dim=1)).flatten()


def tensors(d, stats=None):
    raw = inputs(d)
    if stats is None:
        stats = (raw.mean(0), raw.std(0).clamp(min=0.001))
    x = ((raw - stats[0]) / stats[1]).clamp(-5, 5)
    cat = torch.tensor(d.category.to_numpy(), dtype=torch.long)
    group = torch.tensor(d.group.to_numpy(), dtype=torch.long)
    sizes = torch.bincount(group)
    return (x, cat, group, sizes), stats


def train_network(d, seed=42):
    torch.manual_seed(seed)
    (x, cat, group, sizes), stats = tensors(d)
    gains = torch.tensor(d.target.to_numpy() * weights(d), dtype=torch.float32)
    model = ChoiceNet(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)])
    for epoch in range(9):
        if epoch == 6:
            opt.param_groups[0]["lr"] = 0.001
        for batch in torch.randperm(len(sizes)).split(128):
            counts = sizes[batch]
            local = torch.repeat_interleave(torch.arange(len(batch)), counts)
            starts = counts.cumsum(0) - counts
            rows = offsets[batch][local] + torch.arange(len(local)) - starts[local]
            logits = model(x[rows], cat[rows], local, counts)
            total = logits.new_zeros(len(batch)).index_add_(0, local, logits.exp())
            loss = -(gains[rows] * (logits - total.log()[local])).sum() / len(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), stats


@torch.inference_mode()
def neural_score(d, model, stats):
    values, _ = tensors(d, stats)
    return model(*values).numpy()


if __name__ == "__main__":
    for day in map(int, sys.argv[1:] or [2, 3, 4]):
        d = matrix(range(day - 1), "neighbors")
        val = matrix([day], "neighbors")
        scores = neural_score(val, *train_network(d))
        assert np.isfinite(scores).all()
        pd.DataFrame({"network": scores}).to_parquet(
            f"cache/safe_network_{day}.parquet", index=False
        )
        print(day, metric(val, scores).mean(), flush=True)
