"""Модель клика с вниманием к истории относительно текущего объявления."""

import argparse
import math
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from experiment import datasets, save_result
from prepare import ROOT


class CrossHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, 192), nn.LayerNorm(192))
        self.crosses = nn.ModuleList(
            nn.Sequential(nn.Linear(192, 24, bias=False), nn.Linear(24, 192))
            for _ in range(3)
        )
        self.head = nn.Sequential(nn.Linear(384, 128), nn.BatchNorm1d(128), nn.SiLU(),
                                  nn.Dropout(.18), nn.Linear(128, 1))

    def forward(self, features):
        source = self.project(features)
        state = source
        for cross in self.crosses:
            state = state + source * cross(state)
        return self.head(torch.cat((state, source), dim=1))


class CandidateScorer(nn.Module):
    def __init__(self, dense_size, sizes, content_size, variant, use_ids, item_effects=False):
        super().__init__()
        self.variant = variant
        self.id_fields = 2 if use_ids else int(item_effects)
        self.cat = nn.ModuleList(nn.Embedding(size, min(12, max(3, round(size ** .26))), padding_idx=0) for size in sizes)
        self.encode = nn.Sequential(nn.Linear(content_size, 64), nn.LayerNorm(64), nn.SiLU())
        self.queries = nn.ModuleList(nn.Linear(64, 64) for _ in range(2 if variant == "sequence" else int(variant == "visits")))
        self.age = nn.ModuleList(nn.Linear(2, 1) for _ in self.queries)
        head_size = dense_size + 64 + sum(e.embedding_dim for e in self.cat) + len(self.queries) * 128
        self.head = nn.Sequential(nn.Linear(head_size, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(.18),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 1))
        if variant == "cross":
            self.head = CrossHead(head_size)

    def forward(self, dense, category, item, visits, visit_age, recent, recent_age, same_session, content):
        if self.training:
            rate = torch.full((len(self.cat),), .12, device=category.device)
            if self.id_fields:
                rate[-self.id_fields:] = .55
            category = category.masked_fill(torch.rand(category.shape, device=category.device) < rate, 0)
        candidate = self.encode(content[item])
        features = [dense, candidate, *[field(category[:, i]) for i, field in enumerate(self.cat)]]
        streams = ((visits, visit_age, torch.zeros_like(visit_age)), (recent, recent_age, same_session))
        for query, age_model, (sequence, age, in_session) in zip(self.queries, self.age, streams):
            tokens = self.encode(content[sequence])
            valid = sequence.ne(0)
            score = (query(candidate).unsqueeze(1) * tokens).sum(-1) / math.sqrt(64)
            score = score + age_model(torch.stack((age, in_session), dim=-1)).squeeze(-1)
            weights = score.masked_fill(~valid, -1e4).softmax(-1) * valid
            profile = (tokens * weights.unsqueeze(-1)).sum(1)
            features.extend((profile, candidate * profile))
        return self.head(torch.cat(features, dim=1)).squeeze(1)


def encode_dense(train, val, fields):
    left = train.drop(columns=fields).to_numpy(np.float32, copy=True)
    right = val.drop(columns=fields).to_numpy(np.float32, copy=True)
    missing = np.flatnonzero(~np.isfinite(left).all(axis=0))
    mean = np.nanmean(left, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.nanstd(left, axis=0)
    std = np.where(std > 1e-5, std, 1)

    def transform(values):
        indicators = ~np.isfinite(values[:, missing])
        values -= mean
        values /= std
        np.clip(values, -10., 10., out=values)
        np.nan_to_num(values, copy=False)
        return np.concatenate([values, indicators.astype(np.float32)], axis=1)

    return transform(left), transform(right), {"mean": mean, "std": std, "missing": missing}


def encode_cats(train, val, fit_keys, eval_keys, fields, use_ids, item_effects=False):
    lookups, left, right = [], [], []
    pairs = [(train[c], val[c], 20) for c in fields]
    if use_ids:
        pairs.extend((fit_keys[c], eval_keys[c], 20) for c in ("item_id", "user_id"))
    elif item_effects:
        pairs.append((fit_keys["item_id"], eval_keys["item_id"], 8))
    for a, b, support in pairs:
        counts = a.value_counts()
        dictionary = pd.Index(counts[counts >= support].index)
        left.append(dictionary.get_indexer(a) + 1)
        right.append(dictionary.get_indexer(b) + 1)
        lookups.append(dictionary)
    return np.stack(left, axis=1).astype(np.int32), np.stack(right, axis=1).astype(np.int32), lookups


def load_sequences(split, rows, d):
    with np.load(ROOT / f"sequences-{split}.npz") as f:
        return tuple(torch.as_tensor(f[k][rows], device=d) for k in
                     ("items", "visits", "visit_age", "recent", "recent_age", "in_session"))


def score(model, arrays, catalog, size):
    model.eval()
    block = size * 2
    with torch.inference_mode():
        return np.concatenate([model(*(x[i:i+block] for x in arrays), catalog).sigmoid().cpu().numpy()
                               for i in range(0, len(arrays[0]), block)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--variant", choices=("current", "visits", "sequence", "cross"), required=True)
    parser.add_argument("--features", choices=("base", "windows", "feed_windows",
                                               "cold_history", "cold_profile", "cold_graph", "cold_market",
                                               "collaborative", "audience"), default="windows")
    parser.add_argument("--content", choices=("pca", "raw"), default="pca")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--use-ids", action="store_true")
    parser.add_argument("--item-effects", action="store_true")
    parser.add_argument("--cold-weight", type=float, default=1.)
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.cold_weight) or args.cold_weight < 1:
        parser.error("--cold-weight должен быть не меньше единицы")
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(args.cut, args.features)
    numeric, val_numeric, transform = encode_dense(x, z, config["categorical"])
    category, val_cat, vocab = encode_cats(x, z, fit, ctx, config["categorical"], args.use_ids, args.item_effects)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    input_arrays = (torch.as_tensor(numeric, device=device), torch.as_tensor(category, device=device),
                    *load_sequences("train", train_rows, device))
    val_split = "val" if args.cut == "official" else "train"
    val_arrays = (torch.as_tensor(val_numeric, device=device), torch.as_tensor(val_cat, device=device),
                  *load_sequences(val_split, val_rows, device))
    filename = "catalog.npy" if args.content == "pca" else "catalog-raw.npy"
    catalog = torch.as_tensor(np.load(ROOT / filename), device=device)
    y_tensor = torch.as_tensor(y.to_numpy(np.float32), device=device)
    row_weights = None
    if args.cold_weight > 1:
        weight = np.where(x["user_id_log_shows"].eq(0), args.cold_weight, 1.).astype(np.float32)
        row_weights = torch.as_tensor(weight, device=device)
    model = CandidateScorer(numeric.shape[1], [len(v)+1 for v in vocab], catalog.shape[1], args.variant,
                            args.use_ids, args.item_effects).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.0035)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none" if row_weights is not None else "mean")
    timer = perf_counter()
    size = 4096
    suffix = "-ids" if args.use_ids else ""
    if args.content == "raw":
        suffix += "-raw"
    if args.rank:
        suffix += "-rank"
    if args.item_effects:
        suffix += "-items"
    if row_weights is not None:
        suffix += f"-cold{args.cold_weight:g}"
    tag = f"net-{args.variant}-{args.features}-{args.cut}-s{args.seed}{suffix}"
    print(tag, device, len(y), len(labels), numeric.shape[1], flush=True)
    snapshots = []
    for epoch in range(1, args.epochs+1):
        model.train()
        if epoch == 4:
            optimizer.param_groups[0]["lr"] *= .5
        batches = np.array_split(rng.permutation(len(y)), math.ceil(len(y)/size))
        for positions in batches:
            index = torch.as_tensor(positions, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(array[index] for array in input_arrays), catalog)
            clicked = y_tensor[index]
            loss = loss_fn(logits, clicked)
            if row_weights is not None:
                weight = row_weights[index]
                loss = (loss * weight).sum() / weight.sum()
            if args.rank:
                shuffled = torch.roll(logits, 1)
                pairs = clicked * (1 - torch.roll(clicked, 1))
                rank_loss = (nn.functional.softplus(shuffled - logits) * pairs).sum() / pairs.sum().clamp_min(1)
                loss = loss + .25 * rank_loss
            loss.backward()
            optimizer.step()
        if epoch in (2, 3, 4, args.epochs):
            pred = score(model, val_arrays, catalog, size)
            print("epoch", epoch, f"AUC {roc_auc_score(labels, pred):.8f}", f"{perf_counter()-timer:.1f} s", flush=True)
            if epoch in (3, 4, args.epochs):
                snapshots.append(pred)
                if args.cut == "official":
                    torch.save({k: p.cpu() for k, p in model.state_dict().items()}, ROOT / f"{tag}-{epoch}.pt")
    save_result(tag, labels, np.mean(snapshots, axis=0), ctx, fit,
                {"training_seconds": perf_counter()-timer, "epochs": args.epochs, "seed": args.seed, "device": device})
    if args.cut == "official":
        joblib.dump({"numeric": transform, "vocab": vocab, "config": config, "variant": args.variant,
                     "content": args.content, "use_ids": args.use_ids, "rank": args.rank,
                     "item_effects": args.item_effects}, ROOT / f"{tag}-pre.joblib")


if __name__ == "__main__":
    main()
