"""Контекстная модель со сглаженными эффектами товара, устройства и пары."""

import argparse
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment import datasets, save_result
from prepare import ROOT
from sequence_net import CandidateScorer, encode_cats, encode_dense, load_sequences


SNAPSHOTS = (4, 6, 8)
ENTITY_KEYS = (("item_id",), ("user_id",), ("user_id", "category"), ("user_id", "item_id"))


def entity_index(frame, fields):
    if len(fields) == 1:
        return pd.Index(frame[fields[0]])
    return pd.MultiIndex.from_frame(frame[list(fields)])


def entities(fit, ctx):
    training = []
    evaluation = []
    supports = []
    for fields, support in zip(ENTITY_KEYS, (3, 3, 3, 2)):
        keys = entity_index(fit, fields)
        counts = keys.value_counts()
        common = counts[counts >= support]
        training.append(common.index.get_indexer(keys) + 1)
        evaluation.append(common.index.get_indexer(entity_index(ctx, fields)) + 1)
        supports.append(np.r_[0., 1 / common.to_numpy(np.float32)].astype(np.float32))
    return np.column_stack(training).astype(np.int32), np.column_stack(evaluation).astype(np.int32), supports


class JointScorer(nn.Module):
    def __init__(self, dense_size, fields, embedding_size, supports, variant):
        super().__init__()
        self.core = CandidateScorer(dense_size, fields, embedding_size, "current", False)
        self.variant = variant
        sizes = (9, 9, 1, 1) if variant == "factors" else (1, 1, 1, 1)
        self.effects = nn.ModuleList(nn.Embedding(len(s), size, padding_idx=0) for s, size in zip(supports, sizes))
        for i, (effect, support) in enumerate(zip(self.effects, supports)):
            self.register_buffer(f"support_{i}", torch.as_tensor(support))
            with torch.no_grad():
                effect.weight[:, 0].zero_()
                effect.weight[0].zero_()
                nn.init.normal_(effect.weight[1:, 1:], std=.08)
        self.register_buffer("dropout_rate", torch.tensor([.10, .20, .25, .35]))

    def forward(self, dense, category, ids, *items):
        if self.training:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.dropout_rate, 0)
        effects = [effect(ids[:, n]) for n, effect in enumerate(self.effects)]
        logits = self.core(dense, category, *items) + sum(effect[:, 0] for effect in effects)
        if self.variant == "factors":
            logits = logits + (effects[0][:, 1:] * effects[1][:, 1:]).sum(-1)
        penalty = 0.
        if self.training:
            for n, (effect, strength) in enumerate(zip(effects, (1.5, 3.0, 4.0, 4.0))):
                denominator = getattr(self, f"support_{n}")[ids[:, n]]
                penalty = penalty + strength * (denominator * effect.square().sum(-1)).mean()
        return logits, penalty


def data(cut, content):
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(cut, "cold_market")
    numeric, val_numeric, _ = encode_dense(x, z, config["categorical"])
    cats, val_cats, vocab = encode_cats(x, z, fit, ctx, config["categorical"], False)
    train_ids, val_ids, support = entities(fit, ctx)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    split = "val" if cut == "official" else "train"
    train = tuple(torch.as_tensor(col, device=device) for col in (numeric, cats, train_ids))
    val = tuple(torch.as_tensor(col, device=device) for col in (val_numeric, val_cats, val_ids))
    train += load_sequences("train", train_rows, device)
    val += load_sequences(split, val_rows, device)
    filename = "catalog-raw.npy" if content == "raw" else "catalog.npy"
    catalog = torch.as_tensor(np.load(ROOT / filename), device=device)
    return train, val, catalog, support, [len(v)+1 for v in vocab], y, labels, fit, ctx, device


def scores(model, val, catalog):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(*(col[i:i+8192] for col in val), catalog)[0].sigmoid().cpu().numpy()
            for i in range(0, len(val[0]), 8192)
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--variant", choices=("bias", "factors"), required=True)
    parser.add_argument("--content", choices=("pca", "raw"), default="pca")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    train, val, catalog, support, fields, y, labels, fit, ctx, device = data(args.cut, args.content)
    model = JointScorer(train[0].shape[1], fields, catalog.shape[1], support, args.variant).to(device)
    name = f"joint-{args.variant}-{args.content}-{args.cut}"
    if args.verify:
        snapshots = []
        for epoch in SNAPSHOTS:
            model.load_state_dict(torch.load(ROOT / f"{name}-{epoch}.pt", map_location="cpu", weights_only=True))
            snapshots.append(scores(model, val, catalog))
        expected = pd.read_parquet(ROOT / f"{name}.parquet")["click_probability"].loc[labels.index]
        np.testing.assert_array_equal(np.mean(snapshots, axis=0), expected)
        print(name, "max delta 0.0")
        return
    print(name, len(y), len(labels), [len(v) for v in support], device, flush=True)
    timer = perf_counter()
    target = torch.as_tensor(y.to_numpy(np.float32), device=device)
    optimizer = torch.optim.AdamW([
        {"params": model.core.parameters(), "lr": .0012, "weight_decay": .0035},
        {"params": model.effects.parameters(), "lr": .018, "weight_decay": 0.},
    ])
    objective = nn.BCEWithLogitsLoss()
    random = np.random.default_rng(42)
    snapshots = []
    for epoch in range(1, SNAPSHOTS[-1] + 1):
        model.train()
        if epoch == SNAPSHOTS[0]:
            for group in optimizer.param_groups:
                group["lr"] *= .55
        for batch in np.array_split(random.permutation(len(y)), math.ceil(len(y) / 4096)):
            ids = torch.as_tensor(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits, penalty = model(*(col[ids] for col in train), catalog)
            loss = objective(logits, target[ids]) + penalty
            loss.backward()
            optimizer.step()
        if epoch in SNAPSHOTS:
            snapshots.append(scores(model, val, catalog))
            if args.cut == "official":
                torch.save({k: p.cpu() for k, p in model.state_dict().items()}, ROOT / f"{name}-{epoch}.pt")
            print(name, "epoch", epoch, round(perf_counter() - timer, 1), flush=True)
    save_result(name, labels, np.mean(snapshots, axis=0), ctx, fit, {"seconds": perf_counter()-timer})


if __name__ == "__main__":
    main()
