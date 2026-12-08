"""Поправка по ошибкам прогноза на более ранних временных срезах train."""

import argparse

import numpy as np
import pandas as pd
import torch

from choose import prediction
from cold.assess import current_cut
from experiment import save_result
from joint import entity_index
from prepare import ROOT
from src.past import absolute_minute


BASE = "lightgbm-cold_market_tree-{cut}-125"


def training_errors(cut, train):
    max_hour = 48 if cut == "official" else int(cut)
    labels = pd.read_parquet(ROOT / "labels-train.parquet")["clicked"]
    minute = absolute_minute(train)
    parts = []
    for hour in range(12, max_hour, 12):
        ids = train.index[(minute >= hour * 60) & (minute < (hour + 12) * 60)]
        table = pd.read_parquet(ROOT / (BASE.format(cut=hour) + ".parquet"))
        p = table["click_probability"].loc[ids].to_numpy()
        frame = train.loc[ids, ["category", "item_id", "user_id"]].copy()
        frame["error"] = labels.loc[ids].to_numpy() - p
        frame["variance"] = p * (1 - p)
        parts.append(frame)
    return pd.concat(parts)


def offsets(errors, ctx, fields, shrink):
    group = entity_index(errors, fields)
    code, values = pd.factorize(group)
    resid = np.bincount(code, weights=errors.error)
    support = np.bincount(code, weights=errors.variance)
    delta = (resid / (support + shrink)).clip(-1, 1)
    return pd.Series(delta, index=values).reindex(entity_index(ctx, fields)).fillna(0).to_numpy()


def load_catalog():
    catalog = np.load(ROOT / "catalog.npy")
    width = catalog.shape[1] // 2
    fields = []
    for i in range(2):
        table = catalog[:, i * width:i * width + 32]
        norm = np.linalg.norm(table, axis=1)
        fields.append(table / np.maximum(norm[:, None], 1e-8))
    return np.concatenate(fields, axis=1).astype(np.float32) / np.sqrt(np.float32(2))


def neighbor_delta(query, reference, table, value, support, device):
    if len(reference) < 2:
        return np.zeros(len(query))
    vectors = torch.as_tensor(table[reference], device=device)
    references = torch.as_tensor(reference.copy(), device=device)
    bias = torch.as_tensor(value.astype(np.float32), device=device)
    power = torch.as_tensor(support.astype(np.float32), device=device)
    parts = []
    for start in range(0, len(query), 1024):
        subset = query[start:start+1024]
        items = torch.as_tensor(subset, device=device)
        features = torch.as_tensor(table[subset], device=device)
        sim = features @ vectors.T
        sim = sim.masked_fill(items[:, None] == references, -2.)
        neighbors, at = sim.topk(min(24, len(reference)), dim=1)
        weights = ((neighbors - 0.6) / 0.12).exp() * power[at] * neighbors.gt(0.20)
        score = (bias[at] * weights).sum(1) / (weights.sum(1) + 1.)
        parts.append(score.cpu().numpy())
    return np.concatenate(parts)


def smooth(errors, target, key_to_position, device):
    grouped = errors.groupby(["category", "item_id"], observed=True, sort=False)[["error", "variance"]].sum()
    query = target[["category", "item_id"]].drop_duplicates()
    table = load_catalog()
    parts = []
    seen = grouped.index.get_level_values("category")
    for category, rows in query.groupby("category", observed=True, sort=False):
        if category not in seen:
            parts.append(pd.Series(0., index=pd.MultiIndex.from_frame(rows)))
            continue
        reference = grouped.loc[category]
        position = key_to_position.reindex(reference.index).to_numpy(dtype=np.int32)
        items = key_to_position.reindex(rows.item_id).to_numpy(dtype=np.int32)
        support = reference["variance"].to_numpy()
        effects = (reference["error"].to_numpy() / (support + 2.5)).clip(-1, 1)
        delta = neighbor_delta(items, position, table, effects, support / (support + 1), device)
        parts.append(pd.Series(delta, index=pd.MultiIndex.from_frame(rows)))
    return pd.concat(parts).reindex(pd.MultiIndex.from_frame(target[["category", "item_id"]])).to_numpy()


def item_positions(cut, train, ctx):
    with np.load(ROOT / "sequences-train.npz") as seq:
        train_codes = seq["items"]
    raw_keys = pd.read_parquet(ROOT / "context-train.parquet", columns=["item_id"])
    keys = raw_keys.loc[train.index]
    codes = pd.Series(train_codes, index=raw_keys.index).loc[keys.index]
    if cut == "official":
        with np.load(ROOT / "sequences-val.npz") as seq:
            more = pd.Series(seq["items"], index=ctx.index)
    else:
        more = pd.Series(train_codes, index=raw_keys.index).loc[ctx.index]
    ids = pd.concat([keys["item_id"], ctx.item_id])
    out = pd.Series(pd.concat([codes, more]).to_numpy(), index=ids.to_numpy())
    return out[~out.index.duplicated()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    args = parser.parse_args()
    fit, ctx, labels, _ = current_cut(args.cut)
    errors = training_errors(args.cut, fit)
    assert absolute_minute(fit).loc[errors.index].max() < absolute_minute(ctx).min()
    base = prediction(BASE, args.cut, ctx.index)
    head = np.log(base / (1 - base))
    entity = (
        offsets(errors, ctx, ("item_id",), 5.)
        + offsets(errors, ctx, ("user_id",), 8.)
        + offsets(errors, ctx, ("user_id", "category"), 12.)
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    neighborhood = smooth(errors, ctx, item_positions(args.cut, fit, ctx), device)
    for name, shift in (("entity", entity), ("neighbors", neighborhood), ("both", entity + neighborhood)):
        p = 1 / (1 + np.exp(-head - shift))
        save_result(f"residual-{name}-{args.cut}", labels, p, ctx, fit,
                    {"calibration_rows": len(errors), "device": device})


if __name__ == "__main__":
    main()
