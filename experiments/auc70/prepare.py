"""Подготовка контекста и последовательностей для экспериментов с кликами."""

import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.content import fit_projection
from src.history_features import BATCH_SIZE, history_indices, load_embeddings
from src.past import absolute_minute
from src.stream_features import read_stream
from src.tabular import HISTORY, augment, indexed, load_split, model_config

SOURCE = Path(__file__).resolve().parent
ROOT = Path("artifacts/auc70")
RECENT_COUNT = 20
VISIT_COUNT = 30


def visit_sequences(data, split, item_ids):
    n = pq.ParquetFile(data / f"{split}.parquet").metadata.num_rows
    listing = np.zeros((n, VISIT_COUNT), dtype=np.int32)
    ages = np.zeros_like(listing, dtype=np.float32)
    start = 0
    cols = ["row_id", "item_id", "history.list.element.item_id", "history.list.element.recency_rank",
            "history.list.element.hours_before_training"]
    for batch in pq.ParquetFile(data / f"{split}.parquet").iter_batches(batch_size=BATCH_SIZE, columns=cols):
        rows, _, viewed = history_indices(batch, item_ids)
        history = batch["history"].flatten()
        rank = history.field("recency_rank").to_numpy(zero_copy_only=False)
        age = history.field("hours_before_training").to_numpy(zero_copy_only=False)
        valid = (rank >= 1) & (rank <= VISIT_COUNT) & (viewed >= 0)
        i = rows[valid] + start
        slot = rank[valid].astype(int) - 1
        listing[i, slot] = viewed[valid] + 1
        ages[i, slot] = np.log1p(np.nan_to_num(age[valid], nan=0.0).clip(0))
        start += len(batch)
    assert start == n
    return listing, ages


def recent_sequences(keys, ids, item_ids):
    all_minutes = absolute_minute(keys).to_numpy()
    minute = all_minutes - all_minutes.min()
    width = int(minute.max()) + 1
    user, _ = pd.factorize(keys.user_id, use_na_sentinel=False)
    item = item_ids.get_indexer(keys.item_id) + 1
    packed = user * width + minute
    # Порядок внутри прошлой минуты нужен лишь для обрезания длины истории.
    order = np.lexsort((item, packed))
    current = keys.index.get_indexer(ids)
    assert (current >= 0).all()
    ends = np.searchsorted(packed[order], packed[current], side="left")
    seq = np.zeros((len(ids), RECENT_COUNT), dtype=np.int32)
    age = np.zeros_like(seq, dtype=np.float32)
    same_session = np.zeros_like(seq, dtype=np.uint8)
    sessions = keys.session_id.to_numpy()
    for start in range(0, len(ids), BATCH_SIZE):
        target = current[start:start + BATCH_SIZE]
        at = ends[start:start + BATCH_SIZE, None] - np.arange(1, RECENT_COUNT + 1)
        previous = order[at.clip(0)]
        gap = minute[target, None] - minute[previous]
        valid = (at >= 0) & (user[target, None] == user[previous]) & (gap > 0) & (gap <= 1440)
        stop = start + len(target)
        seq[start:stop] = np.where(valid, item[previous], 0)
        age[start:stop] = np.log1p(np.where(valid, gap, 0) / 60.)
        same_session[start:stop] = valid & (sessions[target, None] == sessions[previous])
    return seq, age, same_session


def catalog(mods):
    projection = fit_projection(mods, 64, 42)
    coords = []
    for name, (vectors, valid) in mods.items():
        model = projection[name]
        reduced = np.zeros((len(vectors) + 1, model.n_components_ + 1), dtype=np.float32)
        ok = np.flatnonzero(valid) + 1
        reduced[ok, :-1] = model.transform(vectors[valid]) / np.sqrt(model.explained_variance_.clip(1e-8))
        reduced[ok, -1] = 1
        coords.append(reduced)
    return np.concatenate(coords, axis=1)


def raw_catalog(mods):
    features = np.concatenate([
        np.column_stack((values * 10., present.astype("float32")))
        for values, present in mods.values()
    ], axis=1)
    return np.vstack([np.zeros((1, features.shape[1]), np.float32), features])


def window_features(x, keys, ids):
    minute = absolute_minute(keys).to_numpy()
    minute = minute - minute.min() + 180
    stride = int(minute.max()) + 1
    selected = keys.index.get_indexer(ids)
    prices = np.log1p(keys.price.to_numpy(dtype=np.float64))
    groups = {"device": ["user_id"], "session": ["session_id"], "item": ["item_id"],
              "category": ["category"], "subcategory": ["subcategory"],
              "device_subcategory": ["user_id", "subcategory"], "session_item": ["session_id", "item_id"]}
    out = {}
    for name, fields in groups.items():
        code = keys.groupby(fields, sort=False, dropna=False).ngroup().to_numpy(np.int64)
        packed = code * stride + minute
        order = np.argsort(packed, kind="stable")
        events = packed[order]
        current = packed[selected]
        ends = np.searchsorted(events, current, side="left")
        counts = []
        for window in (5, 15, 60, 180):
            left = np.searchsorted(events, current - window)
            count = ends - left
            counts.append(count)
            out[f"volume_{name}_{window}"] = np.log1p(count).astype(np.float32)
        out[f"velocity_{name}"] = (np.log1p(counts[1]) - np.log1p(counts[-1])).astype(np.float32)
        if name in ("device", "session", "subcategory"):
            sums = np.r_[0., np.cumsum(prices[order])]
            squares = np.r_[0., np.cumsum(np.square(prices[order]))]
            left = np.searchsorted(events, current - 180)
            n = counts[-1]
            avg = np.divide(sums[ends] - sums[left], n, out=np.full(len(n), np.nan), where=n>0)
            var = np.divide(squares[ends]-squares[left], n, out=np.full(len(n), np.nan), where=n>0) - avg**2
            out[f"price_dev_{name}"] = (prices[selected] - avg).astype(np.float32)
            out[f"price_std_{name}"] = np.sqrt(var.clip(0)).astype(np.float32)
    for name in ("category", "subcategory"):
        out[f"item_share_{name}"] = out["volume_item_180"] - out[f"volume_{name}_180"]
    angle = minute[selected] * 2 * np.pi / (60 * 24)
    out["clock_sin"] = np.sin(angle).astype(np.float32)
    out["clock_cos"] = np.cos(angle).astype(np.float32)
    return x.join(pd.DataFrame(out, index=x.index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    args = parser.parse_args()
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    ROOT.mkdir(parents=True, exist_ok=True)
    config = model_config(tomllib.loads(Path("configs/tabular.toml").read_text()), "affinity")
    x, y = load_split(data, Path("artifacts/history"), args.split, config, HISTORY["text-image"])
    x, _ = augment(x, data, args.split, config)
    keys, ids = read_stream(data, args.split)
    assert ids.equals(x.index)
    item_ids, mods = load_embeddings(data)
    raw_item = pq.read_table(data / "item_embeddings.parquet", columns=["item_id"])["item_id"].to_pandas()
    assert item_ids.equals(pd.Index(raw_item))
    if args.split == "train":
        np.save(ROOT / "catalog.npy", catalog(mods))
        np.save(ROOT / "catalog-raw.npy", raw_catalog(mods))
    x.to_parquet(ROOT / f"base-{args.split}.parquet")
    window_features(x, keys, ids).to_parquet(ROOT / f"windows-{args.split}.parquet")
    current = keys.loc[ids]
    current[["user_id", "item_id", "session_id", "request_id", "category", "day_index", "hour", "minute"]].to_parquet(
        ROOT / f"context-{args.split}.parquet"
    )
    y.to_frame().to_parquet(ROOT / f"labels-{args.split}.parquet")
    items = item_ids.get_indexer(current.item_id).astype(np.int32) + 1
    within = visit_sequences(data, args.split, item_ids)
    recent = recent_sequences(keys, ids, item_ids)
    np.savez_compressed(ROOT / f"sequences-{args.split}.npz", items=items, visits=within[0], visit_age=within[1],
                        recent=recent[0], recent_age=recent[1], in_session=recent[2])
    print(args.split, x.shape, "history", np.any(within[0] > 0, axis=1).mean(),
          "earlier exposures", np.any(recent[0] > 0, axis=1).mean(), flush=True)


if __name__ == "__main__":
    main()
