"""Проверка расчета по текущей строке и доступному префиксу."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from coview import coview_features, load
from history_profile import COLUMNS, HISTORY, profile_features
from market import inputs, prices_relative
from prepare import ROOT
from src.history_features import load_embeddings
from src.past import absolute_minute


def check_coview():
    keys = pd.DataFrame({"user_id": ["a", "b", "a", "c", "d"], "day_index": 0, "hour": 0,
                         "minute": [6, 6, 7, 7, 8]})
    item = np.ones(5, dtype=np.int32)
    history = np.array([[1, 2, 2], [1, 2, 0], [1, 2, 2], [2, 3, 0], [0, 0, 0]], dtype=np.int32)
    actual = coview_features(keys, item, history, 4)
    np.testing.assert_allclose(actual["coview_item_log_popularity"], np.log1p([0, 0, 1, 2, 2]))
    np.testing.assert_allclose(actual["coview_log_pairs"], np.log1p([0, 0, 1, 2, np.nan]))
    check_prefix(keys, item, history, 4, keys.index)


def check_prefix(keys, item, history, width, ids):
    features = coview_features(keys, item, history, width)
    time = absolute_minute(keys)
    for row_id in ids:
        rows = np.flatnonzero(time.lt(time[row_id]) | keys.index.isin([row_id]))[::-1]
        prefix = coview_features(keys.iloc[rows], item[rows], history[rows], width)
        pd.testing.assert_series_equal(features.loc[row_id], prefix.loc[row_id])


def check_row_features(split, data):
    columns = [*COLUMNS, *(f"history.list.element.{field}" for field in HISTORY)]
    source = pq.ParquetFile(data / f"{split}.parquet")
    batch = next(source.iter_batches(batch_size=512, columns=columns))
    index, mods = load_embeddings(data)
    catalog = np.load(ROOT / "catalog.npy")
    full = profile_features(batch, index, mods, catalog)
    history = batch["history"]
    lengths = np.diff(history.offsets.to_numpy())
    keep = [int(np.argmax(lengths)), int(np.argmin(lengths)), 0, len(batch) - 1]
    keep = sorted(set(keep), reverse=True)
    independent = profile_features(batch.take(keep), index, mods, catalog)
    for actual, expected in zip(full, independent):
        pd.testing.assert_frame_equal(actual.iloc[keep], expected)
    return len(keep)


def check_market(split):
    keys, ids, item, catalog = inputs(split)
    time = absolute_minute(keys)
    full = prices_relative(keys, item, catalog)
    for row_id in (time.loc[ids].idxmin(), time.loc[ids].idxmax()):
        rows = np.flatnonzero(time.lt(time[row_id]) | keys.index.isin([row_id]))[::-1]
        prefix = prices_relative(keys.iloc[rows], item[rows], catalog)
        pd.testing.assert_series_equal(full.loc[row_id], prefix.loc[row_id])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    split = parser.parse_args().split
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    check_coview()
    checked = check_row_features(split, data)
    keys, item, history = load("train")
    target = keys
    if split == "val":
        target, more_items, more_history = load("val")
        keys = pd.concat([keys, target])
        item = np.concatenate([item, more_items])
        history = np.concatenate([history, more_history])
    time = absolute_minute(target)
    width = np.load(ROOT / "catalog.npy", mmap_mode="r").shape[0]
    probe = [time.idxmin(), time.idxmax()]
    check_prefix(keys, item, history, width, probe)
    check_market(split)
    print(split, "признаки строки совпали на", checked, "показах. Совместные просмотры совпали на",
          len(probe), "показах и на пяти синтетических строках. Цены проверены на двух показах.")


if __name__ == "__main__":
    main()
