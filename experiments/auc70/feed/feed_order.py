"""Относительный порядок объявлений по их первым показам в прошлых сессиях."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feed_position import LOOKBACK, SMOOTHING, earlier_rows
from prepare import ROOT
from src.past import absolute_minute
from src.stream_features import read_stream


def feed_order(keys):
    minute = absolute_minute(keys).to_numpy() + LOOKBACK
    stride = int(minute.max()) + 1
    item, _ = pd.factorize(keys.item_id)
    if (item < 0).any():
        raise ValueError("Для сравнения порядка нужен item_id каждого показа.")
    first = (
        keys[["session_id"]].assign(item=item, minute=minute)
        .groupby(["session_id", "item"], sort=False, as_index=False)["minute"].min()
    )
    time = first.minute.to_numpy()
    code = first.item.to_numpy()
    order, start, end, _ = earlier_rows(first, time, stride, ["session_id"])
    size = end - start
    offsets = np.cumsum(size) - size
    prev = order[np.repeat(start - offsets, size) + np.arange(size.sum())]

    # Сравнение становится известным в минуту более позднего показа.
    wins = code[prev] * stride + np.repeat(time, size)
    losses = code * stride + time
    current = item * stride + minute
    begin = item * stride
    output = {}
    win_events = np.sort(wins)
    loss_order = np.argsort(losses)
    loss_events = losses[loss_order]
    loss_total = np.r_[0, np.cumsum(size[loss_order])]
    win_end = np.searchsorted(win_events, current, side="left")
    loss_end = np.searchsorted(loss_events, current, side="left")
    for window, left in (("all", begin), ("6h", current - LOOKBACK)):
        ahead = win_end - np.searchsorted(win_events, left)
        behind = loss_total[loss_end] - loss_total[np.searchsorted(loss_events, left)]
        total = ahead + behind
        output[f"feed_order_earlier_rate_{window}"] = (ahead + SMOOTHING / 2) / (total + SMOOTHING)
        output[f"feed_order_log_pairs_{window}"] = np.log1p(total)
    return pd.DataFrame(output, index=keys.index, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    split = parser.parse_args().split
    keys, ids = read_stream(Path(os.environ.get("AVITO_DATA_DIR", "data")), split)
    behavior = pd.read_parquet(ROOT / f"behavior-{split}.parquet")
    assert ids.equals(behavior.index)
    order = feed_order(keys).loc[ids]
    behavior.join(order).to_parquet(ROOT / f"feed_order-{split}.parquet")
    print(split, len(ids), "historical comparisons", int(order["feed_order_log_pairs_all"].gt(0).sum()))


if __name__ == "__main__":
    main()
