"""Порядок прошлых запросов и частота ранних показов объявления."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import ROOT
from src.past import absolute_minute
from src.stream_features import read_stream


LOOKBACK = 360
SMOOTHING = 20


def earlier_rows(keys, minute, stride, fields):
    group = keys.groupby(fields, sort=False, dropna=False, observed=True).ngroup().to_numpy()
    start_of_group = group * stride
    packed = start_of_group + minute
    order = np.argsort(packed, kind="stable")
    ordered = packed[order]
    start = np.searchsorted(ordered, start_of_group)
    end = np.searchsorted(ordered, packed, side="left")
    return order, start, end, packed


def request_features(keys, minute, stride):
    requests = keys[["request_id", "session_id"]].assign(minute=minute).drop_duplicates()
    request_ids = pd.Index(requests.request_id)
    if not request_ids.is_unique or request_ids.hasnans:
        raise ValueError("У запроса должна быть одна сессия и одна минута.")
    request_row = request_ids.get_indexer(keys.request_id)
    size = np.bincount(request_row, minlength=len(requests))
    time = requests.minute.to_numpy()
    order, start, end, _ = earlier_rows(requests, time, stride, ["session_id"])
    depth = end - start

    values = np.column_stack((size, size > 1, time))
    total = np.vstack((np.zeros((1, values.shape[1]), dtype=np.int64),
                       np.cumsum(values[order], axis=0)))
    sums = total[end] - total[start]
    means = np.divide(sums, depth[:, None], out=np.full(sums.shape, np.nan),
                      where=depth[:, None] > 0)
    known = depth > 0
    age = np.full(len(depth), np.nan)
    age[known] = time[known] - time[order[start[known]]]
    stage = {
        "feed_session_log_age": np.log1p(age[request_row]),
        "feed_session_log_mean_gap": np.log1p((time - means[:, 2])[request_row]),
        "feed_session_log_mean_request_size": np.log1p(means[:, 0][request_row]),
        "feed_session_multi_impression_share": means[:, 1][request_row],
    }

    depth = depth[request_row]
    order, start, end, _ = earlier_rows(keys, minute, stride, ["session_id", "item_id"])
    seen = end > start
    first_depth = np.full(len(keys), np.nan)
    repeat_gap = np.full(len(keys), np.nan)
    first_depth[seen] = depth[order[start[seen]]]
    repeat_gap[seen] = depth[seen] - depth[order[end[seen] - 1]]
    stage["feed_item_session_log_first_depth"] = np.log1p(first_depth)
    stage["feed_item_session_log_requests_since"] = np.log1p(repeat_gap)
    return pd.DataFrame(stage, index=keys.index, dtype=np.float32), depth


def placement_counts(keys, minute, stride, fields, depth):
    order, start, end, packed = earlier_rows(keys, minute, stride, fields)
    starts = {"all": start, "6h": np.searchsorted(packed[order], packed - LOOKBACK)}
    values = np.column_stack((depth == 0, depth))
    total = np.vstack((np.zeros((1, values.shape[1]), dtype=np.int64),
                       np.cumsum(values[order], axis=0)))
    return {name: (end - begin, *(total[end] - total[begin]).T) for name, begin in starts.items()}


def feed_features(keys):
    minute = absolute_minute(keys).to_numpy() + LOOKBACK
    stride = int(minute.max()) + 1
    stage, depth = request_features(keys, minute, stride)
    item_stats = placement_counts(keys, minute, stride, ["item_id"], depth)
    market_stats = placement_counts(keys, minute, stride, ["category", "subcategory"], depth)
    user_stats = placement_counts(keys, minute, stride, ["user_id"], depth)
    prominence = {}
    for window, (market_n, market_early, market_depth) in market_stats.items():
        market_rate = np.divide(market_early, market_n, out=np.full(len(keys), np.nan), where=market_n > 0)
        market_mean = np.divide(market_depth, market_n, out=np.full(len(keys), np.nan), where=market_n > 0)
        item_n, item_early, item_depth = item_stats[window]
        user_n, user_early, user_depth = user_stats[window]
        prominence[f"feed_item_first_request_lift_{window}"] = (
            (item_early - item_n * market_rate) / (item_n + SMOOTHING)
        )
        prominence[f"feed_item_mean_depth_lift_{window}"] = (
            np.log1p((item_depth + SMOOTHING * market_mean) / (item_n + SMOOTHING))
            - np.log1p(market_mean)
        )
        prominence[f"feed_item_first_request_share_{window}"] = (
            np.log1p(item_early) - np.log1p(market_early)
        )
        prominence[f"feed_user_first_request_rate_{window}"] = np.divide(
            user_early, user_n, out=np.full(len(keys), np.nan), where=user_n > 0
        )
        prominence[f"feed_user_log_mean_depth_{window}"] = np.log1p(
            np.divide(user_depth, user_n, out=np.full(len(keys), np.nan), where=user_n > 0)
        )
    return stage, pd.DataFrame(prominence, index=keys.index, dtype=np.float32), depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    split = parser.parse_args().split
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    keys, ids = read_stream(data, split)
    stage, prominence, depth = feed_features(keys)
    behavior = pd.read_parquet(ROOT / f"behavior-{split}.parquet")
    windows = pd.read_parquet(ROOT / f"windows-{split}.parquet")
    assert ids.equals(behavior.index) and ids.equals(windows.index)
    prior_requests = np.log1p(pd.Series(depth, index=keys.index).loc[ids].to_numpy())
    np.testing.assert_allclose(prior_requests, behavior["stream_session_log_request_distinct"], atol=1e-6)
    stage, prominence = stage.loc[ids], prominence.loc[ids]
    for name, base, columns in (
        ("feed_stage", behavior, [stage]),
        ("feed_exposure", behavior, [prominence]),
        ("feed", behavior, [stage, prominence]),
        ("feed_windows", windows, [stage, prominence]),
    ):
        pd.concat([base, *columns], axis=1).to_parquet(ROOT / f"{name}-{split}.parquet")
    print(split, len(ids), "earlier requests", int((prior_requests > 0).sum()),
          "stage features", stage.shape[1], "placement features", prominence.shape[1], flush=True)


if __name__ == "__main__":
    main()
