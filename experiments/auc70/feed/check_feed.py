"""Проверка прокси по истории, доступной до показа."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feed_order import feed_order
from feed_position import feed_features
from src.past import absolute_minute
from src.stream_features import read_stream


def snapshot(keys):
    stage, exposure, depth = feed_features(keys)
    return pd.concat([stage.assign(depth=depth), exposure, feed_order(keys)], axis=1)


def check_prefix(keys, ids, expected):
    minute = absolute_minute(keys)
    for row_id in ids:
        prefix = keys.loc[minute.lt(minute[row_id]) | keys.index.isin([row_id])]
        actual = snapshot(prefix.sample(frac=1, random_state=42)).loc[row_id]
        pd.testing.assert_series_equal(expected.loc[row_id], actual)


def check_example():
    keys = pd.DataFrame(
        [
            (100, "s1", "r0", "a"),
            (100, "s1", "r0", "b"),
            (100, "s1", "r1", "a"),
            (101, "s1", "r2", "a"),
            (101, "s1", "r3", "c"),
            (108, "s1", "r4", "a"),
            (460, "s2", "r5", "a"),
            (461, "s3", "r6", "a"),
        ],
        columns=["time", "session_id", "request_id", "item_id"],
    ).assign(day_index=0, user_id="u", category="cat", subcategory="sub")
    keys["hour"], keys["minute"] = keys.time // 60, keys.time % 60
    expected = snapshot(keys)
    np.testing.assert_array_equal(expected.depth, [0, 0, 0, 2, 2, 4, 0, 0])
    np.testing.assert_allclose(
        expected.loc[5, ["feed_session_log_age", "feed_session_log_mean_gap",
                         "feed_session_log_mean_request_size", "feed_item_session_log_requests_since"]],
        [np.log1p(8), np.log1p(7.5), np.log1p(1.25), np.log1p(2)],
    )
    np.testing.assert_allclose(expected.at[5, "feed_item_first_request_lift_all"], (2 - 3 * 3 / 5) / 23)
    np.testing.assert_allclose(expected.at[5, "feed_order_earlier_rate_all"], 11 / 21)
    np.testing.assert_allclose(expected.at[3, "feed_order_log_pairs_all"], 0)
    np.testing.assert_allclose(expected.at[6, "feed_user_first_request_rate_6h"], 3 / 6)
    np.testing.assert_allclose(expected.at[7, "feed_user_first_request_rate_6h"], 1 / 4)
    check_prefix(keys, keys.index, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    args = parser.parse_args()
    check_example()
    keys, ids = read_stream(Path(os.environ.get("AVITO_DATA_DIR", "data")), args.split)
    expected = snapshot(keys)
    target = keys.loc[ids]
    minute = absolute_minute(target)
    multi = target["request_id"].duplicated(keep=False)
    repeat = expected.loc[ids, "feed_item_session_log_first_depth"].notna()
    probes = [minute.idxmin(), minute.idxmax(), target.loc[multi & repeat].sample(random_state=42).index[0]]
    for row_id in probes:
        check_prefix(keys, [row_id], expected)
    print(args.split, "8 примеров и", len(probes), "реальных показа совпали с расчетом только по прошлому.")


if __name__ == "__main__":
    main()
