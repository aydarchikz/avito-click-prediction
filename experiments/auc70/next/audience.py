"""Частота показа объявления у похожих устройств и запросов."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feed.feed_position import earlier_rows
from prepare import ROOT
from src.past import absolute_minute
from src.stream_features import read_stream


WINDOWS = (30, 180, 360)
CONTEXT = ["history_count", "stream_session_log_request_distinct", "stream_user_log_shows"]
WHERE = ["category", "subcategory"]


def counts(keys, time, stride, fields):
    order, _, end, current = earlier_rows(keys, time, stride, fields)
    observed = current[order]
    return {window: end - np.searchsorted(observed, current - window) for window in WINDOWS}


def audience_features(keys, activity):
    assert keys.index.equals(activity.index)
    frame = keys.assign(
        has_history=activity.history_count.gt(0),
        first_request=activity.stream_session_log_request_distinct.eq(0),
        returning=activity.stream_user_log_shows.gt(0),
    )
    time = absolute_minute(frame).to_numpy() + max(WINDOWS)
    stride = int(time.max()) + 1
    item = WHERE + ["item_id"]
    market = counts(frame, time, stride, WHERE)
    general = counts(frame, time, stride, item)
    out = {}
    for name, cohort in (
        ("history", ["has_history"]),
        ("request", ["has_history", "first_request", "returning"]),
    ):
        shown = counts(frame, time, stride, item + cohort)
        total = counts(frame, time, stride, WHERE + cohort)
        for w in WINDOWS:
            baseline = (general[w] + 1.) / (market[w] + 20.)
            estimate = (shown[w] + 20. * baseline) / (total[w] + 20.)
            out[f"audience_{name}_lift_{w}"] = np.log(estimate) - np.log(baseline)
            out[f"audience_{name}_log_item_{w}"] = np.log1p(shown[w])
    return pd.DataFrame(out, index=keys.index, dtype=np.float32)


def inputs(split):
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    keys, ids = read_stream(data, split)
    names = ("train", "val") if split == "val" else ("train",)
    activity = pd.concat([pd.read_parquet(ROOT / f"base-{name}.parquet", columns=CONTEXT) for name in names])
    return keys, ids, activity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--check-prefix", action="store_true")
    args = parser.parse_args()
    keys, ids, activity = inputs(args.split)
    values = audience_features(keys, activity)
    if args.check_prefix:
        minute = absolute_minute(keys)
        for row_id in (minute.loc[ids].idxmin(), minute.loc[ids].idxmax()):
            prefix = keys.index[minute.lt(minute[row_id]) | keys.index.isin([row_id])][::-1]
            expected = audience_features(keys.loc[prefix], activity.loc[prefix])
            pd.testing.assert_series_equal(expected.loc[row_id], values.loc[row_id])
        print(args.split, "счетчики совпали после удаления текущей минуты и будущего")
        return
    for base, output in (("cold_market_tree", "audience_tree"), ("cold_market", "audience")):
        original = pd.read_parquet(ROOT / f"{base}-{args.split}.parquet")
        assert ids.equals(original.index)
        original.join(values.loc[ids]).to_parquet(ROOT / f"{output}-{args.split}.parquet")


if __name__ == "__main__":
    main()
