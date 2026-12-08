"""Статистики показов до минуты текущего запроса."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.past import absolute_minute


SPLITS = ("train", "val", "test")
COLUMNS = ["row_id", "day_index", "hour", "minute", "item_id", "user_id", "session_id",
           "request_id", "category", "subcategory", "price"]
GROUPS = (
    ("item", ["item_id"], (15, 60, 360)),
    ("user", ["user_id"], (30, 360)),
    ("user_item", ["user_id", "item_id"], (30, 360)),
    ("user_subcategory", ["user_id", "subcategory"], ()),
    ("user_category", ["user_id", "category"], ()),
    ("session", ["session_id"], ()),
    ("session_item", ["session_id", "item_id"], ()),
    ("session_category", ["session_id", "category"], ()),
    ("subcategory", ["subcategory"], (60, 360)),
)
DISTINCT = {
    "item": ("session_id",),
    "user": ("request_id",),
    "session": ("request_id",),
}
EXTENDED_DISTINCT = {
    "user": ("item_id", "category"),
    "user_category": ("item_id",),
    "session": ("item_id",),
    "user_item": ("session_id",),
}


def stream_features(keys, extended=False):
    if not keys.index.is_unique or keys.index.hasnans:
        raise ValueError("У каждого показа нужен уникальный row_id.")
    if keys.empty:
        raise ValueError("Для расчета статистик нужны показы.")
    minute = absolute_minute(keys).to_numpy()
    order = np.argsort(minute, kind="stable")
    rows = keys.iloc[order]
    time = minute[order] - minute.min()
    max_window = max(window for _, _, windows in GROUPS for window in windows)
    stride = int(time.max()) + max_window + 1
    time = time + max_window
    result = {}
    log_price = np.log1p(rows["price"].to_numpy(dtype=np.float64))
    groups = GROUPS
    prices = ("user_category", "session_category", "subcategory")
    if extended:
        groups += (("session_subcategory", ["session_id", "subcategory"], ()),)
        prices += ("user_subcategory", "session_subcategory")

    for name, columns, windows in groups:
        group = rows.groupby(columns, sort=False, dropna=False, observed=True).ngroup().to_numpy()
        # Запас перед первой минутой группы нужен для поиска левой границы окна.
        packed = group * stride + time
        events, position, counts = np.unique(packed, return_inverse=True, return_counts=True)
        starts = np.searchsorted(events, (events // stride) * stride)
        previous = np.cumsum(counts) - counts
        totals = previous - previous[starts]
        gaps = np.diff(events, prepend=events[0]).astype(np.float64)
        gaps[totals == 0] = np.nan
        result[f"stream_{name}_log_shows"] = np.log1p(totals[position]).astype(np.float32)
        result[f"stream_{name}_log_minutes_since"] = np.log1p(gaps[position]).astype(np.float32)
        for window in windows:
            left = np.searchsorted(events, events - window)
            result[f"stream_{name}_log_shows_{window}m"] = np.log1p(
                previous[position] - previous[left[position]]
            ).astype(np.float32)
        if name == "item":
            age = (events - events[starts]).astype(np.float64)
            age[totals == 0] = np.nan
            result["stream_item_log_age"] = np.log1p(age[position]).astype(np.float32)
        distinct = DISTINCT.get(name, ())
        if extended:
            distinct += EXTENDED_DISTINCT.get(name, ())
        for field in distinct:
            first = ~rows.duplicated(columns + [field]).to_numpy()
            new = np.bincount(position, weights=first, minlength=len(events))
            before = np.cumsum(new) - new
            result[f"stream_{name}_log_{field.removesuffix('_id')}_distinct"] = np.log1p(
                before[position] - before[starts[position]]
            ).astype(np.float32)
        if name in prices:
            sums = np.bincount(position, weights=log_price, minlength=len(events))
            cumulative = pd.Series(sums).groupby(events // stride, sort=False).cumsum().to_numpy()
            before = np.roll(cumulative, 1)
            mean = np.divide(before, totals, where=totals > 0,
                             out=np.full(len(events), np.nan))
            result[f"stream_{name}_price_delta"] = (log_price - mean[position]).astype(np.float32)

    return pd.DataFrame(result, index=rows.index).reindex(keys.index)


def read_stream(data_dir, split):
    target = SPLITS.index(split)
    frames = [pd.read_parquet(Path(data_dir) / f"{name}.parquet", columns=COLUMNS)
              .set_index("row_id") for name in SPLITS[:target + 1]]
    return pd.concat(frames), frames[-1].index


def load_stream_features(data_dir, split):
    keys, seen = read_stream(data_dir, split)
    return stream_features(keys).loc[seen]
