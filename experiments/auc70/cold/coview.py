"""Совместные просмотры из историй, известных до текущей минуты."""

import argparse

import numpy as np
import pandas as pd

from history_profile import maximum, mean
from prepare import ROOT
from src.history_features import BATCH_SIZE
from src.past import absolute_minute


def before(events, key, time, stride):
    start = key * stride
    return np.searchsorted(events, start + time, side="left") - np.searchsorted(events, start)


def view_events(histories, minute, width, stride):
    ordered = np.sort(histories, axis=1)
    active = (ordered > 0) & (ordered != np.column_stack((np.zeros(len(ordered), dtype=ordered.dtype), ordered[:, :-1])))
    row, slot = np.nonzero(active)
    items = np.sort(ordered[row, slot].astype(np.int64) * stride + minute[row])
    left, right = np.triu_indices(histories.shape[1], k=1)
    parts = []
    for start in range(0, len(ordered), BATCH_SIZE):
        end = start + BATCH_SIZE
        valid = active[start:end, left] & active[start:end, right]
        row, position = np.nonzero(valid)
        i = ordered[start + row, left[position]].astype(np.int64)
        j = ordered[start + row, right[position]].astype(np.int64)
        parts.append((i * width + j) * stride + minute[start + row])
    pairs = np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    return items, pairs


def coview_features(keys, item, histories, width):
    time = absolute_minute(keys).to_numpy()
    stride = int(time.max()) + 1
    users, _ = pd.factorize(keys.user_id, use_na_sentinel=False)
    order = np.argsort(time, kind="stable")
    first = order[np.unique(users[order], return_index=True)[1]]
    reference = first[users]
    np.testing.assert_array_equal(histories, histories[reference])
    earlier = time[reference] < time
    items, pairs = view_events(histories[first], time[first], width, stride)
    have_history = np.sort(time[first[np.any(histories[first] > 0, axis=1)]])
    n = len(keys)
    own_item = earlier & (item > 0) & (histories == item[:, None]).any(axis=1)
    popularity = before(items, item, time, stride) - own_item
    historical_devices = np.searchsorted(have_history, time, side="left")
    output = {"coview_item_log_popularity": np.log1p(popularity).astype(np.float32),
              "coview_item_log_share": (np.log1p(popularity) - np.log1p(historical_devices)).astype(np.float32)}
    for field in ("log_pairs", "cosine_max", "cosine_mean", "conditional_max", "match_share"):
        output[f"coview_{field}"] = np.full(n, np.nan, np.float32)
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch = histories[start:end]
        candidate = item[start:end]
        row, slot = np.nonzero((batch > 0) & (candidate[:, None] > 0) & (batch != candidate[:, None]))
        a = candidate[row]
        b = batch[row, slot]
        t = time[start + row]
        group = np.minimum(a, b).astype(np.int64) * width + np.maximum(a, b)
        shared = before(pairs, group, t, stride) - own_item[start + row]
        past_views = before(items, b, t, stride) - earlier[start + row]
        present = popularity[start + row]
        assert (shared >= 0).all() and (shared <= np.minimum(past_views, present)).all()
        cosine = shared / np.sqrt((present + 5.) * (past_views + 5.))
        size = end - start
        output["coview_log_pairs"][start:end] = np.log1p(maximum(row, shared, size))
        output["coview_cosine_max"][start:end] = maximum(row, cosine, size)
        output["coview_cosine_mean"][start:end] = mean(row, cosine, size)
        output["coview_conditional_max"][start:end] = maximum(row, shared / (past_views + 5.), size)
        output["coview_match_share"][start:end] = mean(row, shared > 0, size)
    return pd.DataFrame(output, index=keys.index)


def load(split):
    keys = pd.read_parquet(ROOT / f"context-{split}.parquet",
                           columns=["user_id", "day_index", "hour", "minute"])
    with np.load(ROOT / f"sequences-{split}.npz") as arrays:
        return keys, arrays["items"], arrays["visits"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    split = parser.parse_args().split
    keys, item, history = load("train")
    ids = keys.index
    if split == "val":
        more_keys, more_item, more_history = load("val")
        keys = pd.concat([keys, more_keys])
        item = np.concatenate([item, more_item])
        history = np.concatenate([history, more_history])
        ids = more_keys.index
    width = np.load(ROOT / "catalog.npy", mmap_mode="r").shape[0]
    result = coview_features(keys, item, history, width).loc[ids]
    for base, output in (("cold_history_tree", "cold_graph_tree"), ("cold_profile", "cold_graph")):
        frame = pd.read_parquet(ROOT / f"{base}-{split}.parquet")
        assert ids.equals(frame.index)
        frame.join(result).to_parquet(ROOT / f"{output}-{split}.parquet")
    print(split, len(result), int(result["coview_log_pairs"].gt(0).sum()),
          int(result["coview_item_log_popularity"].gt(0).sum()), flush=True)


if __name__ == "__main__":
    main()
