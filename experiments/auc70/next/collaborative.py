"""Латентные признаки по совместным просмотрам и показам в прошлых блоках."""

import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from cold.history_profile import maximum, mean
from prepare import ROOT
from src.history_features import BATCH_SIZE
from src.past import absolute_minute


BLOCK = 360
FACTORS = 24
FIELDS = ("items", "visits", "visit_age", "recent", "recent_age")


def load(split):
    keys = pd.read_parquet(ROOT / f"context-{split}.parquet",
                           columns=["user_id", "session_id", "day_index", "hour", "minute"])
    with np.load(ROOT / f"sequences-{split}.npz") as pack:
        return keys, {name: pack[name] for name in FIELDS}


def project(row, item, shape):
    valid = item > 0
    matrix = csr_matrix((np.ones(int(valid.sum()), np.float32), (row[valid], item[valid])), shape=shape)
    if not matrix.nnz:
        return np.zeros((shape[1], FACTORS), np.float32)
    n = np.bincount(matrix.indices, minlength=shape[1])
    columns = np.flatnonzero(n >= 5)
    result = np.zeros((shape[1], FACTORS), np.float32)
    if len(columns) < 2:
        return result
    matrix.data[:] = 1 / np.log2(2 + n[matrix.indices])
    model = TruncatedSVD(n_components=min(FACTORS, len(columns)), n_iter=3, random_state=42)
    model.fit(matrix[:, columns])
    vectors = model.components_.T * np.sqrt(model.singular_values_)
    norms = np.linalg.norm(vectors, axis=1)
    np.divide(vectors, np.maximum(norms[:, None], 1e-8), out=vectors)
    result[columns, :vectors.shape[1]] = vectors
    return result


def snapshot(keys, arrays, before, width):
    minute = absolute_minute(keys).to_numpy()
    prefix = np.flatnonzero(minute < before)
    ordered = prefix[np.argsort(minute[prefix], kind="stable")]
    first = ordered[~keys.user_id.iloc[ordered].duplicated().to_numpy()]
    history = arrays["visits"][first]
    row, slot = np.nonzero(history)
    views = project(row, history[row, slot], (len(first), width))
    sessions, names = pd.factorize(keys.session_id.iloc[prefix])
    shows = project(sessions, arrays["items"][prefix], (len(names), width))
    return views, shows


def affinity(candidates, previous, ages, vectors):
    n = len(candidates)
    available = np.any(vectors != 0, axis=1)
    result = {field: np.full(n, np.nan, np.float32) for field in ("max", "mean", "weighted")}
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        item = candidates[start:end]
        history = previous[start:end]
        row, slot = np.nonzero(available[item, None] & available[history] & (item[:, None] != history))
        value = np.einsum("ij,ij->i", vectors[item[row]], vectors[history[row, slot]])
        size = end - start
        weight = np.exp(-ages[start:end][row, slot] / 1.5)
        result["max"][start:end] = maximum(row, value, size)
        result["mean"][start:end] = mean(row, value, size)
        result["weighted"][start:end] = mean(row, value, size, weight)
    return result


def features(keys, arrays, target, target_arrays, width):
    minute = absolute_minute(target).to_numpy()
    block = minute // BLOCK * BLOCK
    parts = []
    train_end = int(absolute_minute(keys).max()) + 1
    last_boundary = None
    for begin in np.unique(block):
        positions = np.flatnonzero(block == begin)
        candidates = target_arrays["items"][positions]
        boundary = min(begin, train_end)
        if boundary != last_boundary:
            views, shows = snapshot(keys, arrays, boundary, width)
            last_boundary = boundary
        fields = {}
        for name, vec, stream, clock in (
            ("views", views, "visits", "visit_age"),
            ("shows_views", shows, "visits", "visit_age"),
            ("shows_recent", shows, "recent", "recent_age"),
        ):
            stats = affinity(candidates, target_arrays[stream][positions], target_arrays[clock][positions], vec)
            fields.update({f"collaborative_{name}_{stat}": value for stat, value in stats.items()})
        parts.append(pd.DataFrame(fields, index=target.index[positions]))
        print(int(begin), len(positions), int(np.any(views, axis=1).sum()), int(np.any(shows, axis=1).sum()), flush=True)
    return pd.concat(parts).loc[target.index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--check-prefix", action="store_true")
    args = parser.parse_args()
    split = args.split
    keys, arrays = load("train")
    width = np.load(ROOT / "catalog.npy", mmap_mode="r").shape[0]
    if args.check_prefix:
        boundary = 1080 if split == "train" else 2880
        prefix = absolute_minute(keys).lt(boundary).to_numpy()
        full = snapshot(keys, arrays, boundary, width)
        past = snapshot(keys.loc[prefix], {name: data[prefix] for name, data in arrays.items()}, boundary, width)
        for expected, actual in zip(full, past):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
        print(split, "граф совпал после удаления текущей минуты и будущего")
        return
    target, target_arrays = (keys, arrays) if split == "train" else load("val")
    stats = features(keys, arrays, target, target_arrays, width)
    for base, output in (("cold_market_tree", "collaborative_tree"), ("cold_market", "collaborative")):
        data = pd.read_parquet(ROOT / f"{base}-{split}.parquet")
        assert data.index.equals(stats.index)
        data.join(stats).to_parquet(ROOT / f"{output}-{split}.parquet")


if __name__ == "__main__":
    main()
