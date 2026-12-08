"""Сходство и повторы среди доступных просмотров и показов."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import ROOT
from src.history_features import BATCH_SIZE, load_embeddings


def summarize(ids, history, age, same_session, vectors, available, threshold):
    n = len(ids)
    results = {field: np.full(n, np.nan, np.float32) for field in
               ("mean", "max", "weighted", "first", "matches", "match_age", "session_max")}
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        seen = history[start:end]
        rows, slot = np.nonzero(seen)
        left = ids[start:end][rows] - 1
        right = seen[rows, slot] - 1
        good = (left >= 0) & available[left] & available[right] & (left != right)
        rows, slot, left, right = rows[good], slot[good], left[good], right[good]
        size = end - start
        cosine = np.einsum("ij,ij->i", vectors[left], vectors[right]).clip(-1, 1)
        weights = np.exp(-age[start:end][rows, slot] / 1.5)
        counts = np.bincount(rows, minlength=size)
        sums = np.bincount(rows, cosine, minlength=size)
        weighted = np.bincount(rows, weights * cosine, minlength=size)
        weighted_count = np.bincount(rows, weights, minlength=size)
        results["mean"][start:end] = np.divide(sums, counts, out=np.full(size, np.nan), where=counts>0)
        results["weighted"][start:end] = np.divide(weighted, weighted_count, out=np.full(size, np.nan), where=weighted_count>0)
        maximum = np.full(size, -np.inf)
        np.maximum.at(maximum, rows, cosine)
        results["max"][start:end] = np.where(np.isfinite(maximum), maximum, np.nan)
        scoped = same_session[start:end][rows, slot].astype(bool)
        maximum.fill(-np.inf)
        np.maximum.at(maximum, rows[scoped], cosine[scoped])
        results["session_max"][start:end] = np.where(np.isfinite(maximum), maximum, np.nan)
        # np.nonzero обходит слоты от ближайшего события к дальнему.
        _, first = np.unique(rows, return_index=True)
        results["first"][start + rows[first]] = cosine[first]
        match = cosine > threshold
        results["matches"][start:end] = np.log1p(np.bincount(rows[match], minlength=size))
        match_age = np.full(size, np.inf)
        np.minimum.at(match_age, rows[match], age[start:end][rows[match],slot[match]])
        results["match_age"][start:end] = np.where(np.isfinite(match_age), match_age, np.nan)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train","val"), required=True)
    args = parser.parse_args()
    base = pd.read_parquet(ROOT / f"windows-{args.split}.parquet")
    _, mods = load_embeddings(Path(os.environ.get("AVITO_DATA_DIR", "data")))
    columns = {}
    with np.load(ROOT / f"sequences-{args.split}.npz") as f:
        item = f["items"]
        assert len(base) == len(item)
        recent = f["recent"], f["recent_age"], f["in_session"]
        visits = f["visits"], f["visit_age"], np.zeros_like(f["visits"], dtype=np.uint8)
        for name, context in (("visits", visits), ("impressions", recent)):
            for mod, threshold in (("text",.92), ("image",.85)):
                values, valid = mods[mod]
                for field, column in summarize(item, *context, values, valid, threshold).items():
                    if field != "session_max" or name == "impressions":
                        columns[f"{name}_{mod}_{field}"] = column
    result = base.join(pd.DataFrame(columns,index=base.index))
    result.to_parquet(ROOT / f"semantic-{args.split}.parquet")
    print(args.split, result.shape, flush=True)


if __name__ == "__main__":
    main()
