"""Признаки интереса по истории из текущей строки."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from prepare import ROOT
from src.history_features import BATCH_SIZE, history_indices, load_embeddings


ATTRIBUTES = ("brand", "color", "size", "shoe_size", "material", "product_kind",
              "condition", "product_type", "delivery_available", "seller_is_pro")
HISTORY = ("item_id", "category", "subcategory", "price", *ATTRIBUTES, "hours_before_training")
COLUMNS = ("row_id", "day_index", "hour", "minute", *HISTORY[:-1])


def mean(rows, values, n, weights=None):
    weight = np.ones(len(rows)) if weights is None else weights
    counts = np.bincount(rows, weights=weight, minlength=n)
    sums = np.bincount(rows, weights=weight * values, minlength=n)
    return np.divide(sums, counts, out=np.full(n, np.nan), where=counts > 0)


def maximum(rows, values, n):
    result = np.full(n, -np.inf)
    np.maximum.at(result, rows, values)
    result[result == -np.inf] = np.nan
    return result


def values(column):
    return column.to_numpy(zero_copy_only=False)


def equal(left, right):
    return values(pc.fill_null(pc.equal(left, right), False))


def attribute_features(batch, rows, history, weights, category):
    n = len(batch)
    output = {}
    for field in ATTRIBUTES:
        candidate = pc.take(batch[field], rows)
        seen = history.field(field)
        comparable = values(candidate.is_valid()) & values(seen.is_valid()) & category
        matching = equal(candidate, seen)
        output[f"interest_{field}_share"] = mean(rows[comparable], matching[comparable], n, weights[comparable])
    return output


def profile_features(batch, index, modalities, catalog):
    n = len(batch)
    history = batch["history"].flatten()
    rows, item, viewed = history_indices(batch, index)
    shown = item[rows]
    age = values(history.field("hours_before_training")).astype(np.float64)
    clock = values(batch["day_index"]).astype(np.float64) * 24 + values(batch["hour"]) + values(batch["minute"]) / 60
    if (age[np.isfinite(age)] < 0).any():
        raise ValueError("История должна заканчиваться до начала train.")
    hours = age + clock[rows]
    weights = np.exp2(-np.nan_to_num(hours, nan=np.inf) / 72.)
    category = equal(pc.take(batch["category"], rows), history.field("category"))
    subcategory = category & equal(pc.take(batch["subcategory"], rows), history.field("subcategory"))
    distinct = np.unique(rows[viewed >= 0] * len(index) + viewed[viewed >= 0]) // len(index)
    output = {
        "interest_weighted_activity": np.log1p(np.bincount(rows, weights, minlength=n)),
        "interest_distinct_items": np.log1p(np.bincount(distinct, minlength=n)),
        "interest_category_share": mean(rows, category, n, weights),
        "interest_subcategory_share": mean(rows, subcategory, n, weights),
        "interest_latest_log_age": np.log1p(-maximum(rows, -np.nan_to_num(hours, nan=np.inf), n)),
    }
    for name, mask in (("category", category), ("subcategory", subcategory)):
        delta = np.log1p(values(batch["price"])[rows]) - np.log1p(values(history.field("price")))
        matched = mask & np.isfinite(delta)
        output[f"interest_{name}_price_delta"] = mean(rows[matched], delta[matched], n, weights[matched])
        output[f"interest_{name}_price_abs"] = mean(rows[matched], np.abs(delta[matched]), n, weights[matched])
        output[f"interest_{name}_log_age"] = np.log1p(-maximum(rows[mask], -np.nan_to_num(hours[mask], nan=np.inf), n))
    output.update(attribute_features(batch, rows, history, weights, category))

    dense = {}
    similarity = {}
    width = catalog.shape[1] // 2
    for i, (name, (vectors, available)) in enumerate(modalities.items()):
        valid = (shown >= 0) & (viewed >= 0) & available[shown] & available[viewed]
        comparable = valid & (shown != viewed)
        dot = np.full(len(rows), np.nan)
        dot[comparable] = np.einsum("ij,ij->i", vectors[shown[comparable]], vectors[viewed[comparable]]).clip(-1, 1)
        similarity[name] = dot
        output[f"interest_{name}_recent_cos"] = mean(rows[comparable], dot[comparable], n, weights[comparable])
        for scope, mask in (("category", comparable & category), ("subcategory", comparable & subcategory)):
            output[f"interest_{name}_{scope}_max"] = maximum(rows[mask], dot[mask], n)
            output[f"interest_{name}_{scope}_mean"] = mean(rows[mask], dot[mask], n, weights[mask])

        have = (viewed >= 0) & available[viewed]
        seen_rows = rows[have]
        pooled_weights = weights[have] * (1 + 3 * category[have])
        columns = slice(i * width, i * width + 16)
        previous = catalog[viewed[have] + 1, columns]
        total = np.zeros((n, previous.shape[1]), dtype=np.float32)
        np.add.at(total, seen_rows, previous * pooled_weights[:, None])
        mass = np.bincount(seen_rows, pooled_weights, minlength=n)
        np.divide(total, mass[:, None], out=total, where=mass[:, None] > 0)
        products = catalog[item + 1, columns] * total
        for j in range(total.shape[1]):
            dense[f"interest_{name}_profile_{j}"] = total[:, j]
            dense[f"interest_{name}_product_{j}"] = products[:, j]
    valid = np.isfinite(similarity["text"]) & np.isfinite(similarity["image"])
    agreement = (similarity["text"][valid] + similarity["image"][valid]) / 2
    output["interest_joint_max"] = maximum(rows[valid], agreement, n)
    ids = pd.Index(values(batch["row_id"]), name="row_id")
    return pd.DataFrame(output, index=ids, dtype=np.float32), pd.DataFrame(dense, index=ids, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    args = parser.parse_args()
    split = args.split
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    index, mods = load_embeddings(data)
    catalog = np.load(ROOT / "catalog.npy")
    assert len(catalog) == len(index) + 1
    columns = [*COLUMNS, *(f"history.list.element.{field}" for field in HISTORY)]
    source = pq.ParquetFile(data / f"{split}.parquet")
    scalar, vector = zip(*(profile_features(batch, index, mods, catalog)
                           for batch in source.iter_batches(batch_size=BATCH_SIZE, columns=columns)))
    scalar, vector = pd.concat(scalar), pd.concat(vector)
    tree = pd.read_parquet(ROOT / f"feed_stage-{split}.parquet")
    network = pd.read_parquet(ROOT / f"feed_windows-{split}.parquet")
    assert scalar.index.equals(tree.index) and scalar.index.equals(network.index)
    tree.join(scalar).to_parquet(ROOT / f"cold_history_tree-{split}.parquet")
    network.join(scalar).to_parquet(ROOT / f"cold_history-{split}.parquet")
    network.join(scalar).join(vector).to_parquet(ROOT / f"cold_profile-{split}.parquet")
    print(split, len(scalar), scalar.shape[1], vector.shape[1], flush=True)


if __name__ == "__main__":
    main()
