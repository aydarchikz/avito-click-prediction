"""Признаки объявления и профиля просмотров для расширенной модели."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.decomposition import PCA

from src.history_features import BATCH_SIZE, history_indices, mean_cosine
from src.past import absolute_minute


def fit_projection(modalities, components, seed):
    models = {}
    for name, (vectors, valid) in modalities.items():
        if valid.any():
            width = min(components, int(valid.sum()), vectors.shape[1])
            models[name] = PCA(n_components=width, svd_solver="randomized", random_state=seed)
            models[name].fit(vectors[valid])
    return models


def preferred_items(batch, rows):
    history = batch["history"].flatten()
    count = len(batch)
    same_category = pc.equal(pc.take(batch["category"], rows), history.field("category"))
    same_subcategory = pc.equal(pc.take(batch["subcategory"], rows), history.field("subcategory"))
    current_price = np.log1p(batch["price"].to_numpy().astype(np.float32))
    seen_price = np.log1p(history.field("price").to_numpy(zero_copy_only=False).astype(np.float32))
    ages = history.field("hours_before_training").to_numpy(zero_copy_only=False).astype(np.float32)
    category_mask = pc.fill_null(same_category, False).to_numpy(zero_copy_only=False)
    nearest = np.full(count, np.inf, dtype=np.float32)
    nearby = np.full(count, np.inf, dtype=np.float32)
    have_age = np.isfinite(ages)
    have_price = category_mask & np.isfinite(seen_price)
    np.minimum.at(nearest, rows[have_age], ages[have_age])
    np.minimum.at(nearby, rows[have_price], np.abs(seen_price[have_price] - current_price[rows[have_price]]))
    nearest[np.isinf(nearest)] = np.nan
    nearby[np.isinf(nearby)] = np.nan
    same_item = pc.equal(pc.take(batch["item_id"], rows), history.field("item_id"))
    item_mask = pc.fill_null(same_item, False).to_numpy(zero_copy_only=False)
    subcategory_mask = pc.fill_null(same_subcategory, False).to_numpy(zero_copy_only=False)
    return {
        "history_same_item": np.bincount(rows, item_mask, minlength=count),
        "history_same_category": np.bincount(rows, category_mask, minlength=count),
        "history_same_subcategory": np.bincount(rows, subcategory_mask, minlength=count),
        "history_latest_log_hours": np.log1p(nearest),
        "history_nearest_price": nearby,
    }


def nearest_similarity(rows, candidates, viewed, vectors, available):
    left = candidates[rows]
    found = (left >= 0) & (viewed >= 0)
    rows, left, right = rows[found], left[found], viewed[found]
    valid = available[left] & available[right]
    scores = np.einsum("ij,ij->i", vectors[left[valid]], vectors[right[valid]])
    result = np.full(len(candidates), -np.inf, dtype=np.float32)
    np.maximum.at(result, rows[valid], scores.clip(-1, 1))
    result[np.isinf(result)] = np.nan
    return result


def load_content_features(data_dir, split, embeddings, projection):
    item_index, modalities = embeddings
    sources = pq.ParquetFile(data_dir / f"{split}.parquet")
    coordinates = {}
    for name, model in projection.items():
        vectors, present = modalities[name]
        coords = np.full((len(item_index), model.n_components_), np.nan, dtype=np.float32)
        coords[present] = model.transform(vectors[present])
        coordinates[name] = coords
    parts = []
    history_fields = ("item_id", "category", "subcategory", "hours_before_training", "price")
    columns = ["row_id", "item_id", "price", "category", "subcategory"]
    columns.extend(f"history.list.element.{field}" for field in history_fields)
    for batch in sources.iter_batches(batch_size=BATCH_SIZE, columns=columns):
        rows, candidates, viewed = history_indices(batch, item_index)
        stats = preferred_items(batch, rows)
        for name, (vectors, valid) in modalities.items():
            stats[f"history_{name}_nearest"] = nearest_similarity(rows, candidates, viewed, vectors, valid)
            if name in coordinates:
                coords = coordinates[name][candidates]
                coords[candidates < 0] = np.nan
                stats.update({f"listing_{name}_pc{i + 1}": column for i, column in enumerate(coords.T)})
        ids = pd.Index(batch["row_id"].to_numpy(zero_copy_only=False), name="row_id")
        parts.append(pd.DataFrame(stats, index=ids, dtype=np.float32))
    return pd.concat(parts)


def recent_similarity(keys, target, embeddings, window):
    item_index, modalities = embeddings
    vectors, available = modalities["text"]
    items = item_index.get_indexer(keys["item_id"])
    minute = absolute_minute(keys).to_numpy()
    stride = int(minute.max() - minute.min()) + 1
    minute = minute - minute.min()
    current = keys.index.get_indexer(target)
    if (current < 0).any():
        raise ValueError("Для признаков недавних показов нужны исходные строки по каждому row_id.")
    result = {}

    for field in ("user_id", "session_id"):
        groups, _ = pd.factorize(keys[field], use_na_sentinel=False)
        codes = groups * stride + minute
        order = np.argsort(codes, kind="stable")
        events, sizes = np.unique(codes[order], return_counts=True)
        offsets = np.r_[0, np.cumsum(sizes)]
        previous = np.searchsorted(events, codes[current]) - 1
        previous_code = events[previous]
        usable = (
            (previous >= 0)
            & (previous_code // stride == groups[current])
            & (codes[current] - previous_code <= window)
        )
        matches = np.flatnonzero(usable)
        means = np.full(len(current), np.nan, dtype=np.float32)
        maxima = means.copy()
        for start in range(0, len(matches), BATCH_SIZE):
            batch = matches[start:start + BATCH_SIZE]
            prior = previous[batch]
            size = sizes[prior]
            rows = np.repeat(np.arange(len(batch)), size)
            starts = offsets[prior] - (np.cumsum(size) - size)
            prior_rows = order[np.repeat(starts, size) + np.arange(size.sum())]
            candidates = items[current[batch]]
            viewed = items[prior_rows]
            different = viewed != candidates[rows]
            pairs = rows[different], candidates, viewed[different], vectors, available
            means[batch] = mean_cosine(*pairs)
            maxima[batch] = nearest_similarity(*pairs)
        name = field.removesuffix("_id")
        result[f"recent_{name}_text_mean"] = means
        result[f"recent_{name}_text_max"] = maxima
    return pd.DataFrame(result, index=target)
