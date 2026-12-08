"""Цена объявления относительно близких по эмбеддингу товаров из прошлых показов."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from prepare import ROOT
from src.past import absolute_minute
from src.stream_features import read_stream


def price_stats(group, time, price, known, first, reference, stride):
    packed = group * stride + time
    order = first[np.argsort(packed[first], kind="stable")]
    ordered = packed[order]
    start = np.searchsorted(ordered, group * stride)
    end = np.searchsorted(ordered, packed, side="left")
    total = np.r_[0, np.cumsum(price[order])]
    own = known[reference] & (time[reference] < time)
    count = end - start - own
    cost = total[end] - total[start] - own * price[reference]
    assert (count >= 0).all()
    avg = np.divide(cost, count, out=np.full(len(time), np.nan), where=count > 0)
    return count, avg


def prices_relative(keys, item, catalog):
    time = absolute_minute(keys).to_numpy()
    stride = int(time.max()) + 1
    original = keys.price.to_numpy(dtype=np.float64)
    known = np.isfinite(original) & (original >= 0)
    price = np.rint(np.log1p(np.where(known, original, 0)) * 10000).astype(np.int64)
    market = keys.groupby(["category", "subcategory"], sort=False, dropna=False).ngroup().to_numpy()
    order = np.lexsort((price, time, ~known))
    listing, items = pd.factorize(keys.item_id, use_na_sentinel=False)
    packed_items = market.astype(np.int64) * len(items) + listing
    _, first_positions, inverse = np.unique(packed_items[order], return_index=True, return_inverse=True)
    first = order[first_positions]
    reference = np.empty(len(keys), dtype=np.int64)
    reference[order] = first[inverse]
    first = first[known[first]]
    _, prior = price_stats(market, time, price, known, first, reference, stride)
    width = catalog.shape[1] // 2
    delta_price = np.where(known, price - prior, np.nan)
    output = {"market_price_delta_subcategory": delta_price / 10000}
    for i, name in enumerate(("text", "image")):
        content = catalog[item, i * width:(i + 1) * width]
        for offset in (0, 5):
            bits = ((content[:, offset:offset + 5] > 0) * (1 << np.arange(5))).sum(1)
            code = np.where(content[:, -1] > 0, 1 + bits, 0)
            count, avg = price_stats(market * 33 + code, time, price, known, first, reference, stride)
            strength = count / (count + 12)
            delta = np.where(count > 0, strength * (avg - prior), 0)
            output[f"market_{name}_{offset}_price_delta"] = np.where(code > 0, (delta_price - delta) / 10000, np.nan)
            output[f"market_{name}_{offset}_log_count"] = np.log1p(count)
    return pd.DataFrame(output, index=keys.index, dtype=np.float32)


def inputs(split):
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    keys, ids = read_stream(data, split)
    item_ids = pd.Index(pq.read_table(data / "item_embeddings.parquet", columns=["item_id"])["item_id"].to_numpy())
    return keys, ids, item_ids.get_indexer(keys.item_id) + 1, np.load(ROOT / "catalog.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    split = parser.parse_args().split
    keys, ids, item, catalog = inputs(split)
    features = prices_relative(keys, item, catalog).loc[ids]
    for base, output in (("cold_graph_tree", "cold_market_tree"), ("cold_graph", "cold_market")):
        frame = pd.read_parquet(ROOT / f"{base}-{split}.parquet")
        assert ids.equals(frame.index)
        frame.join(features).to_parquet(ROOT / f"{output}-{split}.parquet")
    print(split, len(features), features.shape[1], flush=True)


if __name__ == "__main__":
    main()
