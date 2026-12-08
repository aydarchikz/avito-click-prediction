"""LightGBM с категориями и координатами эмбеддингов объявления."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from experiment import datasets, save_result
from prepare import ROOT


MORE_CATEGORIES = ("clothing_kind", "shoe_kind_women", "shoe_kind_men")
STEPS = (100, 180, 300)


def catalog_fields(split, positions):
    with np.load(ROOT / f"sequences-{split}.npz") as pack:
        item = pack["items"][positions]
    catalog = np.load(ROOT / "catalog.npy")
    width = catalog.shape[1] // 2
    result = {}
    for i, name in enumerate(("text", "image")):
        values = catalog[item, i * width:(i + 1) * width]
        for pc in range(24):
            result[f"content_{name}_{pc}"] = np.where(values[:, -1] > 0, values[:, pc], np.nan)
    return result


def raw_categories(split, ids):
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    values = pd.read_parquet(data / f"{split}.parquet", columns=["row_id", *MORE_CATEGORIES])
    return values.set_index("row_id").loc[ids]


def features(x, context, positions, split, use_keys):
    frame = pd.DataFrame(catalog_fields(split, positions), index=x.index)
    fields = raw_categories(split, x.index)
    if use_keys:
        fields = fields.assign(listing=context.item_id, device=context.user_id)
    return x.join(frame).join(fields)


def align_categories(train, val, fields):
    for name in fields:
        counts = train[name].value_counts()
        minimum = {"listing": 8, "device": 5}.get(name, 12)
        dictionary = counts.index[counts >= minimum]
        train[name] = pd.Categorical(train[name].where(train[name].isin(dictionary)), categories=dictionary)
        val[name] = pd.Categorical(val[name].where(val[name].isin(dictionary)), categories=dictionary)


def input_frames(cut, variant):
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(cut, "cold_market_tree")
    with_keys = variant == "keys"
    train = features(x, fit, train_rows, "train", with_keys)
    val = features(z, ctx, val_rows, "val" if cut == "official" else "train", with_keys)
    fields = [*config["categorical"], *MORE_CATEGORIES]
    if with_keys:
        fields.extend(("listing", "device"))
    align_categories(train, val, fields)
    for frame in (train, val):
        for field in ("seller_is_pro", "delivery_available"):
            frame[field] = frame[field].map({False: 0.0, True: 1.0}).astype(np.float32)
    return train, y, fit, val, labels, ctx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--variant", choices=("content", "keys"), required=True)
    parser.add_argument("--steps", type=int, choices=STEPS, default=STEPS[-1])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    x, y, fit, z, labels, ctx = input_frames(args.cut, args.variant)
    tag = f"native-{args.variant}-{args.cut}"
    if args.verify:
        model = joblib.load(ROOT / f"{tag}.joblib")
        observed = model.booster_.predict(z, num_iteration=args.steps, num_threads=4)
        expected = pd.read_parquet(ROOT / f"{tag}-{args.steps}.parquet").loc[labels.index, "click_probability"]
        np.testing.assert_array_equal(observed, expected)
        print(tag, "max delta 0.0")
        return
    print(tag, x.shape, z.shape, flush=True)
    time = perf_counter()
    model = LGBMClassifier(
        n_estimators=args.steps, learning_rate=.055, num_leaves=45 if args.variant == "content" else 60,
        min_child_samples=160, min_data_per_group=40, cat_smooth=25, cat_l2=20,
        max_cat_threshold=24, reg_lambda=6, colsample_bytree=.85, subsample=.9, subsample_freq=1,
        n_jobs=4, random_state=42, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    model.fit(x, y)
    for step in (value for value in STEPS if value <= args.steps):
        prediction = model.booster_.predict(z, num_iteration=step, num_threads=4)
        save_result(f"{tag}-{step}", labels, prediction, ctx, fit, {"seconds": perf_counter() - time, "trees": step})
    if args.cut == "official":
        joblib.dump(model, ROOT / f"{tag}.joblib")


if __name__ == "__main__":
    main()
