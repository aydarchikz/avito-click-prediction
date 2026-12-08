"""Отдельный LightGBM для каждой товарной категории."""

import argparse
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from experiment import datasets, save_result
from prepare import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    x, y, fit, _, z, labels, ctx, _, config = datasets(args.cut, "collaborative_tree")
    cats = config["categorical"]
    numeric = [col for col in x if col not in cats]
    tag = f"specialists-{args.cut}"
    path = ROOT / f"{tag}.joblib"
    models = joblib.load(path) if args.verify else {}
    p = np.full(len(z), np.nan)
    start = perf_counter()
    for name in ctx.category.unique():
        target = ctx.category.eq(name)
        if not args.verify:
            selected = fit.category.eq(name)
            pre = ColumnTransformer([
                ("cats", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
                ("numeric", "passthrough", numeric),
            ], sparse_threshold=1)
            train = pre.fit_transform(x.loc[selected])
            model = LGBMClassifier(
                n_estimators=125, num_leaves=40, learning_rate=.055, min_child_samples=100,
                reg_lambda=6, colsample_bytree=.85, subsample=.9, subsample_freq=1,
                deterministic=True, force_col_wise=True, n_jobs=4, random_state=42, verbosity=-1,
            )
            model.fit(train, y.loc[selected])
            models[name] = (pre, model)
        pre, model = models[name]
        p[target] = model.booster_.predict(pre.transform(z.loc[target]), num_threads=4)
        print(tag, str(name), int(target.sum()), flush=True)
    assert np.isfinite(p).all()
    if args.verify:
        expected = pd.read_parquet(ROOT / f"{tag}.parquet")["click_probability"].loc[labels.index]
        np.testing.assert_array_equal(p, expected)
        print(tag, "max delta 0.0")
    else:
        save_result(tag, labels, p, ctx, fit, {"seconds": perf_counter()-start})
        if args.cut == "official":
            joblib.dump(models, path)


if __name__ == "__main__":
    main()
