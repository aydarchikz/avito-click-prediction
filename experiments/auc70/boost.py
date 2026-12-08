"""Контроль и проверка коротких окон по истории показов."""

import argparse
from time import perf_counter

import joblib
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from experiment import datasets, save_result
from prepare import ROOT
from src.tabular import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("12", "24", "36", "official"), required=True)
    parser.add_argument("--features", choices=("base", "windows", "semantic", "behavior",
                                               "feed_stage", "feed_exposure", "feed", "feed_order",
                                               "cold_history_tree", "cold_graph_tree", "cold_market_tree",
                                               "collaborative_tree", "audience_tree"), required=True)
    parser.add_argument("--model", choices=("lightgbm", "catboost"), required=True)
    parser.add_argument("--iterations", type=int, default=375)
    args = parser.parse_args()
    x, y, fit, _, z, labels, ctx, _, config = datasets(args.cut, args.features)
    print(args.model, args.features, args.cut, x.shape, z.shape, flush=True)
    timer = perf_counter()
    if args.model == "catboost":
        config["catboost"]["iterations"] = args.iterations
        model = build_model(args.model, config, x.columns)
        model.fit(x, y)
        predictions = [(args.iterations, model.predict_proba(z)[:, 1])]
        bundle = model
    else:
        cats = config["categorical"]
        pre = ColumnTransformer([
            ("cats", OneHotEncoder(handle_unknown="ignore", min_frequency=30), cats),
            ("numeric", "passthrough", [col for col in x if col not in cats]),
        ], sparse_threshold=1)
        model = LGBMClassifier(n_estimators=args.iterations, learning_rate=.055, num_leaves=45,
                               min_child_samples=140, reg_lambda=5, colsample_bytree=.85,
                               subsample=.9, subsample_freq=1, n_jobs=4, random_state=42,
                               deterministic=True, force_col_wise=True, verbosity=-1)
        a, b = pre.fit_transform(x), pre.transform(z)
        model.fit(a, y)
        steps = sorted({min(args.iterations, step) for step in (125, 250, args.iterations)})
        predictions = [(step, model.booster_.predict(b, num_iteration=step)) for step in steps]
        bundle = (model, pre)
    base = f"{args.model}-{args.features}-{args.cut}"
    for i, pred in predictions:
        save_result(f"{base}-{i}", labels, pred, ctx, fit, {"training_seconds": perf_counter() - timer, "iterations": i})
    if args.cut == "official":
        joblib.dump(bundle, ROOT / f"{base}.joblib")


if __name__ == "__main__":
    main()
