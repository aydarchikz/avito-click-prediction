"""Логистическая модель с регуляризацией эффектов устройства и объявления."""

import argparse
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiment import datasets, save_result
from prepare import ROOT

BUCKETS = ["price", "seller_reviews", "seller_rating", "history_count", "item_id_log_shows", "item_id_click_lift",
           "user_id_click_lift", "stream_user_item_log_minutes_since", "stream_item_log_age", "volume_item_180"]


def entities(x, ctx, cross):
    fields = pd.DataFrame(index=x.index)
    if not cross:
        return fields
    repeat = x["stream_user_item_log_shows"].gt(0).astype("uint8").astype("string")
    same_session = x["stream_session_item_log_shows"].gt(0).astype("uint8").astype("string")
    fields["listing"] = ctx.item_id
    fields["device"] = ctx.user_id
    fields["device_category"] = ctx.user_id.str.cat(ctx.category, sep="/")
    fields["listing_repeat"] = ctx.item_id.str.cat(repeat, sep="/")
    fields["listing_session_repeat"] = ctx.item_id.str.cat(same_session, sep="/")
    return fields


def bucketize(x, limits):
    features = {}
    for key, edges in limits.items():
        values = x[key].to_numpy(dtype=np.float64)
        codes = np.searchsorted(edges, values)
        codes[~np.isfinite(values)] = -1
        features[f"bucket_{key}"] = codes
    return pd.DataFrame(features, index=x.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--cross", action="store_true")
    args = parser.parse_args()
    x, y, fit, _, z, labels, ctx, _, config = datasets(args.cut, "windows")
    categories = config["categorical"]
    numeric = [col for col in x if col not in categories]
    limits = {name: np.unique(x[name].dropna().quantile([.1,.25,.5,.75,.9]).to_numpy()) for name in BUCKETS}
    ids = entities(x, fit, args.cross)
    bins = bucketize(x, limits)
    x = x.join(ids).join(bins)
    z = z.join(entities(z, ctx, args.cross)).join(bucketize(z, limits))
    columns = [("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
               ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=20), [*categories, *bins])]
    if args.cross:
        columns.append(("ids", OneHotEncoder(handle_unknown="ignore", min_frequency=5), list(ids)))
    prep = ColumnTransformer(columns, sparse_threshold=1)
    model = make_pipeline(prep, LogisticRegression(solver="liblinear", C=.20, random_state=42, max_iter=150))
    timer = perf_counter()
    model.fit(x, y)
    name = f"logit-{'cross' if args.cross else 'basic'}-{args.cut}"
    save_result(name, labels, model.predict_proba(z)[:,1], ctx, fit, {"training_seconds": perf_counter()-timer})
    if args.cut == "official":
        joblib.dump({"model": model, "limits": limits, "cross": args.cross}, ROOT / f"{name}.joblib")


if __name__ == "__main__":
    main()
