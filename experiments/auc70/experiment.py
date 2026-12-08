"""Временные срезы и оценка экспериментов."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from prepare import ROOT
from src.past import absolute_minute
from src.tabular import append_stats, model_config, prepare_fit


def temporal_masks(keys, boundary):
    later = absolute_minute(keys).ge(boundary)
    earlier = ~later
    for key in ("session_id", "request_id"):
        earlier &= ~keys[key].isin(keys.loc[later, key].unique())
    return earlier, later


def datasets(cut, features):
    fit = pd.read_parquet(ROOT / "context-train.parquet")
    target = pd.read_parquet(ROOT / "labels-train.parquet")["clicked"]
    train = pd.read_parquet(ROOT / f"{features}-train.parquet")
    assert fit.index.equals(train.index) and target.index.equals(train.index)
    if cut == "official":
        val = pd.read_parquet(ROOT / f"{features}-val.parquet")
        ctx = pd.read_parquet(ROOT / "context-val.parquet")
        labels = pd.read_parquet(ROOT / "labels-val.parquet")["clicked"]
        train_rows = np.arange(len(train))
        val_rows = np.arange(len(val))
    else:
        earlier, later = temporal_masks(fit, int(cut) * 60)
        train_rows, val_rows = np.flatnonzero(earlier), np.flatnonzero(later)
        val, ctx, labels = train.iloc[val_rows], fit.iloc[val_rows], target.iloc[val_rows]
        train, fit, target = train.iloc[train_rows], fit.iloc[train_rows], target.iloc[train_rows]
    assert absolute_minute(fit).max() < absolute_minute(ctx).min()
    assert val.index.equals(ctx.index) and val.index.equals(labels.index)
    assert set(fit.session_id).isdisjoint(ctx.session_id)
    assert set(fit.request_id).isdisjoint(ctx.request_id)
    config = model_config(tomllib.loads(Path("configs/tabular.toml").read_text()), "affinity")
    train, encoder = prepare_fit(train, target, fit, config)
    val = append_stats(val, encoder.transform(ctx), config["profile"])
    return train, target, fit, train_rows, val, labels, ctx, val_rows, config


def compare(labels, scores, ctx, fit):
    known = pd.MultiIndex.from_frame(fit[["user_id", "item_id"]].drop_duplicates())
    mask = pd.MultiIndex.from_frame(ctx[["user_id", "item_id"]]).isin(known)
    return {"roc_auc": roc_auc_score(labels, scores), "ap": average_precision_score(labels, scores),
            "log_loss": log_loss(labels, scores), "rows": len(labels),
            "new_pair_auc": roc_auc_score(labels[~mask], scores[~mask]), "new_pairs": int((~mask).sum()),
            "seen_pair_auc": roc_auc_score(labels[mask], scores[mask])}


def save_result(tag, labels, scores, ctx, fit, information):
    report = information | compare(labels, scores, ctx, fit)
    frame = pd.DataFrame({"click_probability": scores}, index=labels.index)
    frame.to_parquet(ROOT / f"{tag}.parquet")
    (ROOT / f"{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(tag, json.dumps(report), flush=True)
    return report
