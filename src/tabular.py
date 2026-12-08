"""Общий эксперимент на официальных train и val. Запуск из корня проекта."""

import argparse
import json
import os
import tempfile
import tomllib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from filelock import FileLock
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.content import fit_projection, load_content_features, recent_similarity
from src.history_features import load_embeddings
from src.past import PastRates
from src.stream_features import read_stream, stream_features

HISTORY = {
    "none": [],
    "text": ["hist_text_cos_mean"],
    "text-image": ["hist_text_cos_mean", "hist_image_cos_mean"],
}


STREAM_PROFILES = ("stream", "affinity", "catalog")
PROFILES = ("base", "attributes", "item", "item-user", "counts", "past", "repeat",
            "recent", "snapshot", *STREAM_PROFILES)


def model_config(config, profile):
    if profile not in PROFILES:
        raise ValueError(f"Неизвестный профиль: {profile}")
    cats = list(config["categorical"])
    if profile != "base":
        cats.extend(config["attributes"]["category_fields"])
    if profile in ("item", "item-user"):
        cats.append("item_id")
    if profile == "item-user":
        cats.append("user_id")
    catboost = config["catboost"] | config.get("ranking", {}).get(profile, {})
    return dict(config, categorical=cats, profile=profile, catboost=catboost)


def indexed(frame):
    if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
        raise ValueError("Ожидался уникальный непустой row_id у каждого показа.")
    return frame.set_index("row_id")


def load_split(data_dir, history_dir, split, config, history):
    fields = config["categorical"] + config["numeric"]
    table = indexed(pd.read_parquet(
        data_dir / f"{split}.parquet", columns=["row_id", "hour", *fields] + ([] if split == "test" else ["clicked"])
    ))
    target = table.pop("clicked") if split != "test" else None
    if target is not None and (target.isna().any() or set(target.unique()) != {0, 1}):
        raise ValueError(f"В {split} ожидались обе бинарные метки.")
    hour = table.pop("hour") * (2 * np.pi / 24)
    table["hour_sin"] = np.sin(hour)
    table["hour_cos"] = np.cos(hour)
    for col in config["categorical"]:
        table[col] = table[col].astype("string").fillna("__missing__").astype("category")
    for col in config["log1p"]:
        if table[col].lt(0).any():
            raise ValueError(f"Для log1p ожидались неотрицательные значения {col}.")
        table[col] = np.log1p(table[col].astype("float64"))
    for col in ("seller_reviews", "seller_rating"):
        table[f"{col}_missing"] = table[col].isna().astype("uint8")

    if history:
        features = indexed(pd.read_parquet(
            history_dir / f"{split}.parquet", columns=["row_id", *history]
        ))
        same_keys = (
            len(features) == len(table) and features.index.dtype == table.index.dtype
            and table.index.isin(features.index).all()
        )
        if not same_keys:
            raise ValueError(f"Ключи признаков истории и выборки {split} различаются.")
        for col in history:
            table[col] = pd.to_numeric(features[col], errors="raise").reindex(table.index)
    return table, target


def read_context(data_dir, split):
    return indexed(pd.read_parquet(data_dir / f"{split}.parquet", columns=[
        "row_id", "item_id", "user_id", "request_id", "session_id", "day_index", "hour", "minute", "category",
    ]))


def append_stats(table, stats, profile):
    if profile == "counts":
        stats = stats.filter(like="_log_shows")
    if not table.index.equals(stats.index):
        raise ValueError("Строки статистик и признаки не выровнены.")
    return pd.concat([table, stats], axis=1)


def prepare_fit(table, target, keys, config):
    profile = config["profile"]
    interactions = ("repeat", "recent", "snapshot", *STREAM_PROFILES)
    if profile not in ("counts", "past", *interactions):
        return table, None
    options = config["past"]
    encoder = PastRates(options["strength"], interactions=profile in interactions,
                        recency={"recent": "event", "snapshot": "snapshot"}.get(profile))
    stats = encoder.fit_transform(keys, target, options["block_hours"])
    return append_stats(table, stats, config["profile"]), encoder


def augment(table, data_dir, split, config, projection=None):
    profile = config["profile"]
    if profile not in STREAM_PROFILES:
        return table, None

    keys, ids = read_stream(data_dir, split)
    extended = profile != "stream"
    stats = stream_features(keys, extended=extended).loc[ids].loc[table.index]
    table = append_stats(table, stats, profile)
    if not extended:
        return table, None

    options = config["content"]
    embeddings = load_embeddings(data_dir)
    if projection is None:
        projection = {}
        if profile == "catalog":
            projection = fit_projection(embeddings[1], options["components"], config["seed"])
    content = load_content_features(data_dir, split, embeddings, projection).loc[table.index]
    affinity = recent_similarity(keys, table.index, embeddings, options["recent_minutes"])
    return append_stats(table, pd.concat([content, affinity], axis=1), profile), projection


def build_model(name, config, columns):
    cats = config["categorical"]
    if name == "catboost":
        # Явные индикаторы значений исключают внутренние CTR по перестановкам train.
        features = ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
            ("numeric", "passthrough", [col for col in columns if col not in cats]),
        ], sparse_threshold=1.0)
        return make_pipeline(features, CatBoostClassifier(
            **config["catboost"], random_seed=config["seed"],
            loss_function="Logloss", allow_writing_files=False, verbose=False,
        ))
    params = config["logreg"]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [col for col in columns if col not in cats]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=params["min_frequency"]), cats),
    ], sparse_threshold=1.0)
    return make_pipeline(preprocess, LogisticRegression(
        C=params["C"], max_iter=params["max_iter"], random_state=config["seed"],
    ))


def slice_auc(labels, probability):
    if labels.nunique() != 2:
        return None
    return float(roc_auc_score(labels, probability))


def evaluate(probability, table, target, known_item):
    scored = table[["category", "history_count"]].copy()
    scored["has_history"] = scored.pop("history_count").gt(0)
    groups = ["category", "has_history"]
    if known_item is not None:
        scored["known_item"] = known_item
        groups.append("known_item")
    scored["clicked"] = target
    scored["p"] = probability
    slices = []
    for field in groups:
        for value, group in scored.groupby(field, observed=True):
            labels = group["clicked"]
            auc = slice_auc(labels, group["p"])
            slices.append({"field": field, "value": str(value), "rows": len(group),
                           "clicks": int(labels.sum()), "roc_auc": auc})
    return {"rows": len(target), "clicks": int(target.sum()), "slices": slices,
            "roc_auc": float(roc_auc_score(target, probability)),
            "average_precision": float(average_precision_score(target, probability)),
            "log_loss": float(log_loss(target, probability)),
            "brier": float(brier_score_loss(target, probability))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "predict"])
    parser.add_argument("--model", choices=["logreg", "catboost"], required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--history", choices=HISTORY, default="none")
    parser.add_argument("--config", type=Path, default=Path("configs/tabular.toml"))
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    config = model_config(config, args.profile or config["default_profile"])
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", config["data_dir"])).expanduser()
    root = Path(config["artifacts_dir"])
    out = root / config["profile"] / f"{args.model}-{args.history}"
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".lock"), tempfile.TemporaryDirectory(dir=out) as tmp:
        run(args, config, data_dir, root / "history", out, Path(tmp))


def run(args, config, data_dir, history_dir, out, tmp):
    bundle = out / "model.joblib"
    predictions = out / "val_predictions.csv"
    report = out / "metrics.json"
    submission = out / "submission.csv"
    if args.action == "train":
        table, target = load_split(data_dir, history_dir, "train", config, HISTORY[args.history])
        keys = read_context(data_dir, "train").loc[table.index]
        prep_start = perf_counter()
        table, encoder = prepare_fit(table, target, keys, config)
        table, projection = augment(table, data_dir, "train", config)
        prep_seconds = perf_counter() - prep_start
        model = build_model(args.model, config, table.columns)
        start = perf_counter()
        model.fit(table, target)
        seconds = perf_counter() - start
        payload = {"encoder": encoder, "projection": projection, "known_items": keys["item_id"].unique(),
                   "prep_seconds": prep_seconds, "model": model, "config": config, "history": args.history,
                   "train_rows": len(table), "fit_seconds": seconds}
        joblib.dump(payload, tmp / bundle.name)
        report.unlink(missing_ok=True)
        predictions.unlink(missing_ok=True)
        submission.unlink(missing_ok=True)
        (tmp / bundle.name).replace(bundle)
        print(f"{bundle}: {len(table)} строк, fit {seconds:.2f} с")
        return

    payload = joblib.load(bundle)
    split = "val" if args.action == "evaluate" else "test"
    table, target = load_split(
        data_dir, history_dir, split, payload["config"], HISTORY[payload["history"]]
    )
    keys = read_context(data_dir, split).loc[table.index]
    if payload.get("encoder") is not None:
        stats = payload["encoder"].transform(keys)
        table = append_stats(table, stats, payload["config"]["profile"])
    table, _ = augment(table, data_dir, split, payload["config"], payload.get("projection"))
    start = perf_counter()
    probability = pd.Series(payload["model"].predict_proba(table)[:, 1],
                            index=table.index, name="click_probability")
    predict_seconds = perf_counter() - start
    if not probability.between(0, 1).all():
        raise ValueError("Для каждого показа ожидалась конечная вероятность.")
    if args.action == "predict":
        ids = pd.Index(pd.read_csv(data_dir / "sample_submission.csv", usecols=["row_id"])["row_id"])
        if not ids.is_unique or len(ids) != len(table) or not ids.isin(table.index).all():
            raise ValueError("Ключи row_id файла показов и шаблона различаются.")
        probability.loc[ids].to_csv(tmp / submission.name)
        (tmp / submission.name).replace(submission)
        print(submission)
        return
    probability.to_csv(tmp / predictions.name)
    known = keys["item_id"].isin(payload["known_items"]) if "known_items" in payload else None
    metrics = evaluate(probability, table, target, known)
    metrics.update(train_rows=payload["train_rows"], fit_seconds=payload["fit_seconds"],
                   prep_seconds=payload.get("prep_seconds"), predict_seconds=predict_seconds)
    (tmp / report.name).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    report.unlink(missing_ok=True)
    (tmp / predictions.name).replace(predictions)
    (tmp / report.name).replace(report)
    print(f"{out}: ROC-AUC {metrics['roc_auc']:.8f}")


if __name__ == "__main__":
    main()
