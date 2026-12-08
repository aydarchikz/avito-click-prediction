"""Сравнение гипотез внутри train на периоде после выбранной границы."""

import argparse
import json
import os
import tomllib
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.tabular import (
    HISTORY, PROFILES, append_stats, augment, build_model, load_split, model_config,
    prepare_fit, read_context, slice_auc,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "catboost"], required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--history", choices=HISTORY, default="none")
    parser.add_argument("--config", type=Path, default=Path("configs/tabular.toml"))
    parser.add_argument("--cutoff-hour", type=int, choices=[24, 36], default=24)
    parser.add_argument("--iterations", type=int, help="Число деревьев для сравнения на train")
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = model_config(tomllib.load(stream), args.profile)
    if args.iterations is not None:
        if args.iterations < 1 or args.model != "catboost":
            parser.error("--iterations задаёт положительное число деревьев CatBoost")
        config["catboost"]["iterations"] = args.iterations
    data = Path(os.environ.get("AVITO_DATA_DIR", config["data_dir"])).expanduser()
    root = Path(config["artifacts_dir"])
    x, y = load_split(data, root / "history", "train", config, HISTORY[args.history])
    x, _ = augment(x, data, "train", config)
    keys = read_context(data, "train").loc[x.index]
    absolute_hour = 24 * keys["day_index"].astype(int) + keys["hour"]
    valid = absolute_hour.ge(args.cutoff_hour)
    fit = ~valid
    for col in ("session_id", "request_id"):
        fit &= ~keys[col].isin(keys.loc[valid, col].unique())
    known = keys.loc[valid, "item_id"].isin(keys.loc[fit, "item_id"].unique())
    xa, encoder = prepare_fit(x.loc[fit], y.loc[fit], keys.loc[fit], config)
    xv = x.loc[valid]
    if encoder is not None:
        xv = append_stats(xv, encoder.transform(keys.loc[valid]), args.profile)
    model = build_model(args.model, config, xa.columns)
    start = perf_counter()
    model.fit(xa, y.loc[fit])
    seconds = perf_counter() - start
    score = pd.Series(model.predict_proba(xv)[:, 1], index=y.index[valid])
    labels = y.loc[valid]
    record = {
        "model": args.model, "profile": args.profile, "cutoff_hour": args.cutoff_hour,
        "history": args.history,
        "iterations": config["catboost"]["iterations"] if args.model == "catboost" else None,
        "train_rows": int(fit.sum()), "validation_rows": len(labels),
        "purged": int((~(fit | valid)).sum()), "known_items_rows": int(known.sum()),
        "auc": roc_auc_score(labels, score),
        "known_auc": slice_auc(labels[known], score[known]),
        "new_auc": slice_auc(labels[~known], score[~known]),
        "fit_seconds": seconds,
    }
    out = root / "development"
    out.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record, indent=2)
    suffix = f"-h{args.cutoff_hour}" if args.cutoff_hour != 24 else ""
    if args.iterations is not None:
        suffix += f"-i{args.iterations}"
    if args.history != "none":
        suffix += f"-{args.history}"
    (out / f"{args.model}-{args.profile}{suffix}.json").write_text(encoded + "\n")
    print(encoded, flush=True)


if __name__ == "__main__":
    main()
