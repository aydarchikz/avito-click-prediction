"""Среднее прогнозов двух вариантов CatBoost по одним и тем же показам."""

import argparse
import json
import os
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.compare import probabilities
from src.tabular import indexed


def mean_predictions(paths, row_ids):
    if len(paths) != 2:
        raise ValueError("Для ансамбля нужны два файла прогнозов.")
    if row_ids.hasnans or not row_ids.is_unique:
        raise ValueError("Для каждого показа нужен уникальный row_id.")
    scores = [probabilities(path, row_ids) for path in paths]
    return pd.Series(np.mean(scores, axis=0), index=row_ids, name="click_probability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/tabular.toml"))
    args = parser.parse_args()
    with args.config.open("rb") as file:
        config = tomllib.load(file)
    root = Path(config["artifacts_dir"])
    data = Path(os.environ.get("AVITO_DATA_DIR", config["data_dir"])).expanduser()
    options = config["ensemble"]
    variant = f"catboost-{options['history']}"
    out = root / "ensemble"
    out.mkdir(parents=True, exist_ok=True)

    labels = None
    if args.split == "val":
        labels = indexed(pd.read_parquet(data / "val.parquet", columns=["row_id", "clicked"]))["clicked"]
        row_ids = labels.index
        filename = "val_predictions.csv"
    else:
        row_ids = pd.Index(pd.read_csv(data / "sample_submission.csv", usecols=["row_id"])["row_id"])
        filename = "submission.csv"
    paths = [root / profile / variant / filename for profile in options["profiles"]]
    score = mean_predictions(paths, row_ids)
    with FileLock(out / ".lock"), tempfile.TemporaryDirectory(dir=out) as tmp:
        temporary = Path(tmp) / filename
        score.to_csv(temporary)
        temporary.replace(out / filename)
        if labels is not None:
            metrics = {"rows": len(labels), "clicks": int(labels.sum()),
                       "roc_auc": roc_auc_score(labels, score),
                       "average_precision": average_precision_score(labels, score),
                       "log_loss": log_loss(labels, score), "brier": brier_score_loss(labels, score)}
            report = Path(tmp) / "metrics.json"
            report.write_text(json.dumps(metrics, indent=2) + "\n")
            report.replace(out / report.name)
            print(f"ROC-AUC {metrics['roc_auc']:.8f}")
    print(out / filename)


if __name__ == "__main__":
    main()
