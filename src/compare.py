"""Парное сравнение двух файлов вероятностей на официальной val."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def probabilities(path, row_ids):
    result = pd.read_csv(path, usecols=["row_id", "click_probability"]).set_index("row_id")
    if not result.index.is_unique or len(result) != len(row_ids) or not row_ids.isin(result.index).all():
        raise ValueError(f"{path}: ключи прогнозов отличаются от ключей выборки.")
    score = result.loc[row_ids, "click_probability"]
    if not score.between(0, 1).all():
        raise ValueError(f"{path}: ожидалась вероятность для каждого показа.")
    return score.to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должно быть положительным")
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    val = pd.read_parquet(data_dir / "val.parquet", columns=["row_id", "session_id", "user_id", "item_id", "clicked"])
    if val["session_id"].isna().any() or val["row_id"].isna().any() or not val["row_id"].is_unique:
        raise ValueError("Проверьте ключи val.")
    ids = pd.Index(val["row_id"])
    first, second = probabilities(args.first, ids), probabilities(args.second, ids)
    y = val["clicked"].to_numpy()
    a, b = roc_auc_score(y, first), roc_auc_score(y, second)
    print(f"ROC-AUC {a:.8f} и {b:.8f}, разность {b-a:+.8f}", flush=True)

    bins = pd.qcut(second, 10, labels=False, duplicates="drop")
    deciles = pd.DataFrame({"bin": bins, "p": second, "y": y}).groupby("bin").agg(
        rows=("y", "size"), mean_score=("p", "mean"), ctr=("y", "mean"),
    )
    if not deciles.empty:
        print("Нижняя и верхняя группы по оценке второй модели:")
        print(deciles.iloc[[0, -1]].to_string())

    pair_keys = ["user_id", "item_id"]
    fit_pairs = pd.MultiIndex.from_frame(pd.read_parquet(data_dir / "train.parquet", columns=pair_keys))
    seen = pd.MultiIndex.from_frame(val[pair_keys]).isin(fit_pairs.unique())
    for name, mask in (("Знакомая пара", seen), ("Новая пара", ~seen)):
        if np.unique(y[mask]).size == 2:
            pair_a = roc_auc_score(y[mask], first[mask])
            pair_b = roc_auc_score(y[mask], second[mask])
            print(f"{name}: {mask.sum()} показов, ROC-AUC {pair_a:.8f} и {pair_b:.8f}")

    # В каждой реплике у обеих моделей одни и те же сессии и веса показов.
    codes, sessions = pd.factorize(val["session_id"])
    n = len(sessions)
    rng = np.random.default_rng(args.seed)
    deltas = []
    for _ in range(args.repeats):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        weights = counts[codes]
        if np.unique(y[weights > 0]).size == 2:
            deltas.append(roc_auc_score(y, second, sample_weight=weights)
                          - roc_auc_score(y, first, sample_weight=weights))
    if not deltas:
        raise ValueError("Ни одна реплика не содержит оба класса.")
    low, high = np.quantile(deltas, [0.025, 0.975])
    print(f"95% интервал разности: [{low:+.8f}, {high:+.8f}]; "
          f"сессий {n}, реплик {len(deltas)}/{args.repeats}, seed {args.seed}")


if __name__ == "__main__":
    main()
