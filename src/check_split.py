"""Проверка временных границ и ключей официальных разбиений."""
import argparse
import os
from pathlib import Path

import pandas as pd


def read_keys(data_dir, split):
    keys = pd.read_parquet(
        data_dir / f"{split}.parquet",
        columns=["row_id", "request_id", "session_id", "day_index", "hour", "minute"],
    )
    if keys.isna().any().any() or not keys["row_id"].is_unique:
        raise ValueError(f"{split}: пропуски в ключах или времени либо повтор row_id.")
    # day_index хранится как uint8; переводим к int перед умножением.
    minutes = (keys["day_index"].astype(int) * 24 + keys["hour"]) * 60 + keys["minute"]
    return keys, minutes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Проверить test после выбора модели")
    args = parser.parse_args()
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    splits = ("train", "val", "test") if args.include_test else ("train", "val")
    seen = {field: pd.Index([]) for field in ("row_id", "request_id", "session_id")}
    previous_end = -1
    for split in splits:
        rows, minutes = read_keys(data_dir, split)
        print(f"{split}: {len(rows)} показов, минуты {minutes.min()}–{minutes.max()}")
        if rows.empty or previous_end >= minutes.min():
            raise ValueError("Пустое разбиение или пересечение временных диапазонов.")
        previous_end = minutes.max()
        for field, past in seen.items():
            ids = pd.Index(rows[field].unique())
            overlap = len(past.intersection(ids))
            print(f"{field}: {overlap} общих ключей с предыдущими разбиениями")
            if overlap:
                raise ValueError(f"Между выборками повторяются {field}.")
            seen[field] = past.union(ids, sort=False)


if __name__ == "__main__":
    main()
