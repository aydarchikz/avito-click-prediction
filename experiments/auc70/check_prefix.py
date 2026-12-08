"""Проверка расчета по доступному префиксу журнала."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from prepare import recent_sequences, window_features
from src.past import absolute_minute
from src.stream_features import read_stream


def main():
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    keys, _ = read_stream(data, "train")
    minutes = absolute_minute(keys)
    moments = [120, 450, 720, 1439, 1440, 1441, 1800, 2200, 2500, 2879]
    keys = keys.loc[minutes.isin(np.concatenate([np.arange(t-3,t+4) for t in moments]))]
    minute = absolute_minute(keys)
    items = pd.Index(pq.read_table(data / "item_embeddings.parquet", columns=["item_id"])["item_id"].to_numpy())
    selected = pd.Index([r for t in moments for r in keys.index[minute.eq(t)][:5]], name="row_id")
    actual = recent_sequences(keys, selected, items)
    windows = window_features(pd.DataFrame(index=selected), keys, selected)
    for i, rid in enumerate(selected):
        earlier = keys.loc[minute.lt(minute[rid]) | keys.index.isin([rid])]
        one = pd.Index([rid], name="row_id")
        expected = recent_sequences(earlier, one, items)
        for left, right in zip(actual, expected):
            np.testing.assert_array_equal(left[i], right[0])
        expected_windows = window_features(pd.DataFrame(index=one), earlier, one)
        pd.testing.assert_series_equal(windows.loc[rid], expected_windows.loc[rid], atol=1e-6)
    print(len(selected), "показов. Убрали будущие строки и соседей по минуте. Признаки совпали.")


if __name__ == "__main__":
    main()
