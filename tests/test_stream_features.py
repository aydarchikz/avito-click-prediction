import unittest

import numpy as np
import pandas as pd

from src.stream_features import stream_features


class StreamFeaturesTest(unittest.TestCase):
    def test_strictly_earlier_minutes(self):
        keys = pd.DataFrame({
            "day_index": [0, 0, 0, 0, 1, 0], "hour": [0] * 6,
            "minute": [1, 1, 4, 4, 1, 20], "price": [10, 20, 40, 100, 120, 45],
            "user_id": ["u"] * 5 + ["x"], "item_id": ["a"] * 5 + ["b"],
            "session_id": ["s"] * 4 + ["t", "q"],
            "request_id": ["r", "r", "w", "z", "n", "k"],
            "category": ["c"] * 5 + ["d"], "subcategory": ["c1"] * 5 + ["d1"],
        }, index=pd.Index(list("abcdef"), name="row_id"))
        features = stream_features(keys.sample(frac=1, random_state=5), extended=True).reindex(keys.index)
        for row in keys.index:
            minutes = keys["day_index"] * 1440 + keys["minute"]
            truncated = keys.loc[minutes.lt(minutes[row]) | keys.index.isin([row])]
            pd.testing.assert_series_equal(features.loc[row], stream_features(truncated, extended=True).loc[row],
                                           atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(features.loc["c", "stream_item_log_shows"], np.log1p(2))
        self.assertAlmostEqual(features.loc["c", "stream_session_item_log_shows"], np.log1p(2))
        self.assertAlmostEqual(features.loc["e", "stream_session_item_log_shows"], 0)
        self.assertAlmostEqual(features.loc["c", "stream_user_log_request_distinct"], np.log1p(1))
        self.assertAlmostEqual(features.loc["c", "stream_user_log_item_distinct"], np.log1p(1))
        self.assertAlmostEqual(features.loc["e", "stream_user_item_log_session_distinct"], np.log1p(1))
        self.assertAlmostEqual(features.loc["c", "stream_item_log_minutes_since"], np.log1p(3))
        self.assertAlmostEqual(features.loc["e", "stream_item_log_shows_60m"], 0)
        self.assertAlmostEqual(features.loc["f", "stream_item_log_shows_15m"], 0)
        self.assertAlmostEqual(features.loc["c", "stream_user_category_price_delta"],
                               np.log1p(40) - (np.log1p(10) + np.log1p(20)) / 2)
