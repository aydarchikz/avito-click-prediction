import unittest

import numpy as np
import pandas as pd

from src.content import recent_similarity


class RecentSimilarityTest(unittest.TestCase):
    def test_uses_only_latest_strictly_earlier_minute(self):
        keys = pd.DataFrame({
            "day_index": [0] * 6, "hour": [0] * 6, "minute": [3, 5, 5, 5, 1, 3],
            "user_id": ["u"] * 6, "session_id": ["s", "s", "s", "s", "s", "other"],
            "item_id": ["other", "candidate", "negative", "candidate", "candidate", "negative"],
        }, index=pd.Index(list("abcdef"), name="row_id"))
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        embeddings = pd.Index(["candidate", "other", "negative"]), {"text": (vectors, np.ones(3, dtype=bool))}
        target = pd.Index(["b", "e"], name="row_id")
        observed = recent_similarity(keys, target, embeddings, window=3)
        self.assertEqual(observed.loc["b", "recent_user_text_mean"], -0.5)
        self.assertEqual(observed.loc["b", "recent_session_text_mean"], 0)
        self.assertTrue(observed.loc["e"].isna().all())
        self.assertTrue(recent_similarity(keys, target, embeddings, window=1).isna().all().all())
