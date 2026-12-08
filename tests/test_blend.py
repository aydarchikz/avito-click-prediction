import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.blend import mean_predictions


class BlendTest(unittest.TestCase):
    def test_aligns_components_and_rejects_missing_rows(self):
        ids = pd.Index(["a", "b"], name="row_id")
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.csv"
            second = Path(tmp) / "second.csv"
            first.write_text("row_id,click_probability\nb,0.2\na,0.4\n")
            second.write_text("row_id,click_probability\na,0.6\nb,0.3\n")
            result = mean_predictions([first, second], ids)
            pd.testing.assert_series_equal(
                result, pd.Series([0.5, 0.25], index=ids, name="click_probability")
            )
            second.write_text("row_id,click_probability\na,0.6\n")
            with self.assertRaises(ValueError):
                mean_predictions([first, second], ids)
