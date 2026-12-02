"""
Unit tests for the core NILM pipeline modules.

Run:
    python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_prep import (
    add_on_off_labels,
    chrono_split,
    compute_typical_watts,
    load_and_resample,
)
from src.evaluate import evaluate_appliance
from src.features import make_features
from src.models import combinatorial_optimization


class TestDataPrep(unittest.TestCase):
    def test_load_and_resample_handles_short_and_long_gaps(self):
        # Create 20 minutes of data with:
        #   - 2-minute gap at indices 3..4 (should be interpolated)
        #   - 8-minute gap at indices 8..15 (should be dropped, since limit=5)
        timestamps = pd.date_range("2014-01-01 00:00:00", periods=20, freq="1min")
        keep_mask = np.ones(20, dtype=bool)
        keep_mask[3:5] = False
        keep_mask[8:16] = False

        df = pd.DataFrame(
            {
                "Time": timestamps[keep_mask],
                "Aggregate": 100.0,
                "Appliance1": 90.0,
                "Appliance2": 0.0,
                "Appliance5": 0.0,
                "Appliance8": 0.0,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            df.to_csv(csv_path, index=False)
            res = load_and_resample(csv_path, freq="1min")

        # Total 20 mins: 2-min gap filled (+2), 8-min gap leaves 3 trailing NaNs dropped
        # Indices 8..12 get forward-interpolated by limit=5, 13..15 remain NaN and are dropped
        self.assertEqual(len(res), 17)
        self.assertFalse(res.isna().any().any())
        self.assertIn("total", res.columns)
        self.assertIn("fridge", res.columns)

    def test_chrono_split_has_no_overlap_or_leakage(self):
        idx = pd.date_range("2014-01-01", periods=100, freq="1min")
        df = pd.DataFrame({"total": np.arange(100, dtype=float)}, index=idx)
        train, test = chrono_split(df, train_frac=0.7)

        self.assertEqual(len(train), 70)
        self.assertEqual(len(test), 30)
        self.assertLess(train.index.max(), test.index.min())

    def test_labels_and_typical_watts(self):
        idx = pd.date_range("2014-01-01", periods=6, freq="1min")
        df = pd.DataFrame(
            {
                "total": [100, 100, 2900, 2900, 100, 1300],
                "fridge": [90, 95, 85, 0, 0, 0],
                "kettle": [0, 0, 2700, 2800, 0, 0],
                "microwave": [0, 0, 0, 0, 0, 1200],
                "washing_machine": [0, 0, 0, 0, 0, 0],
            },
            index=idx,
        )
        labeled = add_on_off_labels(df)
        self.assertListEqual(labeled["kettle_state"].tolist(), [0, 0, 1, 1, 0, 0])

        watts = compute_typical_watts(labeled)
        self.assertEqual(watts["fridge"], 90.0)
        self.assertEqual(watts["kettle"], 2750.0)
        self.assertEqual(watts["microwave"], 1200.0)


class TestFeaturesAndModels(unittest.TestCase):
    def test_make_features_columns_and_no_nans(self):
        idx = pd.date_range("2014-01-01", periods=30, freq="1min")
        df = pd.DataFrame({"total": np.linspace(100, 500, 30)}, index=idx)
        X = make_features(df, win=10)

        expected_cols = [
            "total",
            "roll_mean",
            "roll_std",
            "diff",
            "lag_1",
            "lag_5",
            "lag_10",
            "hour",
            "dow",
            "minute",
        ]
        self.assertListEqual(list(X.columns), expected_cols)
        self.assertEqual(len(X), 20)
        self.assertFalse(X.isna().any().any())

    def test_combinatorial_optimization_identifies_loads(self):
        on_watts = {"fridge": 90, "kettle": 2800, "microwave": 1200}
        idx = pd.date_range("2014-01-01", periods=4, freq="1min")
        total = pd.Series([0, 90, 2800, 2890], index=idx)

        preds = combinatorial_optimization(total, on_watts=on_watts)
        self.assertListEqual(preds["fridge"].tolist(), [0, 1, 0, 1])
        self.assertListEqual(preds["kettle"].tolist(), [0, 0, 1, 1])
        self.assertListEqual(preds["microwave"].tolist(), [0, 0, 0, 0])


class TestEvaluation(unittest.TestCase):
    def test_evaluate_appliance_exact_match(self):
        idx = pd.date_range("2014-01-01", periods=4, freq="1min")
        y_true = pd.Series([0, 1, 0, 1], index=idx)
        y_pred = pd.Series([0, 1, 0, 1], index=idx)
        true_watts = pd.Series([0.0, 100.0, 0.0, 100.0], index=idx)

        metrics = evaluate_appliance(
            y_true, y_pred, true_watts, "fridge", on_watts={"fridge": 100}
        )
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["energy_error_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
