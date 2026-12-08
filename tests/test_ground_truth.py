"""
Unit tests for ground-truth mapping and answer key integration.
"""

import unittest
import pandas as pd

from src.ground_truth import (
    get_cert_r42_malicious_user_days,
    get_cert_r42_scenario_windows,
    attach_ground_truth_labels,
)


class TestGroundTruth(unittest.TestCase):
    def test_cert_r42_malicious_days_cache(self):
        df = get_cert_r42_malicious_user_days(use_cache=True)
        self.assertGreater(len(df), 500)
        self.assertIn("user_id", df.columns)
        self.assertIn("date", df.columns)
        self.assertIn("scenario", df.columns)
        self.assertEqual(df["user_id"].nunique(), 70)

    def test_scenario_windows(self):
        windows = get_cert_r42_scenario_windows()
        self.assertEqual(len(windows), 70)
        self.assertTrue((windows["start"] <= windows["end"]).all())

    def test_attach_ground_truth_labels(self):
        test_df = pd.DataFrame([
            {"user_id": "AAM0658", "date": "2010-10-23", "value": 10}, # Known malicious day
            {"user_id": "AAM0658", "date": "2010-01-05", "value": 2},  # Normal day
            {"user_id": "NORMAL_USER", "date": "2010-10-23", "value": 5},
        ])
        labeled = attach_ground_truth_labels(test_df, user_col="user_id", date_col="date")
        self.assertIn("is_malicious", labeled.columns)
        self.assertIn("scenario", labeled.columns)
        self.assertEqual(labeled.loc[0, "is_malicious"], 1)
        self.assertEqual(labeled.loc[1, "is_malicious"], 0)
        self.assertEqual(labeled.loc[2, "is_malicious"], 0)


if __name__ == "__main__":
    unittest.main()
