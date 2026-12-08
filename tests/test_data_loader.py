"""
Unit tests for data loader, chronological splitting, and leakage guards.
"""

import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from src.data_loader import load_user_day_data, chronological_split, EXCLUDED_FEATURES, METADATA_COLUMNS


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        # Create small synthetic test CSV
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        users = ["USER_A", "USER_B", "USER_C"]
        rows = []
        for d in dates:
            for u in users:
                rows.append({
                    "user_id": u,
                    "date": d,
                    "logon_count": np.random.randint(1, 20),
                    "file_count": np.random.randint(0, 10),
                    "email_count": np.random.randint(0, 50),
                    "total_logon_activity_z_user": 1.5,  # Leakage feature
                    "is_insider": 0,  # Label
                    "role": "Engineer",  # Categorical metadata
                })
        self.test_df = pd.DataFrame(rows)
        self.csv_path = self.temp_path / "test_user_day.csv"
        self.test_df.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_user_day_data_basic(self):
        df, features = load_user_day_data(str(self.csv_path))
        self.assertEqual(len(df), 30)
        self.assertEqual(df["user_id"].nunique(), 3)
        self.assertIn("logon_count", features)
        self.assertIn("file_count", features)
        self.assertIn("email_count", features)

    def test_label_and_leakage_exclusion(self):
        df, features = load_user_day_data(str(self.csv_path))
        # Ensure label column is completely excluded from model features
        self.assertNotIn("is_insider", features)
        # Ensure leakage-prone z-user features are excluded
        self.assertNotIn("total_logon_activity_z_user", features)
        # Ensure categorical metadata is excluded
        self.assertNotIn("role", features)

    def test_chronological_split(self):
        df, _ = load_user_day_data(str(self.csv_path))
        train, test = chronological_split(df, train_fraction=0.7)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(test), 0)
        self.assertEqual(len(train) + len(test), len(df))
        # Strict chronological separation: train max date must strictly precede test min date
        self.assertLess(train["date"].max(), test["date"].min())

    def test_invalid_dates_fail(self):
        bad_csv = self.temp_path / "bad_date.csv"
        bad_csv.write_text("user_id,date,logon_count\nU1,not_a_date,5\n")
        with self.assertRaises(ValueError):
            load_user_day_data(str(bad_csv))


if __name__ == "__main__":
    unittest.main()
