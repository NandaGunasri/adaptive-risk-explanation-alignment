"""
Unit tests for drift detection and adaptive calibration logic.
"""

import unittest
import numpy as np
import pandas as pd

from src.drift import (
    population_shift_score,
    adaptive_reference_scores,
    adaptive_risk_threshold,
    DriftAwareRecalibrator,
)


class TestDriftAndAdaptation(unittest.TestCase):
    def test_population_shift_score_synthetic(self):
        # Base reference distribution
        df_ref = pd.DataFrame({
            "f1": np.random.normal(0, 1, 100),
            "f2": np.random.normal(10, 2, 100),
        })
        # Stationary current distribution
        df_same = pd.DataFrame({
            "f1": np.random.normal(0, 1, 100),
            "f2": np.random.normal(10, 2, 100),
        })
        # Shifted current distribution
        df_shifted = pd.DataFrame({
            "f1": np.random.normal(5, 1, 100),
            "f2": np.random.normal(25, 2, 100),
        })

        shift_stat_same = population_shift_score(df_ref, df_same)
        shift_stat_diff = population_shift_score(df_ref, df_shifted)

        self.assertGreater(shift_stat_diff, shift_stat_same)
        self.assertGreater(shift_stat_diff, 1.0)

    def test_drift_aware_recalibrator_sequential_timing(self):
        # Ensure that batch 1 uses reference available BEFORE batch 1
        history = np.linspace(0.1, 0.8, 500)
        recalibrator = DriftAwareRecalibrator(
            quantile=0.98,
            max_history=1000,
            min_reference=100,
        ).fit(history)

        init_thresh = recalibrator.threshold
        batch1 = np.linspace(0.2, 0.9, 100)

        # Process batch 1 without drift
        res1 = recalibrator.process_batch(
            batch_scores=batch1,
            batch_start="2024-01-01",
            drift_score=0.01,
            drift_limit=0.05,
        )
        # Threshold used for batch 1 must equal initial threshold before batch 1
        self.assertAlmostEqual(res1["threshold_used"], init_thresh)
        self.assertFalse(res1["drift_detected"])
        self.assertFalse(res1["reference_updated"])

        # Process batch 2 with drift detected
        batch2 = np.linspace(0.5, 1.5, 100)
        res2 = recalibrator.process_batch(
            batch_scores=batch2,
            batch_start="2024-01-08",
            drift_score=0.10,
            drift_limit=0.05,
        )
        self.assertTrue(res2["drift_detected"])
        # New threshold for subsequent batches should adapt
        self.assertGreater(res2["threshold_next_batch"], init_thresh)


if __name__ == "__main__":
    unittest.main()
