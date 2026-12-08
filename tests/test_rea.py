"""
Unit tests for Risk-Explanation Alignment (REA) and evaluation metrics.
"""

import unittest
import numpy as np

from src.rea import (
    rea_row_scores,
    compute_directional_alignment,
    evaluate_rea_diagnostics,
)
from src.evaluation import evaluate_detection_performance, precision_at_k, ranking_stability_jaccard


class TestREAAndEvaluation(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        # Synthetic attributions and scaled values
        self.contrib = np.array([
            [0.8, 0.2, 0.0],
            [0.1, 0.7, 0.2],
            [0.0, 0.0, 0.0],  # zero attribution edge case
        ])
        self.values = np.array([
            [3.0, 0.5, 0.1],  # strong positive alignment
            [-2.0, 0.1, 0.0], # misaligned: positive attribution on negative value
            [0.0, 0.0, 0.0],
        ])

    def test_rea_bounds_and_properties(self):
        scores = rea_row_scores(self.contrib, self.values, top_k=2)
        self.assertEqual(len(scores), 3)
        # All scores must be strictly bounded in [0, 1]
        self.assertTrue((scores >= 0.0).all())
        self.assertTrue((scores <= 1.0).all())
        # Well-aligned instance should score higher than misaligned instance
        self.assertGreater(scores[0], scores[1])

    def test_directional_alignment(self):
        dir_scores = compute_directional_alignment(self.contrib, self.values, top_k=2)
        self.assertTrue((dir_scores >= 0.0).all())
        self.assertTrue((dir_scores <= 1.0).all())
        self.assertEqual(dir_scores[0], 1.0)  # perfectly aligned

    def test_shuffled_attribution_control_drops_score(self):
        n_samples = 40
        # Create aligned data
        c = np.abs(np.random.normal(0, 1, (n_samples, 6)))
        v = c + np.random.normal(0, 0.2, (n_samples, 6))
        risks = np.random.uniform(0.5, 1.0, n_samples)

        diag = evaluate_rea_diagnostics(c, v, risks, top_k_list=(2,), tau_list=(1.0,), n_shuffles=20)
        ctrl = diag["control_comparison"]
        genuine_mean = ctrl.loc[ctrl["condition"] == "Genuine Model SHAP Attributions", "mean_rea"].values[0]
        shuffled_mean = ctrl.loc[ctrl["condition"] == "Shuffled Attribution Control Baseline", "mean_rea"].values[0]
        # Shuffled baseline must have substantially lower alignment than genuine attributions
        self.assertGreater(genuine_mean, shuffled_mean)

    def test_evaluation_metrics_precision_recall(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        scores = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.85, 0.15, 0.4])
        # Threshold at 0.5 yields perfect detection for this toy example
        metrics = evaluate_detection_performance(y_true, scores, alert_threshold=0.5)
        self.assertEqual(metrics["true_positives"], 3)
        self.assertEqual(metrics["false_positives"], 0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)

    def test_precision_at_k(self):
        y_true = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        p_at_2 = precision_at_k(y_true, scores, k=2)
        self.assertEqual(p_at_2, 1.0)


if __name__ == "__main__":
    unittest.main()
