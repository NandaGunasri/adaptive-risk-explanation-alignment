"""
Unit tests for anomaly detection models, calibration, and fusion.
"""

import unittest
import numpy as np

from src.models import IsolationForestDetector, AutoencoderDetector
from src.calibration import PercentileCalibrator, late_fusion


class TestModelsAndCalibration(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        # 200 normal samples, 5 anomalous outliers
        self.X_train = np.random.normal(loc=0.0, scale=1.0, size=(200, 4))
        self.X_test_normal = np.random.normal(loc=0.0, scale=1.0, size=(20, 4))
        self.X_test_anomalous = np.random.normal(loc=10.0, scale=1.0, size=(5, 4))
        self.X_test = np.vstack([self.X_test_normal, self.X_test_anomalous])

    def test_isolation_forest_direction(self):
        detector = IsolationForestDetector(random_state=42, n_estimators=50)
        detector.fit(self.X_train)
        scores = detector.score(self.X_test)
        
        # Verify score direction: anomalies should have higher scores than normal
        normal_scores = scores[:20]
        anomaly_scores = scores[20:]
        self.assertGreater(np.mean(anomaly_scores), np.mean(normal_scores))

    def test_autoencoder_direction(self):
        detector = AutoencoderDetector(epochs=5, batch_size=32, random_state=42)
        detector.fit(self.X_train)
        scores = detector.score(self.X_test)
        
        # Verify score direction: anomalies should yield higher reconstruction error
        normal_scores = scores[:20]
        anomaly_scores = scores[20:]
        self.assertGreater(np.mean(anomaly_scores), np.mean(normal_scores))

    def test_percentile_calibration_bounds(self):
        calibrator = PercentileCalibrator()
        ref_scores = np.linspace(0.0, 10.0, 100)
        calibrator.fit(ref_scores)

        test_scores = np.array([-5.0, 2.5, 5.0, 10.0, 25.0])
        calibrated = calibrator.transform(test_scores)

        # All calibrated values must be in [0, 1]
        self.assertTrue((calibrated >= 0.0).all())
        self.assertTrue((calibrated <= 1.0).all())
        # Monotonicity check
        self.assertTrue(np.all(np.diff(calibrated) >= 0))

    def test_late_fusion(self):
        c1 = np.array([0.2, 0.8, 0.5])
        c2 = np.array([0.4, 0.6, 0.5])
        fused = late_fusion(c1, c2)
        expected = np.array([0.3, 0.7, 0.5])
        np.testing.assert_allclose(fused, expected)


if __name__ == "__main__":
    unittest.main()
