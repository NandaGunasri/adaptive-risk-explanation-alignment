import numpy as np

class PercentileCalibrator:
    """Maps raw scores to [0,1] using an empirical reference score distribution."""
    def __init__(self):
        self.reference_scores = None

    def fit(self, scores):
        scores = np.asarray(scores, dtype=float)
        self.reference_scores = np.sort(scores[np.isfinite(scores)])
        if len(self.reference_scores) == 0:
            raise ValueError("Cannot calibrate without finite reference scores.")
        return self

    def transform(self, scores):
        if self.reference_scores is None:
            raise RuntimeError("Call fit before transform.")
        scores = np.asarray(scores, dtype=float)
        ranks = np.searchsorted(self.reference_scores, scores, side="right")
        return ranks / max(1, len(self.reference_scores))

def late_fusion(*calibrated_score_arrays):
    if not calibrated_score_arrays:
        raise ValueError("At least one calibrated score array is required.")
    return np.mean(np.vstack(calibrated_score_arrays), axis=0)
