
import numpy as np
import pandas as pd


def population_shift_score(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> float:
    """Exploratory standardized mean shift across numeric features."""
    cols = [
        c for c in reference.columns
        if c in current.columns
        and pd.api.types.is_numeric_dtype(reference[c])
        and pd.api.types.is_numeric_dtype(current[c])
    ]

    if not cols or reference.empty or current.empty:
        return 0.0

    a = reference[cols].to_numpy(dtype=float)
    b = current[cols].to_numpy(dtype=float)

    std = np.nanstd(a, axis=0)
    valid = np.isfinite(std) & (std > 1e-8)

    if not valid.any():
        return 0.0

    mean_a = np.nanmean(a, axis=0)
    mean_b = np.nanmean(b, axis=0)

    shifts = np.abs(mean_b - mean_a) / np.where(
        std > 1e-8, std, np.nan
    )

    finite = shifts[np.isfinite(shifts)]
    return float(np.mean(finite)) if len(finite) else 0.0


def adaptive_reference_scores(
    history_scores,
    new_scores,
    max_history=5000,
):
    """Keep a bounded, chronological score reference."""
    history = np.asarray(history_scores, dtype=float)
    new = np.asarray(new_scores, dtype=float)

    merged = np.concatenate([history, new])
    merged = merged[np.isfinite(merged)]

    if len(merged) > max_history:
        merged = merged[-max_history:]

    return merged


def adaptive_risk_threshold(
    reference_fused_scores,
    quantile=0.98,
):
    """Calculate a threshold from the supplied reference scores."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")

    vals = np.asarray(reference_fused_scores, dtype=float)
    vals = vals[np.isfinite(vals)]

    if len(vals) == 0:
        raise ValueError("Reference scores are required.")

    return float(np.quantile(vals, quantile))


class DriftAwareRecalibrator:
    """
    Sequential score recalibration.

    Each batch is scored against the reference available BEFORE that
    batch. Only after scoring and alert assignment may the batch be
    added to the reference for future batches.
    """

    def __init__(
        self,
        quantile=0.98,
        max_history=5000,
        min_reference=100,
    ):
        self.quantile = quantile
        self.max_history = max_history
        self.min_reference = min_reference
        self.reference_scores = None
        self.log = []

    def fit(self, historical_scores):
        scores = np.asarray(historical_scores, dtype=float)
        scores = scores[np.isfinite(scores)]

        if len(scores) < self.min_reference:
            raise ValueError(
                f"Need at least {self.min_reference} historical scores."
            )

        self.reference_scores = scores[-self.max_history:].copy()
        return self

    @property
    def threshold(self) -> float:
        """Current adaptive threshold based on current reference scores."""
        if self.reference_scores is None:
            raise RuntimeError("Recalibrator is not fitted.")
        return adaptive_risk_threshold(self.reference_scores, self.quantile)

    def process_batch(
        self,
        batch_scores,
        batch_start,
        drift_score=None,
        drift_limit=0.5,
    ):
        if self.reference_scores is None:
            raise RuntimeError("Call fit() with historical scores first.")

        scores = np.asarray(batch_scores, dtype=float)
        valid = np.isfinite(scores)

        # Use the old reference before incorporating this batch.
        old_threshold = adaptive_risk_threshold(
            self.reference_scores, self.quantile
        )
        old_reference = self.reference_scores.copy()

        alerts = np.zeros(len(scores), dtype=int)
        alerts[valid] = (scores[valid] >= old_threshold).astype(int)

        drift_detected = (
            drift_score is not None
            and np.isfinite(drift_score)
            and drift_score >= drift_limit
        )

        # Update only AFTER current batch alerts are determined.
        # The batch can affect subsequent batches, never its own threshold.
        if drift_detected:
            self.reference_scores = adaptive_reference_scores(
                old_reference,
                scores[valid],
                self.max_history,
            )

        new_threshold = adaptive_risk_threshold(
            self.reference_scores, self.quantile
        )

        self.log.append({
            "batch_start": str(batch_start),
            "reference_size_before": len(old_reference),
            "drift_score": drift_score,
            "drift_detected": bool(drift_detected),
            "threshold_before": old_threshold,
            "threshold_after": new_threshold,
            "reference_updated": bool(drift_detected),
            "reference_size_after": len(self.reference_scores),
        })

        return {
            "alerts": alerts,
            "threshold_used": old_threshold,
            "threshold_next_batch": new_threshold,
            "drift_detected": bool(drift_detected),
            "reference_updated": bool(drift_detected),
        }

    def get_log(self):
        return pd.DataFrame(self.log)
