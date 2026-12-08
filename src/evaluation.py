"""
Comprehensive evaluation metrics for insider threat anomaly screening.

Metrics are for POST-HOC EVALUATION ONLY on verified ground truth.
Never use ground-truth labels during unsupervised detector fitting,
threshold calibration, or drift cutoff selection.
"""

from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


def evaluate_detection_performance(
    y_true: Union[np.ndarray, pd.Series],
    anomaly_scores: Union[np.ndarray, pd.Series],
    alert_threshold: Optional[float] = None,
    alert_flags: Optional[Union[np.ndarray, pd.Series]] = None,
) -> Dict[str, Union[float, int, None]]:
    """
    Calculate detection and alert-screening metrics.

    Parameters
    ----------
    y_true : binary array (0 = normal, 1 = malicious)
    anomaly_scores : continuous anomaly/risk scores
    alert_threshold : float cutoff for generating alerts from scores
    alert_flags : optional pre-computed binary flags (0 or 1)
    """
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(anomaly_scores, dtype=float)

    if alert_flags is not None:
        pred = np.asarray(alert_flags).astype(int)
    elif alert_threshold is not None:
        pred = (scores >= float(alert_threshold)).astype(int)
    else:
        raise ValueError("Must provide either alert_threshold or alert_flags.")

    # Basic counts
    n_total = len(y)
    n_positives = int(np.sum(y))
    n_negatives = int(n_total - n_positives)
    n_alerts = int(np.sum(pred))

    # Confusion matrix with explicit labels [0, 1]
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    precision = float(precision_score(y, pred, zero_division=0))
    recall = float(recall_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, zero_division=0))
    acc = float(accuracy_score(y, pred))
    fpr = float(fp / max(1, fp + tn))
    tnr = float(tn / max(1, tn + fp))
    tpr = float(tp / max(1, tp + fn))
    alert_rate = float(n_alerts / max(1, n_total))

    # Threshold-independent ranking metrics
    roc_auc = None
    pr_auc = None
    if n_positives > 0 and n_negatives > 0:
        try:
            roc_auc = float(roc_auc_score(y, scores))
        except Exception:
            roc_auc = None
        try:
            pr_auc = float(average_precision_score(y, scores))
        except Exception:
            pr_auc = None

    return {
        "rows": n_total,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "positive_ground_truth_count": n_positives,
        "negative_ground_truth_count": n_negatives,
        "alert_count": n_alerts,
        "alert_rate": alert_rate,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": acc,
        "false_positive_rate": fpr,
        "true_negative_rate": tnr,
        "true_positive_rate": tpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def precision_at_k(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    k: int = 100,
) -> float:
    """Compute precision within the top-k highest-scoring instances."""
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(anomaly_scores, dtype=float)
    if len(y) == 0:
        return 0.0
    top_indices = np.argsort(scores)[-min(k, len(scores)):]
    return float(np.mean(y[top_indices]))


def ranking_stability_jaccard(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    top_fraction: float = 0.05,
) -> float:
    """
    Compute Jaccard overlap between the top-k ranked instances of two score vectors.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    k = max(1, int(n * top_fraction))
    top_a = set(np.argsort(a[-n:])[-k:])
    top_b = set(np.argsort(b[-n:])[-k:])
    intersection = len(top_a & top_b)
    union = len(top_a | top_b)
    return float(intersection / max(1, union))
