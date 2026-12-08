"""
Risk-Explanation Alignment (REA) Metric and Diagnostics.

REA evaluates whether the features identified as influential by an
explainability method (e.g. SHAP) correspond to genuine, risk-consistent
behavioral extremities in the observed instance.

NOTE ON RESEARCH STATUS:
REA is a proposed experimental research construct, not an established
standardized benchmark metric. It measures explanation consistency
with behavioral deviation, NOT detection accuracy or malicious intent.
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd


def compute_directional_alignment(
    feature_contributions: np.ndarray,
    feature_values_scaled: np.ndarray,
    top_k: int = 3,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Compute directional alignment between feature attributions and scaled deviations.

    For risk anomaly screening, positive attributions (pushing toward anomaly)
    are expected to align with positive behavioral surges (e.g., elevated activity).

    Returns
    -------
    np.ndarray: Array of shape (n_samples,) with alignment in [0, 1].
    """
    contrib = np.asarray(feature_contributions, dtype=float)
    values = np.asarray(feature_values_scaled, dtype=float)

    if contrib.shape != values.shape:
        raise ValueError(f"Shape mismatch: {contrib.shape} vs {values.shape}")

    n_samples, n_features = contrib.shape
    k = min(top_k, n_features)
    scores = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        c_i = contrib[i]
        v_i = values[i]

        # Top-k features by absolute contribution
        top_idx = np.argsort(np.abs(c_i))[-k:]
        selected_c = c_i[top_idx]
        selected_v = v_i[top_idx]

        abs_c = np.abs(selected_c)
        total_mass = np.sum(abs_c)
        if total_mass < epsilon:
            scores[i] = 0.5  # Neutral when no attribution
            continue

        weights = abs_c / total_mass
        # Concordance: 1 if signs agree (both positive or both negative), 0 otherwise
        # For anomalies, positive contribution with positive deviation gives 1.0
        concordance = np.where(
            (selected_c > 0) & (selected_v > 0),
            1.0,
            np.where(
                (selected_c < 0) & (selected_v <= 0),
                1.0,
                0.0
            )
        )
        scores[i] = np.sum(weights * concordance)

    return scores


def rea_row_scores(
    feature_contributions: np.ndarray,
    feature_values_scaled: np.ndarray,
    top_k: int = 3,
    tau: float = 1.0,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Calculate continuous Risk-Explanation Alignment (REA) score for each row.

    Unlike the legacy thresholded step-function (which saturated at 1.0),
    this formulation computes a continuous, bounded alignment in [0, 1] by weighting:
    1. Proportional attribution mass of top-k features.
    2. Continuous extremity: E(v) = 1 - exp(-|v| / tau), where tau controls saturation scale.
    3. Directional concordance between attribution sign and value sign.

    Parameters
    ----------
    feature_contributions : np.ndarray
        2D array of SHAP attributions (n_samples, n_features).
    feature_values_scaled : np.ndarray
        2D array of standardized feature values (n_samples, n_features).
    top_k : int
        Number of top features to evaluate.
    tau : float
        Extremity temperature scaling factor (default 1.0).
    epsilon : float
        Numerical stability threshold.

    Returns
    -------
    np.ndarray: Alignment scores in [0, 1] for each instance.
    """
    contrib = np.asarray(feature_contributions, dtype=float)
    values = np.asarray(feature_values_scaled, dtype=float)

    if contrib.ndim != 2 or values.ndim != 2:
        raise ValueError("Inputs must be 2D arrays.")
    if contrib.shape != values.shape:
        raise ValueError(f"Shape mismatch: {contrib.shape} vs {values.shape}")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    n_samples, n_features = contrib.shape
    k = min(top_k, n_features)
    scores = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        c_i = contrib[i]
        v_i = values[i]

        top_idx = np.argsort(np.abs(c_i))[-k:]
        sel_c = c_i[top_idx]
        sel_v = v_i[top_idx]

        abs_c = np.abs(sel_c)
        total_mass = np.sum(abs_c)
        if total_mass < epsilon:
            scores[i] = 0.5
            continue

        weights = abs_c / total_mass
        # Continuous feature extremity in [0, 1]
        extremity = 1.0 - np.exp(-np.abs(sel_v) / max(1e-4, tau))

        # Directional agreement
        # Positive attribution aligns with positive extremity;
        # Negative attribution aligns with normality or negative deviation.
        concordance = np.where(
            sel_c >= 0,
            extremity * np.where(sel_v >= 0, 1.0, 0.2),  # Penalize positive attribution on negative values
            (1.0 - extremity)
        )

        scores[i] = float(np.clip(np.sum(weights * concordance), 0.0, 1.0))

    return scores


def evaluate_rea_diagnostics(
    feature_contributions: np.ndarray,
    feature_values_scaled: np.ndarray,
    risk_scores: np.ndarray,
    top_k_list: Tuple[int, ...] = (1, 3, 5),
    tau_list: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    n_shuffles: int = 25,
    random_seed: int = 42,
) -> Dict[str, Union[pd.DataFrame, float]]:
    """
    Run diagnostic sensitivity analysis, risk-tier breakdown, and shuffled control.

    Returns
    -------
    dict containing:
        - 'sensitivity_summary': DataFrame across top_k and tau
        - 'risk_tier_summary': DataFrame breakdown across Low, Medium, High risk tiers
        - 'control_comparison': DataFrame comparing genuine vs shuffled attribution REA
    """
    rng = np.random.default_rng(random_seed)
    contrib = np.asarray(feature_contributions, dtype=float)
    values = np.asarray(feature_values_scaled, dtype=float)
    risks = np.asarray(risk_scores, dtype=float)

    # 1. Sensitivity grid
    records = []
    for k in top_k_list:
        for tau in tau_list:
            s = rea_row_scores(contrib, values, top_k=k, tau=tau)
            records.append({
                "top_k": k,
                "tau": tau,
                "mean_rea": float(np.mean(s)),
                "std_rea": float(np.std(s)),
                "median_rea": float(np.median(s)),
                "min_rea": float(np.min(s)),
                "max_rea": float(np.max(s)),
            })
    sens_df = pd.DataFrame(records)

    # 2. Risk tier breakdown at baseline (top_k=3, tau=1.0)
    base_scores = rea_row_scores(contrib, values, top_k=3, tau=1.0)
    # Define risk tiers using risk quantiles
    q_low, q_high = np.quantile(risks, [0.33, 0.67])
    tiers = np.where(risks >= q_high, "High Risk", np.where(risks <= q_low, "Low Risk", "Medium Risk"))

    tier_records = []
    for tier in ["Low Risk", "Medium Risk", "High Risk"]:
        mask = (tiers == tier)
        if np.any(mask):
            tier_scores = base_scores[mask]
            tier_records.append({
                "risk_tier": tier,
                "sample_count": int(np.sum(mask)),
                "mean_rea": float(np.mean(tier_scores)),
                "std_rea": float(np.std(tier_scores)),
                "median_rea": float(np.median(tier_scores)),
            })
    tier_df = pd.DataFrame(tier_records)

    # 3. Shuffled attribution control baseline
    shuffled_means = []
    for _ in range(n_shuffles):
        # Permute columns independently per row
        shuffled_c = np.array([rng.permutation(row) for row in contrib])
        shuff_scores = rea_row_scores(shuffled_c, values, top_k=3, tau=1.0)
        shuffled_means.append(float(np.mean(shuff_scores)))

    control_df = pd.DataFrame([
        {
            "condition": "Genuine Model SHAP Attributions",
            "mean_rea": float(np.mean(base_scores)),
            "std_rea": float(np.std(base_scores)),
        },
        {
            "condition": "Shuffled Attribution Control Baseline",
            "mean_rea": float(np.mean(shuffled_means)),
            "std_rea": float(np.std(shuffled_means)),
        }
    ])

    return {
        "sensitivity_summary": sens_df,
        "risk_tier_summary": tier_df,
        "control_comparison": control_df,
    }
