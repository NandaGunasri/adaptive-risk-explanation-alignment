
"""
SHAP explanations for Isolation Forest anomaly screening.

This module explains the Isolation Forest model's decision function.
It does not calculate the REA score yet.
"""

import numpy as np
import pandas as pd
import shap


def explain_isolation_forest(
    model,
    background_data,
    samples_to_explain,
    feature_names,
    max_background=100,
):
    """
    Explain Isolation Forest scores using SHAP.

    Parameters
    ----------
    model:
        Fitted IsolationForestDetector from src.models.

    background_data:
        Scaled training features as a NumPy array.

    samples_to_explain:
        Scaled samples to explain as a NumPy array.

    feature_names:
        Names of the model input features.

    max_background:
        Maximum training samples used as SHAP background data.

    Returns
    -------
    explanation_table:
        Long-format table of SHAP feature contributions.

    Important
    ---------
    Contributions explain the model output selected below.
    They are not proof that a user's behavior is malicious.
    """

    background_data = np.asarray(
        background_data, dtype=float
    )
    samples_to_explain = np.asarray(
        samples_to_explain, dtype=float
    )

    if background_data.ndim != 2:
        raise ValueError("Background data must be two-dimensional.")

    if samples_to_explain.ndim != 2:
        raise ValueError("Samples to explain must be two-dimensional.")

    if background_data.shape[1] != samples_to_explain.shape[1]:
        raise ValueError(
            "Background and explanation data must have "
            "the same number of features."
        )

    if background_data.shape[1] != len(feature_names):
        raise ValueError(
            "Feature-name count does not match the model input."
        )

    if len(background_data) == 0 or len(samples_to_explain) == 0:
        raise ValueError("Background and explanation data cannot be empty.")

    rng = np.random.default_rng(42)

    background_size = min(
        max_background, len(background_data)
    )

    background_indices = rng.choice(
        len(background_data),
        size=background_size,
        replace=False,
    )

    background = background_data[background_indices]

    # Isolation Forest's decision_function returns higher values
    # for more normal observations. Negating it gives an anomaly
    # direction: larger values indicate more anomalous observations.
    def anomaly_function(values):
        values = np.asarray(values, dtype=float)
        return -np.asarray(model.model.decision_function(values))

    explainer = shap.KernelExplainer(
        anomaly_function,
        background,
    )

    shap_values = explainer.shap_values(
        samples_to_explain,
        nsamples="auto",
    )

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]

    if shap_values.shape != samples_to_explain.shape:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    anomaly_scores = anomaly_function(samples_to_explain)

    rows = []

    for sample_index in range(len(samples_to_explain)):
        for feature_index, feature_name in enumerate(feature_names):
            rows.append({
                "sample_index": sample_index,
                "feature": feature_name,
                "feature_value_scaled": float(
                    samples_to_explain[
                        sample_index, feature_index
                    ]
                ),
                "shap_value": float(
                    shap_values[sample_index, feature_index]
                ),
                "absolute_shap_value": float(
                    abs(shap_values[sample_index, feature_index])
                ),
                "anomaly_score": float(
                    anomaly_scores[sample_index]
                ),
            })

    return pd.DataFrame(rows)
