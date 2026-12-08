
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_user_day_data
from src.models import IsolationForestDetector
from src.explainability import explain_isolation_forest


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"
RESULTS = ROOT / "experiments" / "results"

RANDOM_STATE = 42
N_ESTIMATORS = 200
MAX_BACKGROUND = 20
MAX_EXPLANATIONS = 50


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    frame, feature_cols = load_user_day_data(str(DATA_PATH))

    frame = frame.sort_values(
        ["date", "user_id"]
    ).reset_index(drop=True)

    # Reproduce the same chronological split as the main experiment.
    unique_dates = np.sort(frame["date"].unique())
    cut = int(len(unique_dates) * 0.70)
    cut = max(1, min(cut, len(unique_dates) - 1))
    cutoff_date = unique_dates[cut]

    train = frame[frame["date"] < cutoff_date].copy()
    test = frame[frame["date"] >= cutoff_date].copy()

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train[feature_cols].to_numpy(dtype=float)
    )
    X_test = scaler.transform(
        test[feature_cols].to_numpy(dtype=float)
    )

    # Fit the same type of detector on training data only.
    detector = IsolationForestDetector(
        random_state=RANDOM_STATE,
        n_estimators=N_ESTIMATORS,
    ).fit(X_train)

    # Select high-scoring test records using the fitted model.
    test_scores = detector.score(X_test)

    number_to_explain = min(
        MAX_EXPLANATIONS, len(X_test)
    )

    selected_indices = np.argsort(test_scores)[
        -number_to_explain:
    ][::-1]

    X_selected = X_test[selected_indices]

    metadata = test.iloc[selected_indices][
        ["user_id", "date"]
    ].reset_index(drop=True)

    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Features:", len(feature_cols))
    print("Selected test records:", len(X_selected))
    print("Calculating SHAP values...")

    # Use a small, deterministic background sample from training data.
    rng = np.random.default_rng(RANDOM_STATE)
    background_size = min(
        MAX_BACKGROUND, len(X_train)
    )
    background_indices = rng.choice(
        len(X_train),
        size=background_size,
        replace=False,
    )
    background = X_train[background_indices]

    explanations = explain_isolation_forest(
        model=detector,
        background_data=background,
        samples_to_explain=X_selected,
        feature_names=feature_cols,
        max_background=MAX_BACKGROUND,
    )

    # Map each explanation back to its test record.
    explanations["user_id"] = explanations[
        "sample_index"
    ].map(metadata["user_id"])

    explanations["date"] = explanations[
        "sample_index"
    ].map(metadata["date"])

    output_path = RESULTS / "shap_explanations.csv"
    explanations.to_csv(output_path, index=False)

    importance = (
        explanations.groupby("feature")["absolute_shap_value"]
        .mean()
        .sort_values(ascending=False)
        .rename("mean_absolute_shap")
        .reset_index()
    )

    importance_path = RESULTS / "shap_feature_importance.csv"
    importance.to_csv(importance_path, index=False)

    print("\nTop 10 features by mean absolute SHAP value:")
    print(importance.head(10).to_string(index=False))

    print("\nSaved SHAP explanations to:", output_path)
    print("Saved feature importance to:", importance_path)
    print(
        "\nNote: These explanations come from a model fitted "
        "on training data only. They do not establish that "
        "an observation is malicious."
    )


if __name__ == "__main__":
    main()
