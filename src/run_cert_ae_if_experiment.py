
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_user_day_data
from src.models import AutoencoderDetector, IsolationForestDetector
from src.calibration import PercentileCalibrator, late_fusion


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"
RESULTS = ROOT / "experiments" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_FRACTION = 0.70
ALERT_QUANTILE = 0.98


def main():
    # Load the existing processed dataset.
    frame, feature_cols = load_user_day_data(str(DATA_PATH))

    # Split by unique dates to prevent the same date entering both sets.
    unique_dates = frame["date"].drop_duplicates().sort_values().to_numpy()
    split_index = int(len(unique_dates) * TRAIN_FRACTION)

    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError("Invalid chronological split.")

    split_date = pd.Timestamp(unique_dates[split_index])

    train = frame[frame["date"] < split_date].copy()
    test = frame[frame["date"] >= split_date].copy()

    if train.empty or test.empty:
        raise ValueError("Training or testing partition is empty.")

    if train["date"].max() >= test["date"].min():
        raise ValueError("Training and testing dates overlap.")

    X_train = train[feature_cols].to_numpy(dtype=np.float32)
    X_test = test[feature_cols].to_numpy(dtype=np.float32)

    print("\n=== DATA SPLIT ===")
    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")
    print(f"Features:      {len(feature_cols)}")
    print(f"Training end:  {train['date'].max()}")
    print(f"Testing start: {test['date'].min()}")

    # Isolation Forest with training-only preprocessing.
    print("\nFitting Isolation Forest...")
    if_scaler = StandardScaler()
    X_train_if = if_scaler.fit_transform(X_train)
    X_test_if = if_scaler.transform(X_test)

    if_model = IsolationForestDetector(
        n_estimators=200,
        random_state=SEED
    ).fit(X_train_if)

    if_train_scores = if_model.score(X_train_if)
    if_test_scores = if_model.score(X_test_if)

    # Autoencoder with its own training-fitted scaler.
    print("\nFitting Autoencoder (10 epochs)...")
    ae_model = AutoencoderDetector(
        epochs=10,
        batch_size=512,
        random_state=SEED
    ).fit(X_train)

    ae_train_scores = ae_model.score(X_train)
    ae_test_scores = ae_model.score(X_test)

    # Calibrate using training scores only.
    if_calibrator = PercentileCalibrator().fit(if_train_scores)
    ae_calibrator = PercentileCalibrator().fit(ae_train_scores)

    if_train_cal = if_calibrator.transform(if_train_scores)
    if_test_cal = if_calibrator.transform(if_test_scores)

    ae_train_cal = ae_calibrator.transform(ae_train_scores)
    ae_test_cal = ae_calibrator.transform(ae_test_scores)

    # Combined score is the mean of the calibrated model scores.
    combined_train = late_fusion(if_train_cal, ae_train_cal)
    combined_test = late_fusion(if_test_cal, ae_test_cal)

    # Derive a separate threshold for each approach from training only.
    thresholds = {
        "isolation_forest": float(
            np.quantile(if_train_cal, ALERT_QUANTILE)
        ),
        "autoencoder": float(
            np.quantile(ae_train_cal, ALERT_QUANTILE)
        ),
        "combined": float(
            np.quantile(combined_train, ALERT_QUANTILE)
        ),
    }

    # Apply each training-derived threshold to training and test scores.
    train_alerts = {
        "isolation_forest": if_train_cal >= thresholds["isolation_forest"],
        "autoencoder": ae_train_cal >= thresholds["autoencoder"],
        "combined": combined_train >= thresholds["combined"],
    }

    test_alerts = {
        "isolation_forest": if_test_cal >= thresholds["isolation_forest"],
        "autoencoder": ae_test_cal >= thresholds["autoencoder"],
        "combined": combined_test >= thresholds["combined"],
    }

    # Save test scores and each model's alert decision.
    output = test[["user_id", "date"]].copy()
    output["if_score"] = if_test_scores
    output["if_calibrated"] = if_test_cal
    output["if_threshold"] = thresholds["isolation_forest"]
    output["if_alert"] = test_alerts["isolation_forest"]

    output["ae_score"] = ae_test_scores
    output["ae_calibrated"] = ae_test_cal
    output["ae_threshold"] = thresholds["autoencoder"]
    output["ae_alert"] = test_alerts["autoencoder"]

    output["combined_score"] = combined_test
    output["combined_threshold"] = thresholds["combined"]
    output["combined_alert"] = test_alerts["combined"]

    scores_path = RESULTS / "ae_if_fair_anomaly_scores.csv"
    output.to_csv(scores_path, index=False)

    # Create a comparable alert-rate table.
    model_names = {
        "isolation_forest": "Isolation Forest",
        "autoencoder": "Autoencoder",
        "combined": "Combined model",
    }

    comparison_rows = []

    for key, name in model_names.items():
        train_count = int(np.sum(train_alerts[key]))
        test_count = int(np.sum(test_alerts[key]))

        comparison_rows.append({
            "model": name,
            "training_threshold": thresholds[key],
            "training_alert_count": train_count,
            "training_alert_rate_pct": 100 * train_count / len(train),
            "test_alert_count": test_count,
            "test_alert_rate_pct": 100 * test_count / len(test),
            "threshold_quantile": ALERT_QUANTILE,
        })

    comparison = pd.DataFrame(comparison_rows)
    comparison_path = RESULTS / "ae_if_fair_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    # Save experiment settings and limitations.
    summary = {
        "dataset": DATA_PATH.name,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_count": int(len(feature_cols)),
        "features": feature_cols,
        "train_end": str(train["date"].max()),
        "test_start": str(test["date"].min()),
        "split_by_unique_dates": True,
        "autoencoder_epochs": 10,
        "autoencoder_batch_size": 512,
        "random_seed": SEED,
        "alert_quantile": ALERT_QUANTILE,
        "training_derived_thresholds": thresholds,
        "models": list(model_names.values()),
        "ground_truth_available_in_feature_matrix": False,
        "interpretation": (
            "Thresholds are derived from training scores only. "
            "Alert rates describe flagged records, not detection accuracy. "
            "Ground-truth evaluation is needed to estimate precision, "
            "recall, and F1."
        ),
    }

    summary_path = RESULTS / "ae_if_fair_experiment_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== FAIR ALERT-RATE COMPARISON ===")
    print(comparison.to_string(index=False, formatters={
        "training_threshold": "{:.6f}".format,
        "training_alert_rate_pct": "{:.3f}".format,
        "test_alert_rate_pct": "{:.3f}".format,
    }))

    print("\nNew files saved:")
    print(scores_path)
    print(comparison_path)
    print(summary_path)
    print("\nExisting experiment result files were not overwritten.")


if __name__ == "__main__":
    main()
