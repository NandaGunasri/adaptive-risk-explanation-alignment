
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_user_day_data
from src.models import IsolationForestDetector
from src.drift import population_shift_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
INPUT = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"

QUANTILE = 0.98
BATCH_DAYS = 7
REFERENCE_DAYS = 56
DRIFT_LIMIT = 0.023748
MAX_HISTORY = 5000
RANDOM_STATE = 42


def percentile_scores(reference, scores):
    """Convert anomaly scores to empirical percentile ranks."""
    reference = np.asarray(reference, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    scores = np.asarray(scores, dtype=float)

    if len(reference) == 0:
        raise ValueError("Calibration reference is empty.")

    return (
        np.searchsorted(reference, scores, side="right")
        / len(reference)
    )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load and chronologically split the dataset.
    frame, feature_cols = load_user_day_data(str(INPUT))

    frame = frame.sort_values(
        ["date", "user_id"]
    ).reset_index(drop=True)

    unique_dates = np.sort(frame["date"].unique())
    cut = int(len(unique_dates) * 0.70)
    cut = max(1, min(cut, len(unique_dates) - 1))
    cutoff_date = unique_dates[cut]

    train = frame[frame["date"] < cutoff_date].copy()
    test = frame[frame["date"] >= cutoff_date].copy()

    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition.")

    train = train.sort_values(
        ["date", "user_id"]
    ).reset_index(drop=True)

    test = test.sort_values(
        ["date", "user_id"]
    ).reset_index(drop=True)

    frame.to_csv(
        RESULTS / "user_day_features.csv",
        index=False,
    )

    print("Dataset:", INPUT.name)
    print("Total rows:", len(frame))
    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Features:", len(feature_cols))
    print("Training ends:", train["date"].max())
    print("Testing starts:", test["date"].min())

    # 2. Fit preprocessing and the anomaly detector on training only.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train[feature_cols].to_numpy(dtype=float)
    )

    detector = IsolationForestDetector(
        random_state=RANDOM_STATE,
        n_estimators=200,
    ).fit(X_train)

    train_scores = np.asarray(
        detector.score(X_train), dtype=float
    )

    fixed_threshold = float(
        np.quantile(train_scores, QUANTILE)
    )

    # Keep dates alongside training features and anomaly scores.
    feature_history = train[["date", "user_id"]].copy()
    feature_history[feature_cols] = X_train

    score_history = train[["date"]].copy()
    score_history["raw_score"] = train_scores

    # The recalibration-only method uses a fixed percentile boundary.
    train_calibrated = percentile_scores(
        train_scores, train_scores
    )

    fixed_calibrated_threshold = float(
        np.quantile(train_calibrated, QUANTILE)
    )

    # Initialize the adaptive raw-score history using recent training scores.
    adaptive_raw_history = train_scores[-MAX_HISTORY:].copy()

    train_end = train["date"].max()
    initial_start = (
        train_end - pd.Timedelta(days=REFERENCE_DAYS - 1)
    )

    initial_score_mask = (
        (score_history["date"] >= initial_start)
        & (score_history["date"] <= train_end)
    )

    initial_score_reference = score_history.loc[
        initial_score_mask, "raw_score"
    ].to_numpy()

    if len(initial_score_reference) == 0:
        raise ValueError("Initial 56-day score reference is empty.")

    print("Initial reference start:", initial_start)
    print("Initial reference end:", train_end)
    print("Initial score-reference rows:", len(initial_score_reference))
    print("Provisional drift cutoff:", DRIFT_LIMIT)

    # 3. Divide the test period into consecutive seven-day date batches.
    test_dates = pd.Series(
        test["date"].drop_duplicates().sort_values()
    ).reset_index(drop=True)

    date_groups = [
        test_dates.iloc[i:i + BATCH_DAYS]
        for i in range(0, len(test_dates), BATCH_DAYS)
    ]

    scored_batches = []
    drift_logs = []

    # 4. Score each batch using historical data available before it begins.
    for batch_number, dates in enumerate(date_groups, start=1):
        batch = test[
            test["date"].isin(dates)
        ].copy()

        if batch.empty:
            continue

        batch_start = batch["date"].min()
        batch_end = batch["date"].max()

        # Select feature observations from the preceding 56 calendar days.
        reference_start = (
            batch_start - pd.Timedelta(days=REFERENCE_DAYS)
        )

        feature_mask = (
            (feature_history["date"] >= reference_start)
            & (feature_history["date"] < batch_start)
        )

        reference_features = feature_history.loc[
            feature_mask, feature_cols
        ]

        if reference_features.empty:
            raise ValueError(
                f"Feature reference is empty for batch {batch_number}."
            )

        # Select historical anomaly scores from the same 56-day window.
        score_mask = (
            (score_history["date"] >= reference_start)
            & (score_history["date"] < batch_start)
        )

        score_reference = score_history.loc[
            score_mask, "raw_score"
        ].to_numpy()

        if len(score_reference) == 0:
            raise ValueError(
                f"Score reference is empty for batch {batch_number}."
            )

        X_batch = scaler.transform(
            batch[feature_cols].to_numpy(dtype=float)
        )

        batch_features = pd.DataFrame(
            X_batch, columns=feature_cols
        )

        raw_scores = np.asarray(
            detector.score(X_batch), dtype=float
        )

        # Drift detection compares current features with prior features.
        drift_score = float(
            population_shift_score(
                reference_features[feature_cols].reset_index(drop=True),
                batch_features,
            )
        )

        drift_detected = bool(drift_score >= DRIFT_LIMIT)

        # Calibrate using only scores from the preceding 56 calendar days.
        recalibrated_scores = percentile_scores(
            score_reference, raw_scores
        )

        # Method 1: fixed training-period threshold.
        fixed_alerts = (
            raw_scores >= fixed_threshold
        ).astype(int)

        # Method 2: recalibrated scores with a fixed percentile boundary.
        recalibration_only_alerts = (
            recalibrated_scores >= fixed_calibrated_threshold
        ).astype(int)

        # Method 3: adaptive threshold based on prior raw scores.
        adaptive_threshold_used = float(
            np.quantile(adaptive_raw_history, QUANTILE)
        )

        adaptive_alerts = (
            raw_scores >= adaptive_threshold_used
        ).astype(int)

        # Method 4: recalibrated scores and an adaptive percentile boundary.
        calibrated_history = percentile_scores(
            score_reference, adaptive_raw_history
        )

        full_threshold_used = float(
            np.quantile(calibrated_history, QUANTILE)
        )

        full_alerts = (
            recalibrated_scores >= full_threshold_used
        ).astype(int)

        # Save this batch's results before updating any history.
        out = batch[["user_id", "date"]].copy()

        out["raw_anomaly_score"] = raw_scores
        out["recalibrated_score"] = recalibrated_scores
        out["drift_score"] = drift_score
        out["drift_detected"] = int(drift_detected)

        out["fixed_threshold"] = fixed_threshold
        out["fixed_alert"] = fixed_alerts

        out["recalibration_only_alert"] = (
            recalibration_only_alerts
        )

        out["adaptive_threshold_used"] = adaptive_threshold_used
        out["adaptive_threshold_alert"] = adaptive_alerts

        out["full_threshold_used"] = full_threshold_used
        out["full_proposed_alert"] = full_alerts

        out["batch_number"] = batch_number
        scored_batches.append(out)

        # Record reference details before updating history.
        score_reference_size = len(score_reference)
        feature_reference_size = len(reference_features)

        score_reference_threshold = float(
            np.quantile(score_reference, QUANTILE)
        )

        # Add current feature rows only after scoring.
        new_feature_history = batch[
            ["date", "user_id"]
        ].copy()

        new_feature_history[feature_cols] = X_batch

        feature_history = pd.concat(
            [feature_history, new_feature_history],
            ignore_index=True,
        )

        # Add current scores only after scoring.
        # The next batch will select its own preceding 56-day window.
        new_score_history = pd.DataFrame({
            "date": batch["date"].to_numpy(),
            "raw_score": raw_scores,
        })

        score_history = pd.concat(
            [score_history, new_score_history],
            ignore_index=True,
        )

        # Advance the adaptive raw-score history after every batch.
        adaptive_raw_history = np.concatenate(
            [adaptive_raw_history, raw_scores]
        )[-MAX_HISTORY:]

        drift_logs.append({
            "batch_number": batch_number,
            "batch_start": batch_start,
            "batch_end": batch_end,
            "rows": len(batch),
            "reference_start": reference_start,
            "reference_end": batch_start - pd.Timedelta(days=1),
            "reference_days": REFERENCE_DAYS,
            "rows_in_feature_reference": feature_reference_size,
            "rows_in_score_reference": score_reference_size,
            "drift_score": drift_score,
            "drift_limit": DRIFT_LIMIT,
            "drift_detected": drift_detected,
            "score_reference_threshold_before": score_reference_threshold,
            "score_reference_updated_after_batch": True,
            "adaptive_raw_threshold_used": adaptive_threshold_used,
            "full_calibrated_threshold_used": full_threshold_used,
        })

        if batch_number == 1 or drift_detected:
            print(
                f"Batch {batch_number}: "
                f"{batch_start.date()} to {batch_end.date()}, "
                f"drift={drift_score:.6f}, "
                f"detected={drift_detected}, "
                f"score_reference_rows={score_reference_size}"
            )

    if not scored_batches:
        raise ValueError("No test batches were processed.")

    # 5. Combine and save experiment results.
    scored = pd.concat(
        scored_batches, ignore_index=True
    )

    drift_log = pd.DataFrame(drift_logs)

    scored.to_csv(
        RESULTS / "anomaly_scores.csv",
        index=False,
    )

    drift_log.to_csv(
        RESULTS / "drift_and_recalibration_log.csv",
        index=False,
    )

    # 6. Compare alert rates.
    # Ground-truth labels are unavailable; these are not accuracy metrics.
    methods = {
        "fixed_baseline": "fixed_alert",
        "recalibration_only": "recalibration_only_alert",
        "adaptive_threshold": "adaptive_threshold_alert",
        "full_proposed": "full_proposed_alert",
    }

    comparison = []

    for method, column in methods.items():
        alerts = scored[column].to_numpy(dtype=int)

        comparison.append({
            "method": method,
            "rows": len(scored),
            "alert_count": int(alerts.sum()),
            "alert_rate": float(alerts.mean()),
            "ground_truth_labels_available": False,
            "precision": None,
            "recall": None,
            "f1": None,
        })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        RESULTS / "baseline_comparison.csv",
        index=False,
    )

    # 7. Save ranking information.
    ranks = scored[
        [
            "date",
            "user_id",
            "raw_anomaly_score",
            "recalibrated_score",
        ]
    ].copy()

    ranks["raw_rank"] = ranks[
        "raw_anomaly_score"
    ].rank(ascending=False, method="average")

    ranks["recalibrated_rank"] = ranks[
        "recalibrated_score"
    ].rank(ascending=False, method="average")

    ranks.to_csv(
        RESULTS / "ranking_stability.csv",
        index=False,
    )

    # 8. Save a reproducible experiment summary.
    summary = {
        "dataset": INPUT.name,
        "dataset_type": (
            "CERT R4.2-derived feature matrix; "
            "no ground-truth labels found"
        ),
        "rows_total": len(frame),
        "users": int(frame["user_id"].nunique()),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_end_date": str(train["date"].max()),
        "test_start_date": str(test["date"].min()),
        "feature_count": len(feature_cols),
        "model": "IsolationForest",
        "quantile": QUANTILE,
        "batch_days": BATCH_DAYS,
        "reference_days": REFERENCE_DAYS,
        "provisional_drift_limit": DRIFT_LIMIT,
        "drift_batches_detected": int(
            drift_log["drift_detected"].sum()
        ),
        "test_batches_processed": len(drift_log),
        "fixed_threshold": fixed_threshold,
        "score_reference_policy": (
            "Previous 56 calendar days; updated after every batch"
        ),
        "methods": comparison,
        "limitations": [
            "No ground-truth labels were found in the inspected dataset.",
            "Alert rates are not precision, recall, F1, or accuracy.",
            "The drift cutoff is provisional and requires sensitivity analysis.",
            "The drift score is an exploratory feature mean-shift measure.",
            "Feature and score references use preceding calendar days only.",
            "Current-batch observations are added to history only after scoring.",
            "Derived rolling features require provenance checks for temporal leakage.",
            "This stage uses Isolation Forest only, not the full AE+IF system.",
            "SHAP explanations and the REA score are not implemented yet.",
            "The four alerting methods need further methodological validation.",
        ],
    }

    with open(
        RESULTS / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            default=str,
        )

    print("\nEXPERIMENT SUMMARY")
    print(json.dumps(summary, indent=2, default=str))

    print("\nComparison table:")
    print(comparison_df.to_string(index=False))

    print("\nSaved outputs to:", RESULTS)


if __name__ == "__main__":
    main()