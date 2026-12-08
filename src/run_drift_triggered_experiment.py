import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_user_day_data
from src.models import IsolationForestDetector
from src.drift import population_shift_score
from src.ground_truth import attach_ground_truth_labels
from src.evaluation import evaluate_detection_performance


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
    reference = np.asarray(reference, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    scores = np.asarray(scores, dtype=float)

    if len(reference) == 0:
        raise ValueError("Calibration reference is empty.")

    return np.searchsorted(reference, scores, side="right") / len(reference)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    frame, feature_cols = load_user_day_data(str(INPUT))
    frame = frame.sort_values(["date", "user_id"]).reset_index(drop=True)

    dates = np.sort(frame["date"].unique())
    cut = int(len(dates) * 0.70)
    cut = max(1, min(cut, len(dates) - 1))
    cutoff_date = dates[cut]

    train = frame[frame["date"] < cutoff_date].copy()
    test = frame[frame["date"] >= cutoff_date].copy()

    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition.")

    train = train.sort_values(["date", "user_id"]).reset_index(drop=True)
    test = test.sort_values(["date", "user_id"]).reset_index(drop=True)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test[feature_cols].to_numpy(dtype=float))

    detector = IsolationForestDetector(
        random_state=RANDOM_STATE,
        n_estimators=200,
    ).fit(X_train)

    train_scores = detector.score(X_train)
    test = test.copy()
    test["raw_score"] = detector.score(X_test)

    fixed_threshold = float(np.quantile(train_scores, QUANTILE))
    adaptive_history = train_scores[-MAX_HISTORY:].copy()

    feature_history = train[["date"]].copy()
    feature_history[feature_cols] = X_train

    score_history = pd.DataFrame({
        "date": train["date"].to_numpy(),
        "score": train_scores,
    })

    test_dates = pd.Series(test["date"].drop_duplicates().sort_values())
    batches = [
        test_dates.iloc[i:i + BATCH_DAYS]
        for i in range(0, len(test_dates), BATCH_DAYS)
    ]

    outputs = []
    logs = []

    for batch_number, date_group in enumerate(batches, start=1):
        batch_dates = date_group.to_numpy()
        batch = test[test["date"].isin(batch_dates)].copy()
        batch_start = batch["date"].min()

        ref_start = batch_start - pd.Timedelta(days=REFERENCE_DAYS)
        feature_ref = feature_history[
            (feature_history["date"] >= ref_start)
            & (feature_history["date"] < batch_start)
        ]
        score_ref = score_history.loc[
            (score_history["date"] >= ref_start)
            & (score_history["date"] < batch_start),
            "score",
        ].to_numpy()

        if feature_ref.empty or len(score_ref) == 0:
            raise ValueError(f"Empty reference for batch {batch_number}")

        X_batch = batch[feature_cols].to_numpy(dtype=float)
        batch_features = pd.DataFrame(X_batch, columns=feature_cols)

        drift_score = population_shift_score(
            feature_ref[feature_cols].reset_index(drop=True),
            batch_features,
        )
        drift_detected = bool(drift_score >= DRIFT_LIMIT)

        raw_scores = batch["raw_score"].to_numpy(dtype=float)
        calibrated = percentile_scores(score_ref, raw_scores)

        # Method A: fixed training threshold.
        fixed_alert = (raw_scores >= fixed_threshold).astype(int)

        # Method B: continuously adaptive raw-score threshold.
        continuous_threshold = float(np.quantile(adaptive_history, QUANTILE))
        continuous_alert = (raw_scores >= continuous_threshold).astype(int)

        # Method C: drift-triggered raw-score threshold.
        # Before drift: fixed training threshold.
        # During detected drift: use the prior adaptive history threshold.
        triggered_threshold = (
            continuous_threshold if drift_detected else fixed_threshold
        )
        triggered_alert = (raw_scores >= triggered_threshold).astype(int)

        out = batch[["user_id", "date", "raw_score"]].copy()
        out["drift_score"] = drift_score
        out["drift_detected"] = int(drift_detected)
        out["fixed_alert"] = fixed_alert
        out["continuous_threshold"] = continuous_threshold
        out["continuous_alert"] = continuous_alert
        out["triggered_threshold"] = triggered_threshold
        out["drift_triggered_alert"] = triggered_alert
        outputs.append(out)

        logs.append({
            "batch_number": batch_number,
            "batch_start": batch["date"].min(),
            "batch_end": batch["date"].max(),
            "rows": len(batch),
            "reference_start": ref_start,
            "reference_end": batch_start - pd.Timedelta(days=1),
            "reference_rows": len(score_ref),
            "drift_score": drift_score,
            "drift_limit": DRIFT_LIMIT,
            "drift_detected": drift_detected,
            "fixed_threshold": fixed_threshold,
            "continuous_threshold": continuous_threshold,
            "triggered_threshold": triggered_threshold,
            "adaptive_history_size_before": len(adaptive_history),
        })

        # Update histories only after current batch decisions are made.
        new_features = batch[["date"]].copy()
        new_features[feature_cols] = X_batch
        feature_history = pd.concat([feature_history, new_features], ignore_index=True)

        new_scores = pd.DataFrame({
            "date": batch["date"].to_numpy(),
            "score": raw_scores,
        })
        score_history = pd.concat([score_history, new_scores], ignore_index=True)

        # Continuous history updates each batch; the trigger only affects
        # which threshold is selected for alerting in the current batch.
        adaptive_history = np.concatenate([adaptive_history, raw_scores])[-MAX_HISTORY:]

    scored = pd.concat(outputs, ignore_index=True)
    log_df = pd.DataFrame(logs)

    # Attach verified post-hoc ground-truth labels for evaluation
    scored_with_gt = attach_ground_truth_labels(scored, user_col="user_id", date_col="date")
    y_true = scored_with_gt["is_malicious"].to_numpy(dtype=int)

    method_columns = {
        "fixed_baseline": "fixed_alert",
        "continuous_adaptive": "continuous_alert",
        "drift_triggered": "drift_triggered_alert",
    }

    comparison = []
    for method, column in method_columns.items():
        alerts = scored[column].to_numpy(dtype=int)
        perf = evaluate_detection_performance(
            y_true=y_true,
            anomaly_scores=scored["raw_score"],
            alert_flags=alerts,
        )
        comparison.append({
            "method": method,
            "rows": len(scored),
            "alert_count": int(alerts.sum()),
            "alert_rate": float(alerts.mean()),
            "positive_ground_truth_count": int(y_true.sum()),
            "true_positives": perf["true_positives"],
            "false_positives": perf["false_positives"],
            "precision": perf["precision"],
            "recall": perf["recall"],
            "f1_score": perf["f1_score"],
            "false_positive_rate": perf["false_positive_rate"],
            "true_negative_rate": perf["true_negative_rate"],
        })

    scored_with_gt.to_csv(RESULTS / "drift_triggered_anomaly_scores.csv", index=False)
    log_df.to_csv(RESULTS / "drift_triggered_batch_log.csv", index=False)
    pd.DataFrame(comparison).to_csv(
        RESULTS / "drift_triggered_comparison.csv", index=False
    )

    summary = {
        "dataset": INPUT.name,
        "model": "IsolationForest",
        "train_rows": len(train),
        "test_rows": len(test),
        "train_end_date": str(train["date"].max()),
        "test_start_date": str(test["date"].min()),
        "feature_count": len(feature_cols),
        "quantile": QUANTILE,
        "batch_days": BATCH_DAYS,
        "reference_days": REFERENCE_DAYS,
        "drift_limit": DRIFT_LIMIT,
        "drift_batches_detected": int(log_df["drift_detected"].sum()),
        "test_batches": len(log_df),
        "comparison": comparison,
        "limitations": [
            "No reliable user-day ground-truth labels used.",
            "Alert rates do not establish detection accuracy.",
            "Drift cutoff is provisional.",
            "The drift score is an exploratory standardized mean-shift measure.",
            "Drift-triggered adaptation selects the prior adaptive raw-score threshold during detected drift.",
            "Feature provenance and temporal leakage require further verification.",
            "This experiment does not implement explanation alignment or an REA metric.",
        ],
    }

    with open(RESULTS / "drift_triggered_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nExperiment complete.")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Drift batches:", int(log_df["drift_detected"].sum()), "/", len(log_df))
    print("\nComparison:")
    print(pd.DataFrame(comparison).to_string(index=False))
    print("\nSaved new outputs with prefix: drift_triggered_")


if __name__ == "__main__":
    main()
