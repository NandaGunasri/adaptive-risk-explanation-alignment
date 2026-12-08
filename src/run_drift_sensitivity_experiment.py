"""
Experiment A: Drift-Threshold Sensitivity Analysis.

Evaluates multiple drift threshold values (delta_limit) on the chronological test partition.
Records drift trigger counts, recalibration frequencies, alert counts,
alert rates, batch-level alert variation, and threshold trajectories.
"""

from pathlib import Path
import sys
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

INPUT = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"
RESULTS = ROOT / "results"
EXP_RESULTS = ROOT / "experiments" / "results"

DRIFT_THRESHOLDS = [0.015, 0.018, 0.020, 0.023748, 0.028, 0.035, 0.050]
QUANTILE = 0.98
BATCH_DAYS = 7
REFERENCE_DAYS = 56
MAX_HISTORY = 5000
RANDOM_STATE = 42


def run_sensitivity():
    RESULTS.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading data for drift sensitivity analysis...")
    frame, feature_cols = load_user_day_data(str(INPUT))
    frame = frame.sort_values(["date", "user_id"]).reset_index(drop=True)

    dates = np.sort(frame["date"].unique())
    cut = int(len(dates) * 0.70)
    cutoff_date = dates[cut]

    train = frame[frame["date"] < cutoff_date].copy().reset_index(drop=True)
    test = frame[frame["date"] >= cutoff_date].copy().reset_index(drop=True)

    # Attach ground truth for post-hoc validation
    test_with_gt = attach_ground_truth_labels(test, user_col="user_id", date_col="date")
    y_test = test_with_gt["is_malicious"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test[feature_cols].to_numpy(dtype=float))

    detector = IsolationForestDetector(random_state=RANDOM_STATE, n_estimators=200).fit(X_train)
    train_scores = detector.score(X_train)
    test_scores = detector.score(X_test)
    test["raw_score"] = test_scores

    fixed_threshold = float(np.quantile(train_scores, QUANTILE))

    # Pre-compute batch partitions
    test_dates = pd.Series(test["date"].drop_duplicates().sort_values())
    batches = [test_dates.iloc[i:i + BATCH_DAYS].to_numpy() for i in range(0, len(test_dates), BATCH_DAYS)]

    summary_records = []
    batch_detail_records = []

    print(f"Running sensitivity over {len(DRIFT_THRESHOLDS)} drift thresholds...")

    for delta in DRIFT_THRESHOLDS:
        adaptive_history = train_scores[-MAX_HISTORY:].copy()
        feature_history = train[["date"]].copy()
        feature_history[feature_cols] = X_train
        score_history = pd.DataFrame({"date": train["date"].to_numpy(), "score": train_scores})

        delta_alerts = []
        delta_triggers = 0
        batch_alert_rates = []

        for b_idx, batch_d in enumerate(batches, start=1):
            batch = test[test["date"].isin(batch_d)].copy()
            batch_start = batch["date"].min()
            ref_start = batch_start - pd.Timedelta(days=REFERENCE_DAYS)

            feature_ref = feature_history[
                (feature_history["date"] >= ref_start) & (feature_history["date"] < batch_start)
            ]
            score_ref = score_history.loc[
                (score_history["date"] >= ref_start) & (score_history["date"] < batch_start), "score"
            ].to_numpy()

            X_b = batch[feature_cols].to_numpy(dtype=float)
            drift_s = population_shift_score(feature_ref[feature_cols].reset_index(drop=True), pd.DataFrame(X_b, columns=feature_cols))
            drift_detected = bool(drift_s >= delta)
            if drift_detected:
                delta_triggers += 1

            raw_s = batch["raw_score"].to_numpy(dtype=float)
            curr_thresh = float(np.quantile(adaptive_history, QUANTILE)) if drift_detected else fixed_threshold
            b_alerts = (raw_s >= curr_thresh).astype(int)
            delta_alerts.extend(b_alerts)

            b_rate = float(np.mean(b_alerts))
            batch_alert_rates.append(b_rate)

            batch_detail_records.append({
                "drift_limit": delta,
                "batch_number": b_idx,
                "batch_start": str(batch_start.date()),
                "drift_score": drift_s,
                "drift_detected": drift_detected,
                "threshold_used": curr_thresh,
                "batch_alert_rate": b_rate,
            })

            # Update histories sequentially after decision
            new_feat = batch[["date"]].copy()
            new_feat[feature_cols] = X_b
            feature_history = pd.concat([feature_history, new_feat], ignore_index=True)
            score_history = pd.concat([score_history, pd.DataFrame({"date": batch["date"].to_numpy(), "score": raw_s})], ignore_index=True)
            adaptive_history = np.concatenate([adaptive_history, raw_s])[-MAX_HISTORY:]

        all_alerts = np.array(delta_alerts, dtype=int)
        perf = evaluate_detection_performance(y_true=y_test, anomaly_scores=test_scores, alert_flags=all_alerts)

        summary_records.append({
            "drift_limit": delta,
            "drift_triggers": delta_triggers,
            "total_batches": len(batches),
            "trigger_rate": round(delta_triggers / len(batches), 4),
            "total_alerts": int(all_alerts.sum()),
            "overall_alert_rate": round(float(all_alerts.mean()), 6),
            "batch_alert_rate_std": round(float(np.std(batch_alert_rates)), 6),
            "batch_alert_rate_min": round(float(np.min(batch_alert_rates)), 6),
            "batch_alert_rate_max": round(float(np.max(batch_alert_rates)), 6),
            "true_positives": perf["true_positives"],
            "false_positives": perf["false_positives"],
            "precision": round(perf["precision"], 6),
            "recall": round(perf["recall"], 6),
            "f1_score": round(perf["f1_score"], 6),
            "false_positive_rate": round(perf["false_positive_rate"], 6),
            "true_negative_rate": round(perf["true_negative_rate"], 6),
        })

    summary_df = pd.DataFrame(summary_records)
    detail_df = pd.DataFrame(batch_detail_records)

    summary_df.to_csv(RESULTS / "drift_sensitivity.csv", index=False)
    summary_df.to_csv(EXP_RESULTS / "drift_sensitivity.csv", index=False)
    detail_df.to_csv(RESULTS / "drift_sensitivity_batches.csv", index=False)

    print("\n=== Drift-Threshold Sensitivity Results ===")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    run_sensitivity()
