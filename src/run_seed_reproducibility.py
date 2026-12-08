"""
Experiment C: Multi-Seed Reproducibility Analysis.

Evaluates Isolation Forest and Autoencoder over multiple random seeds (42, 100, 2026)
on the chronological CERT R4.2 test split.
Records mean, standard deviation, and uncertainty intervals for ROC-AUC, PR-AUC,
and Alert Rates.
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
from src.models import IsolationForestDetector, AutoencoderDetector
from src.calibration import PercentileCalibrator, late_fusion
from src.ground_truth import attach_ground_truth_labels
from src.evaluation import evaluate_detection_performance

INPUT = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"
RESULTS = ROOT / "results"
EXP_RESULTS = ROOT / "experiments" / "results"

SEEDS = [42, 100, 2026]
QUANTILE = 0.98


def run_reproducibility():
    RESULTS.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading data for multi-seed reproducibility...")
    frame, feature_cols = load_user_day_data(str(INPUT))
    dates = np.sort(frame["date"].unique())
    cut = int(len(dates) * 0.70)
    cutoff_date = dates[cut]

    train = frame[frame["date"] < cutoff_date].copy().reset_index(drop=True)
    test = frame[frame["date"] >= cutoff_date].copy().reset_index(drop=True)

    test_with_gt = attach_ground_truth_labels(test, user_col="user_id", date_col="date")
    y_test = test_with_gt["is_malicious"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test[feature_cols].to_numpy(dtype=float))

    records = []

    for seed in SEEDS:
        print(f"Running Seed {seed}...")
        # 1. Isolation Forest
        if_model = IsolationForestDetector(random_state=seed, n_estimators=200).fit(X_train)
        if_train_raw = if_model.score(X_train)
        if_test_raw = if_model.score(X_test)

        if_calibrator = PercentileCalibrator().fit(if_train_raw)
        if_cal = if_calibrator.transform(if_test_raw)
        if_thresh = np.quantile(if_train_raw, QUANTILE)
        if_perf = evaluate_detection_performance(y_true=y_test, anomaly_scores=if_test_raw, alert_threshold=if_thresh)

        # 2. Autoencoder
        ae_model = AutoencoderDetector(epochs=10, batch_size=512, random_state=seed).fit(X_train)
        ae_train_raw = ae_model.score(X_train)
        ae_test_raw = ae_model.score(X_test)

        ae_calibrator = PercentileCalibrator().fit(ae_train_raw)
        ae_cal = ae_calibrator.transform(ae_test_raw)
        ae_thresh = np.quantile(ae_train_raw, QUANTILE)
        ae_perf = evaluate_detection_performance(y_true=y_test, anomaly_scores=ae_test_raw, alert_threshold=ae_thresh)

        # 3. Late Fusion
        fused_cal = late_fusion(if_cal, ae_cal)
        fused_thresh = np.quantile(late_fusion(if_calibrator.transform(if_train_raw), ae_calibrator.transform(ae_train_raw)), QUANTILE)
        fused_perf = evaluate_detection_performance(y_true=y_test, anomaly_scores=fused_cal, alert_threshold=fused_thresh)

        records.append({
            "seed": seed,
            "if_roc_auc": round(if_perf["roc_auc"], 6),
            "if_pr_auc": round(if_perf["pr_auc"], 6),
            "if_alerts": if_perf["alert_count"],
            "ae_roc_auc": round(ae_perf["roc_auc"], 6),
            "ae_pr_auc": round(ae_perf["pr_auc"], 6),
            "ae_alerts": ae_perf["alert_count"],
            "fusion_roc_auc": round(fused_perf["roc_auc"], 6),
            "fusion_pr_auc": round(fused_perf["pr_auc"], 6),
            "fusion_alerts": fused_perf["alert_count"],
            "fusion_f1": round(fused_perf["f1_score"], 6),
        })

    df = pd.DataFrame(records)
    df.to_csv(RESULTS / "seed_reproducibility.csv", index=False)
    df.to_csv(EXP_RESULTS / "seed_reproducibility.csv", index=False)

    # Compute summary row
    summary = {
        "metric": ["ROC-AUC (Mean ± Std)", "PR-AUC (Mean ± Std)", "Alert Count (Mean ± Std)"],
        "Isolation Forest": [
            f"{df['if_roc_auc'].mean():.4f} ± {df['if_roc_auc'].std():.4f}",
            f"{df['if_pr_auc'].mean():.4f} ± {df['if_pr_auc'].std():.4f}",
            f"{df['if_alerts'].mean():.1f} ± {df['if_alerts'].std():.1f}",
        ],
        "Autoencoder": [
            f"{df['ae_roc_auc'].mean():.4f} ± {df['ae_roc_auc'].std():.4f}",
            f"{df['ae_pr_auc'].mean():.4f} ± {df['ae_pr_auc'].std():.4f}",
            f"{df['ae_alerts'].mean():.1f} ± {df['ae_alerts'].std():.1f}",
        ],
        "Combined Fusion": [
            f"{df['fusion_roc_auc'].mean():.4f} ± {df['fusion_roc_auc'].std():.4f}",
            f"{df['fusion_pr_auc'].mean():.4f} ± {df['fusion_pr_auc'].std():.4f}",
            f"{df['fusion_alerts'].mean():.1f} ± {df['fusion_alerts'].std():.1f}",
        ],
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(RESULTS / "seed_reproducibility_summary.csv", index=False)

    print("\n=== Multi-Seed Reproducibility Summary ===")
    print(df.to_string(index=False))
    print("\n", summary_df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_reproducibility()
