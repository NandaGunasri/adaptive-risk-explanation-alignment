"""
CERT R4.2 Scenario and Ground-Truth Evaluation.

Evaluates unsupervised anomaly screening scores against verified CERT R4.2
ground-truth labels and scenario incident windows.
Labels are used strictly for post-hoc validation.
"""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ground_truth import (
    get_cert_r42_malicious_user_days,
    get_cert_r42_scenario_windows,
    attach_ground_truth_labels,
)
from src.evaluation import evaluate_detection_performance, precision_at_k

ROOT = Path(__file__).resolve().parents[1]
SCORES_PATH = ROOT / "experiments" / "results" / "ae_if_fair_anomaly_scores.csv"
RESULTS = ROOT / "experiments" / "results"


def main():
    if not SCORES_PATH.exists():
        raise FileNotFoundError(f"Anomaly scores file not found: {SCORES_PATH}")

    scores = pd.read_csv(SCORES_PATH)
    scores["date"] = pd.to_datetime(scores["date"]).dt.strftime("%Y-%m-%d")
    scores["user_id"] = scores["user_id"].astype(str).str.strip().str.upper()

    # 1. Attach verified CERT R4.2 user-day ground truth
    scored_with_gt = attach_ground_truth_labels(scores, user_col="user_id", date_col="date")
    y_true = scored_with_gt["is_malicious"].to_numpy()

    print(f"Total scored user-days: {len(scores):,}")
    print(f"Ground-truth malicious user-days in test set: {np.sum(y_true):,}")

    # 2. Daily detection performance across models
    models_to_eval = [
        ("Isolation Forest", "if_calibrated", "if_alert", "if_threshold"),
        ("Autoencoder", "ae_calibrated", "ae_alert", "ae_threshold"),
        ("Combined Late Fusion", "combined_score", "combined_alert", "combined_threshold"),
    ]

    eval_results = []
    for model_name, score_col, alert_col, thresh_col in models_to_eval:
        if score_col in scored_with_gt and alert_col in scored_with_gt:
            perf = evaluate_detection_performance(
                y_true=y_true,
                anomaly_scores=scored_with_gt[score_col],
                alert_flags=scored_with_gt[alert_col],
            )
            perf["model"] = model_name
            perf["p_at_100"] = precision_at_k(y_true, scored_with_gt[score_col].to_numpy(), k=100)
            perf["p_at_500"] = precision_at_k(y_true, scored_with_gt[score_col].to_numpy(), k=500)
            eval_results.append(perf)

    perf_df = pd.DataFrame(eval_results)
    # Reorder columns
    col_order = [
        "model", "rows", "positive_ground_truth_count", "alert_count", "alert_rate",
        "precision", "recall", "f1_score", "false_positive_rate", "true_negative_rate",
        "roc_auc", "pr_auc", "p_at_100", "p_at_500"
    ]
    perf_df = perf_df[[c for c in col_order if c in perf_df.columns]]
    perf_path = RESULTS / "cert_r42_model_evaluation.csv"
    perf_df.to_csv(perf_path, index=False)
    print("\n=== CERT R4.2 Daily Detection Performance ===")
    print(perf_df.to_string(index=False))

    # 3. Scenario incident window evaluation for CERT R4.2
    windows = get_cert_r42_scenario_windows()
    scenario_details = []

    score_users = set(scores["user_id"])
    score_dates = set(pd.to_datetime(scores["date"]))

    for _, row in windows.iterrows():
        u_id = row["user_id"]
        scen_id = row["scenario"]
        start = row["start"].normalize()
        end = row["end"].normalize()

        # Find user-days inside the test period
        user_test_days = scored_with_gt[
            (scored_with_gt["user_id"] == u_id)
            & (pd.to_datetime(scored_with_gt["date"]) >= start)
            & (pd.to_datetime(scored_with_gt["date"]) <= end)
        ]

        eligible = len(user_test_days) > 0
        scenario_details.append({
            "scenario": scen_id,
            "user_id": u_id,
            "start": start.strftime("%Y-%m-%d"),
            "end": end.strftime("%Y-%m-%d"),
            "window_days": (end - start).days + 1,
            "user_in_test_set": u_id in score_users,
            "eligible": eligible,
            "test_user_days_in_window": len(user_test_days),
            "if_alerts": int(user_test_days["if_alert"].sum()) if eligible else 0,
            "ae_alerts": int(user_test_days["ae_alert"].sum()) if eligible else 0,
            "combined_alerts": int(user_test_days["combined_alert"].sum()) if eligible else 0,
            "if_detected": bool(user_test_days["if_alert"].any()) if eligible else False,
            "ae_detected": bool(user_test_days["ae_alert"].any()) if eligible else False,
            "combined_detected": bool(user_test_days["combined_alert"].any()) if eligible else False,
        })

    scen_df = pd.DataFrame(scenario_details)
    scen_path = RESULTS / "scenario_window_evaluation.csv"
    scen_df.to_csv(scen_path, index=False)

    # Summarize scenario coverage
    eligible_scens = scen_df[scen_df["eligible"]]
    summary_rows = []
    for model_key, model_label in [("if", "Isolation Forest"), ("ae", "Autoencoder"), ("combined", "Combined Late Fusion")]:
        det_col = f"{model_key}_detected"
        cnt_col = f"{model_key}_alerts"
        summary_rows.append({
            "model": model_label,
            "total_r42_scenarios": len(scen_df),
            "eligible_test_scenarios": len(eligible_scens),
            "detected_scenarios": int(eligible_scens[det_col].sum()),
            "scenario_coverage_pct": round(100 * eligible_scens[det_col].mean(), 2) if len(eligible_scens) else 0.0,
            "total_alerts_in_windows": int(eligible_scens[cnt_col].sum()),
        })
    scen_summary_df = pd.DataFrame(summary_rows)
    scen_summary_path = RESULTS / "scenario_window_summary.csv"
    scen_summary_df.to_csv(scen_summary_path, index=False)

    print("\n=== CERT R4.2 Scenario Window Coverage Summary ===")
    print(scen_summary_df.to_string(index=False))
    print(f"\nSaved performance to {perf_path}")
    print(f"Saved scenario details to {scen_path}")
    print(f"Saved scenario summary to {scen_summary_path}")


if __name__ == "__main__":
    main()
