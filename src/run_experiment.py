import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_user_day_csv, chronological_split
from src.models import AutoencoderDetector, IsolationForestDetector
from src.calibration import PercentileCalibrator, late_fusion
from src.drift import population_shift_score, adaptive_reference_scores, adaptive_risk_threshold
from src.evaluation import evaluate_labels, ranking_stability

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"

def make_synthetic(path):
    """Generate artificial data only to smoke-test code; not CERT or research evidence."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    rows = []
    for d_i, day in enumerate(dates):
        for u in range(25):
            shift = 0.5 if d_i >= 42 else 0.0
            vals = rng.poisson(lam=np.array([5, 3, 2, 1]) * (1 + shift)).astype(float)
            label = int((u in {3, 17} and d_i >= 45 and rng.random() < 0.45))
            if label:
                vals += rng.integers(5, 15, size=4)
            rows.append([f"user_{u:03d}", day, *vals, label])
    frame = pd.DataFrame(rows, columns=[
        "user_id", "date", "logon_count", "file_count", "email_count",
        "distinct_pc_count", "label"
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Prepared user-day feature CSV")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic data")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        input_path = make_synthetic(ROOT / "data" / "processed" / "synthetic_user_day_features.csv")
    elif args.input:
        input_path = Path(args.input)
    else:
        parser.error("Provide --synthetic or --input path/to/user_day_features.csv")

    frame, feature_cols = load_user_day_csv(str(input_path))
    train, test = chronological_split(frame, train_fraction=0.7)
    X_train = train[feature_cols].to_numpy(dtype=float)
    X_test = test[feature_cols].to_numpy(dtype=float)

    # Fit preprocessing on training only.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(np.log1p(np.clip(X_train, a_min=0, a_max=None)))
    X_test_s = scaler.transform(np.log1p(np.clip(X_test, a_min=0, a_max=None)))

    ae = AutoencoderDetector(epochs=12, batch_size=128).fit(X_train_s)
    iso = IsolationForestDetector().fit(X_train_s)
    ae_train, iso_train = ae.score(X_train_s), iso.score(X_train_s)
    ae_test, iso_test = ae.score(X_test_s), iso.score(X_test_s)

    cal_ae, cal_iso = PercentileCalibrator().fit(ae_train), PercentileCalibrator().fit(iso_train)
    ae_cal, iso_cal = cal_ae.transform(ae_test), cal_iso.transform(iso_test)
    fused = late_fusion(ae_cal, iso_cal)
    fixed_threshold = adaptive_risk_threshold(late_fusion(cal_ae.transform(ae_train), cal_iso.transform(iso_train)), 0.98)
    alerts = fused >= fixed_threshold

    # Sequential drift scan by date batches. It logs a simple score, not a calibrated hypothesis test.
    train_ref = pd.DataFrame(X_train_s, columns=feature_cols)
    drift_value = population_shift_score(train_ref, pd.DataFrame(X_test_s, columns=feature_cols))
    updated_reference = adaptive_reference_scores(
        late_fusion(cal_ae.transform(ae_train), cal_iso.transform(iso_train)), fused
    )
    adaptive_threshold = adaptive_risk_threshold(updated_reference, 0.98)

    scored = test[["user_id", "date"]].copy()
    scored["ae_raw_score"] = ae_test
    scored["if_raw_score"] = iso_test
    scored["ae_percentile"] = ae_cal
    scored["if_percentile"] = iso_cal
    scored["fused_score"] = fused
    scored["fixed_threshold_alert"] = alerts.astype(int)
    scored["adaptive_threshold_candidate"] = adaptive_threshold
    scored["drift_score_exploratory"] = drift_value

    label_col = next((c for c in ["label", "is_insider"] if c in test.columns), None)
    summary = {
        "input": str(input_path),
        "n_rows": int(len(frame)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "features": feature_cols,
        "fixed_threshold": float(fixed_threshold),
        "candidate_adaptive_threshold": float(adaptive_threshold),
        "exploratory_drift_score": float(drift_value),
        "fixed_alert_count": int(alerts.sum()),
        "ranking_stability_placeholder": None,
        "label_evaluation": None,
        "notes": [
            "Synthetic mode is only a code smoke test, not research evidence.",
            "Labels, if present, are excluded from features and used only for post-hoc evaluation.",
            "Adaptive threshold shown here is a candidate computed after the test window; do not use future information in a real online experiment.",
            "The drift score is an exploratory mean-shift statistic and needs comparison/validation."
        ]
    }
    if label_col:
        y = test[label_col].fillna(0).astype(int).to_numpy()
        summary["label_evaluation"] = evaluate_labels(y, fused, fixed_threshold)
    scored.to_csv(RESULTS / "scored_user_days.csv", index=False)
    with open(RESULTS / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved: {RESULTS / 'scored_user_days.csv'}")
    print(f"Saved: {RESULTS / 'experiment_summary.json'}")

if __name__ == "__main__":
    main()
