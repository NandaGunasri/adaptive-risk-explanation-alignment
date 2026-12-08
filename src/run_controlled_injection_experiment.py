"""
Experiment B: Controlled Injected-Anomaly Simulation.

Evaluates detector and adaptive recalibration pipeline on controlled synthetic test fixtures
with known ground truth. Simulates:
1. Stationary baseline (no drift)
2. Sudden mean shift drift
3. Gradual drift
4. Injected behavioral surge anomalies (high volume + off-hours)
5. Subtle low-and-slow anomalies

Calculates Precision, Recall, F1, FPR, and Detection Delay strictly on known simulated labels.
Clearly labeled as CONTROLLED SIMULATION, NOT CERT R4.2 REAL PERFORMANCE.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import IsolationForestDetector
from src.drift import population_shift_score, DriftAwareRecalibrator
from src.evaluation import evaluate_detection_performance

RESULTS = ROOT / "results"
EXP_RESULTS = ROOT / "experiments" / "results"


def run_controlled_simulation(random_seed: int = 42):
    RESULTS.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    n_features = 15
    feature_names = [f"feat_{i}" for i in range(n_features)]

    # 1. Historical Reference Baseline (e.g., 2000 instances ~ N(0, 1))
    n_history = 2000
    X_train = rng.normal(loc=0.0, scale=1.0, size=(n_history, n_features))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    detector = IsolationForestDetector(random_state=random_seed, n_estimators=150)
    detector.fit(X_train_scaled)
    train_scores = detector.score(X_train_scaled)

    # 2. Design 5 Controlled Evaluation Scenarios (each 10 batches of 100 instances = 1000 instances)
    scenarios = {
        "1. Stationary Baseline (No Drift, 2% Random Outliers)": {
            "drift_type": "none",
            "drift_param": 0.0,
            "anomaly_rate": 0.02,
            "anomaly_magnitude": 4.0,
        },
        "2. Sudden Mean Shift (Drift at Batch 5, 2% Outliers)": {
            "drift_type": "sudden",
            "drift_param": 1.5,
            "anomaly_rate": 0.02,
            "anomaly_magnitude": 4.0,
        },
        "3. Gradual Distribution Drift (Linear Shift to +1.2 Std)": {
            "drift_type": "gradual",
            "drift_param": 1.2,
            "anomaly_rate": 0.02,
            "anomaly_magnitude": 4.0,
        },
        "4. Acute Behavioral Surge Anomalies (Extreme Spikes)": {
            "drift_type": "none",
            "drift_param": 0.0,
            "anomaly_rate": 0.03,
            "anomaly_magnitude": 6.0,
        },
        "5. Subtle Low-and-Slow Anomalies (Marginal Shift)": {
            "drift_type": "none",
            "drift_param": 0.0,
            "anomaly_rate": 0.03,
            "anomaly_magnitude": 2.2,
        },
    }

    scenario_results = []
    batch_records = []

    for sc_name, sc_cfg in scenarios.items():
        n_batches = 10
        batch_size = 100
        total_eval = n_batches * batch_size

        X_eval = np.zeros((total_eval, n_features))
        y_eval = np.zeros(total_eval, dtype=int)

        # Generate data with controlled ground truth
        for b in range(n_batches):
            idx_start = b * batch_size
            idx_end = (b + 1) * batch_size

            # Drift shift
            if sc_cfg["drift_type"] == "sudden":
                shift = sc_cfg["drift_param"] if b >= 5 else 0.0
            elif sc_cfg["drift_type"] == "gradual":
                shift = (b / n_batches) * sc_cfg["drift_param"]
            else:
                shift = 0.0

            # Base normal observations
            batch_data = rng.normal(loc=shift, scale=1.0, size=(batch_size, n_features))

            # Inject controlled anomalies
            n_anom = int(batch_size * sc_cfg["anomaly_rate"])
            if n_anom > 0:
                anom_idx = rng.choice(batch_size, size=n_anom, replace=False)
                # Elevate first 3 key features (simulating targeted surge)
                batch_data[anom_idx, :3] += sc_cfg["anomaly_magnitude"]
                y_eval[idx_start + anom_idx] = 1

            X_eval[idx_start:idx_end] = batch_data

        # Evaluate Fixed vs Adaptive on this scenario
        X_eval_scaled = scaler.transform(X_eval)
        raw_scores = detector.score(X_eval_scaled)

        # A: Fixed policy
        fixed_thresh = float(np.quantile(train_scores, 0.98))
        fixed_alerts = (raw_scores >= fixed_thresh).astype(int)
        fixed_perf = evaluate_detection_performance(y_true=y_eval, anomaly_scores=raw_scores, alert_flags=fixed_alerts)

        # B: Adaptive policy
        recalibrator = DriftAwareRecalibrator(quantile=0.98, max_history=1000, min_reference=100).fit(train_scores)
        adaptive_alerts = []
        drift_triggers = 0
        delays = []

        # Run sequential batch simulation
        hist_ref_data = X_train_scaled.copy()

        for b in range(n_batches):
            b_slice = slice(b * batch_size, (b + 1) * batch_size)
            b_feat = X_eval_scaled[b_slice]
            b_scores = raw_scores[b_slice]
            b_y = y_eval[b_slice]

            # Compute standardized drift against recent reference
            df_ref = pd.DataFrame(hist_ref_data[-500:], columns=feature_names)
            df_curr = pd.DataFrame(b_feat, columns=feature_names)
            d_stat = population_shift_score(df_ref, df_curr)

            res = recalibrator.process_batch(
                batch_scores=b_scores,
                batch_start=f"Batch_{b+1}",
                drift_score=d_stat,
                drift_limit=0.15,
            )
            adaptive_alerts.extend(res["alerts"])
            if res["drift_detected"]:
                drift_triggers += 1

            # Check detection delay (batch index where first anomaly was detected)
            if np.any(b_y == 1) and np.any((res["alerts"] == 1) & (b_y == 1)):
                if not delays:
                    delays.append(b + 1)

            # Update historical data sequentially
            hist_ref_data = np.vstack([hist_ref_data, b_feat])[-1000:]

        adaptive_alerts = np.array(adaptive_alerts, dtype=int)
        adapt_perf = evaluate_detection_performance(y_true=y_eval, anomaly_scores=raw_scores, alert_flags=adaptive_alerts)

        scenario_results.append({
            "scenario": sc_name,
            "total_instances": total_eval,
            "known_anomalies": int(np.sum(y_eval)),
            "fixed_alerts": int(np.sum(fixed_alerts)),
            "fixed_precision": round(fixed_perf["precision"], 4),
            "fixed_recall": round(fixed_perf["recall"], 4),
            "fixed_f1": round(fixed_perf["f1_score"], 4),
            "fixed_fpr": round(fixed_perf["false_positive_rate"], 4),
            "adaptive_alerts": int(np.sum(adaptive_alerts)),
            "adaptive_drift_triggers": drift_triggers,
            "adaptive_precision": round(adapt_perf["precision"], 4),
            "adaptive_recall": round(adapt_perf["recall"], 4),
            "adaptive_f1": round(adapt_perf["f1_score"], 4),
            "adaptive_fpr": round(adapt_perf["false_positive_rate"], 4),
            "first_detection_batch": delays[0] if delays else "N/A",
        })

    sim_df = pd.DataFrame(scenario_results)
    sim_df.to_csv(RESULTS / "injected_anomaly_results.csv", index=False)
    sim_df.to_csv(EXP_RESULTS / "injected_anomaly_results.csv", index=False)

    print("\n=== Controlled Injected-Anomaly Simulation Results ===")
    print(sim_df.to_string(index=False))
    return sim_df


if __name__ == "__main__":
    run_controlled_simulation()
