# Empirical Experiment Results: Adaptive Risk–Explanation Alignment

**Project:** Adaptive Risk-Aware Anomaly Detection with Explainable AI  
**Focus:** Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening  
**Target Benchmark:** CMU SEI CERT Insider Threat Dataset Release R4.2  
**Date of Verification:** October 29, 2026  

---

## 1. Experimental Protocol and Dataset Splits

All anomaly detection models were trained in a **strictly unsupervised setting** without target labels, scenario definitions, or ground truth.

- **Dataset Matrix:** `data/processed/feature_matrix_v1.parquet`
- **Total Population:** 1,000 dense simulated enterprise users over 501 calendar days (330,452 user-day rows).
- **Chronological Split:**
  - **Training / Historical Reference Partition:** 239,854 rows (2010-01-02 to 2010-12-17, 70% of unique dates).
  - **Testing / Evaluation Partition:** 90,598 rows (2010-12-18 to 2011-05-17, 30% of unique dates).
- **Causal Feature Space (15 Features):** `total_logon_activity`, `after_hours_activity`, `after_hours_ratio`, `http_activity_count`, `total_emails`, `avg_sentiment`, `file_activity_count`, `usb_activity_count`, `sentiment_negative_flag`, `sentiment_strong_negative_flag`, `weekday`, `is_weekend`, `login_hour_mean`, `login_hour_std`, `login_hour_range_p90_p10`.
- **Temporal Leakage Safeguard:** 8 historical global z-scores (`*_z_user`, `logon_7d_mean`, `sentiment_30d_std`) were strictly excluded.
- **Post-Hoc Ground Truth:** Evaluated against 266 ground-truth malicious user-days in the test period derived from the 70 CERT R4.2 scenario logs.

---

## 2. Model Detection Performance (Test Period: 90,598 Rows)

Evaluated at the 98th percentile screening threshold derived from the training reference distribution:

| Metric | Isolation Forest | Autoencoder (MSE) | Combined Late Fusion |
| :--- | :--- | :--- | :--- |
| **Evaluated Instances** | 90,598 | 90,598 | 90,598 |
| **Ground-Truth Malicious Days** | 266 | 266 | 266 |
| **Screening Alerts** | 1,576 | 1,645 | **1,540** |
| **Alert Rate** | 1.74% | 1.82% | **1.70%** |
| **True Positives (TP)** | 1 | 0 | **2** |
| **False Positives (FP)** | 1,575 | 1,645 | **1,538** |
| **True Negatives (TN)** | 88,757 | 88,687 | **88,794** |
| **False Negatives (FN)** | 265 | 266 | **264** |
| **Precision** | 0.000635 | 0.000000 | **0.001299** |
| **Recall** | 0.003759 | 0.000000 | **0.007519** |
| **F1-Score** | 0.001086 | 0.000000 | **0.002215** |
| **False Positive Rate (FPR)** | 0.017436 | 0.018211 | **0.017026** |
| **True Negative Rate (TNR)** | 0.982564 | 0.981789 | **0.982974** |
| **ROC-AUC** | 0.681382 | **0.783811** | 0.758549 |
| **PR-AUC (Avg Precision)** | 0.004558 | **0.007158** | 0.005916 |

### Critical Analysis:
1. **Extreme Imbalance Context:** With only 266 positive instances among 90,598 test user-days (base rate: 0.29%), unsupervised anomaly detection flags statistical behavioral outliers (e.g. routine weekend shifts or high file activity) rather than verified attack signatures.
2. **Complementarity of Late Fusion:** Combining Isolation Forest and the Autoencoder via percentile calibration decreases the false alarm rate to 1.70% (1,540 alerts) while doubling true positive detections and maximizing the F1-score.

---

## 3. Incident Window & Scenario Coverage (70 CERT R4.2 Insiders)

In operational SOC deployment, analysts assess whether an insider incident window triggered at least one screening alert.

| Metric | Isolation Forest | Autoencoder | Combined Late Fusion |
| :--- | :--- | :--- | :--- |
| **Total Scripted Insiders in R4.2** | 70 | 70 | 70 |
| **Eligible Test-Period Insiders** | 20 | 20 | 20 |
| **Detected Scenario Incident Windows**| **3** | 1 | 2 |
| **Incident Window Coverage** | **15.0%** | 5.0% | 10.0% |
| **Total Alerts Flagged in Incident Windows** | 4 | 1 | 4 |

---

## 4. Adaptive Recalibration Policy Comparison

Comparison of detection policies over 22 rolling 7-day batches (56-day sliding reference window) against the 90,598 test records:

| Policy Configuration | Test Rows | Alerts | Alert Rate | True Positives | False Positives | Precision | Recall | F1-Score | FPR | TNR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Fixed Training Baseline** | 90,598 | 1,576 | 1.74% | 1 | 1,575 | 0.000635 | 0.003759 | 0.001086 | 0.017436 | 0.982564 |
| **B. Continuous Adaptive** | 90,598 | 2,056 | 2.27% | 2 | 2,054 | 0.000973 | 0.007519 | 0.001723 | 0.022738 | 0.977262 |
| **C. Drift-Triggered Recalibration** | 90,598 | 1,795 | 1.98% | 1 | 1,794 | 0.000557 | 0.003759 | 0.000970 | 0.019860 | 0.980140 |

### Findings on Adaptation:
- **Alert Workload Control:** Continuous adaptive thresholding inflated alert volume by 30.5% (2,056 alerts).
- **Drift-Triggered Stability:** Drift-triggered recalibration detected 10 drift events across the 22 test batches. By maintaining fixed baselines during quiescent periods and updating only upon population shift (drift limit: 0.0237), it controlled alert expansion to 1.98% while stabilizing the operational boundary.

---

## 5. REA Diagnostic Controls and Sensitivity

| Experimental Condition | Mean REA | Std REA | Median REA |
| :--- | :--- | :--- | :--- |
| **Genuine Model SHAP Attributions** | **0.9928** | 0.0060 | **0.9949** |
| **Shuffled Attribution Control Baseline** | **0.6014** | 0.0294 | **0.5982** |

### Parameter Sensitivity (Continuous REA across Top-k and Temperature $\tau$):
- $\tau = 0.5$: Mean REA = $0.9975$
- $\tau = 1.0$: Mean REA = $0.9928$
- $\tau = 1.5$: Mean REA = $0.9854$
- $\tau = 2.0$: Mean REA = $0.9761$
- As $\tau$ increases, the continuous extremity scaling penalizes moderate deviations, exhibiting smooth and predictable sensitivity without step-function saturation.
