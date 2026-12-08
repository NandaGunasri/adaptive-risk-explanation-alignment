# Research Audit Deliverable 03: Nine-Module Implementation Audit

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## Architecture Overview

The system architecture consists of nine functional modules executed chronologically to screen enterprise telemetry for insider threats in an unsupervised manner, calibrate scores into comparable risk levels, detect population drift, provide local SHAP explanations, and audit explanation consistency via Risk-Explanation Alignment (REA).

```
[M1: Dataset Acquisition & Preprocessing]
                  │
                  ▼
[M2: Daily Behavioral Feature Engineering] (15 Causal Features)
                  │
                  ▼
[M3: Anomaly Scoring Ensemble]
     ├── Isolation Forest (Decision Depth Rarity)
     └── Deep Autoencoder (Reconstruction Error MSE)
                  │
                  ▼
[M4: Risk Calibration & Late Fusion]
     ├── Empirical CDF Percentile Calibration [0, 1]
     ├── Equal-Weight Late Fusion (z = 0.5 IF + 0.5 AE)
     └── Sequential Drift Detection & Adaptive Risk Boundaries
                  │
                  ▼
[M5: Explainability Engine] (Kernel SHAP Feature Attribution on IF)
                  │
                  ▼
[M6: Risk-Explanation Alignment (REA)] (Continuous REA & Monte Carlo Controls)
                  │
                  ▼
[M7: Post-Hoc Evaluation] (CERT R4.2 70 Scenarios, 966 Malicious User-Days)
                  │
                  ▼
[M8: Interactive SOC Dashboard] (7-Page Streamlit UEBA Console)
                  │
                  ▼
[M9: Continuous Monitoring & Sequential Audit Logging]
```

---

## Detailed Audit of the 9 Modules

### Module 1: Dataset Acquisition and Preprocessing

- **Dataset Target:** CMU SEI CERT Insider Threat Dataset Release R4.2.
- **Physical Ingestion Point:** The pipeline ingests `data/processed/feature_matrix_v1.parquet` (Snappy compression, 9.58 MB) and `data/processed/master_behavioral_matrix.parquet` (2.90 MB).
- **Raw Event Logs Status:** The raw 4.5 GB event archives (`logon.csv`, `http.csv`, `file.csv`, `email.csv`, `device.csv`) are documented in `data/raw/README.txt` as external source logs published by CMU SEI. Raw CSV files are not retained in the repository. `src/feature_extraction.py` is a template skeleton.
- **Calculated Dataset Metrics (Verified from Parquet Matrix):**
  - Total records: **330,452 user-day instances**.
  - Unique users: **1,000 users**.
  - Calendar date range: **2010-01-02 to 2011-05-17** (501 unique calendar days).
  - Missing values in 15 model features: **0**. Missing values exist only in metadata: `department` (36,125), `functional_unit` (31,973), `role` (31,281), and excluded rolling features `sentiment_30d_std` (2,000), `logon_7d_mean` (2,000).
  - Duplicate keys on `(user_id, date)`: **0 duplicates**.
  - Chronological Partitioning: `src/data_loader.py` enforces splitting by unique dates with a cutoff of $70\%$ dates (index 350 of 501 dates, split date `2010-12-18`).
    - Training instances: **239,854 user-days** (72.58% of records, dates `2010-01-02` to `2010-12-17`).
    - Testing instances: **90,598 user-days** (27.42% of records, dates `2010-12-18` to `2011-05-17`).
    - Strict boundary: `train['date'].max() < test['date'].min()` holds without overlap.
- **Verification Status:** **VERIFIED COMPLETE** (Operates from processed Parquet; raw log preprocessing is externalized).

---

### Module 2: Feature Engineering & Leakage Elimination

- **Total Columns in Source Parquet Matrix (33):**
  - Identifiers (2): `user`, `day`
  - Categorical metadata (3): `role`, `department`, `functional_unit`
  - Psychometrics (5): `O`, `C`, `E`, `A`, `N` (OCEAN Big-Five personality traits)
  - Numeric Behavioral & Derived Columns: **23 features**
- **Temporal Leakage Identification:**
  8 features computed user-level z-scores across the full 17-month dataset or unconstrained rolling windows:
  1. `total_logon_activity_z_user`
  2. `http_activity_count_z_user`
  3. `total_emails_z_user`
  4. `file_activity_count_z_user`
  5. `usb_activity_count_z_user`
  6. `sentiment_z_user`
  7. `logon_7d_mean`
  8. `sentiment_30d_std`
- **Leakage Prevention Action:**  
  `src/data_loader.py` defines `EXCLUDED_FEATURES` containing all 8 leakage features plus static psychometrics.
- **Retained Causal Features (15 Features):**
  1. `total_logon_activity`: Total logon/logoff events in day.
  2. `after_hours_activity`: Events outside 08:00–18:00 window.
  3. `after_hours_ratio`: Ratio of after-hours events to total logon activity.
  4. `http_activity_count`: HTTP request volume.
  5. `total_emails`: Sent/received email volume.
  6. `avg_sentiment`: Daily average email NLP sentiment polarity.
  7. `file_activity_count`: File copy, open, delete events.
  8. `usb_activity_count`: Removable USB media insertions.
  9. `sentiment_negative_flag`: Binary indicator (avg_sentiment < 0).
  10. `sentiment_strong_negative_flag`: Binary indicator (avg_sentiment < -0.5).
  11. `weekday`: Day of week index [0–6].
  12. `is_weekend`: Binary flag (Saturday/Sunday).
  13. `login_hour_mean`: Average hour of first logon.
  14. `login_hour_std`: Standard deviation of login hours.
  15. `login_hour_range_p90_p10`: 90th minus 10th percentile login hour span.
- **Verification Status:** **VERIFIED COMPLETE**. All 15 features are causal, non-leaking daily aggregations.

---

### Module 3: Model Development

#### A. Isolation Forest Detector (`IsolationForestDetector` in `src/models.py`)
- **Implementation:** Wraps `sklearn.ensemble.IsolationForest`.
- **Hyperparameters:** `n_estimators=200`, `contamination="auto"`, `random_state=42`, `n_jobs=-1`.
- **Preprocessing:** Standardized using `StandardScaler` fitted strictly on training data (`X_train`).
- **Score Direction:** sklearn's `decision_function` returns larger values for normal instances. The implementation correctly negates the output: `score = -decision_function(X)`. Higher scores represent higher anomaly intensity.
- **Persistence:** Trained and evaluated within experiment runners; scores serialized to CSV.

#### B. Deep Autoencoder Detector (`AutoencoderDetector` in `src/models.py`)
- **Implementation:** Fully connected symmetrical neural autoencoder in Keras/TensorFlow.
- **Architecture:** 4 dense layers:
  - Input: $p=15$ features.
  - Encoder 1: Dense(`width`, activation='relu'), where `width = max(4, min(32, 2*p)) = 30`.
  - Bottleneck: Dense(`max(2, p//2) = 7`, activation='relu').
  - Decoder 1: Dense(`width = 30`, activation='relu').
  - Output: Dense($p=15$, activation='linear').
- **Training Parameters:** Adam optimizer, MSE loss function, `epochs=10` (or 15 default), `batch_size=512` (or 128 default), `random_state=42`. Standardized using internal `StandardScaler` fitted strictly on training instances.
- **Anomaly Score:** Mean squared reconstruction error across features:
  $$\text{MSE}(x_i) = \frac{1}{p} \sum_{j=1}^p (x_{i,j} - \hat{x}_{i,j})^2$$
- **Score Direction:** Higher reconstruction error indicates greater deviation from normal patterns.
- **Verification Status:** **VERIFIED COMPLETE**. Both models respect training/test boundaries, produce identical score orientations, and pass unit tests in `tests/test_models.py`.

---

### Module 4: Risk Calibration and Score Fusion

- **Percentile Calibration (`PercentileCalibrator` in `src/calibration.py`):**
  - Maps raw heterogeneous anomaly scores into $[0, 1]$ risk percentiles using the empirical cumulative distribution function (CDF) of the reference training distribution:
    $$c_{u,d} = \frac{\text{searchsorted}(\text{sort}(S_{\text{train}}), s_{u,d}, \text{side}="right")}{|S_{\text{train}}|}$$
  - Guarantees strict monotonicity and uniform $[0, 1]$ bounding.
- **Late Fusion (`late_fusion` in `src/calibration.py`):**
  - Combines calibrated scores via arithmetic mean:
    $$z_{u,d} = 0.5 \cdot c^{(\text{IF})}_{u,d} + 0.5 \cdot c^{(\text{AE})}_{u,d}$$
  - Both detector scores are genuinely comparable empirical probabilities prior to fusion.
- **Adaptive Threshold Policy (`src/drift.py`):**
  - Derives alert thresholds using the 98th percentile quantile ($q=0.98$) of the reference score distribution.
- **Verification Status:** **VERIFIED COMPLETE**. Unit tests confirm strict bounding, monotonicity, and fusion linearity.

---

### Module 5: Explainability Using SHAP

- **Engine:** `explain_isolation_forest` in `src/explainability.py`.
- **Explainer Library:** `shap.KernelExplainer` applied to the negated Isolation Forest decision function.
- **Background Dataset Audit:**
  - `src/explainability.py` default: `max_background = 100`.
  - `src/run_shap_experiment.py` setting: `MAX_BACKGROUND = 20` (deterministic sample from training data, seed 42).
  - `dashboard/app.py` line 399 label: Displays "Background=100 train samples" (UI label discrepancy).
  - **Audit Finding:** The actual computed SHAP artifact `shap_explanations.csv` was generated using **20 background records**.
- **Explained Sample:** Top 50 anomalous test user-days (`MAX_EXPLANATIONS = 50`).
- **Feature Importance Output:** Top global SHAP drivers identified: `after_hours_ratio`, `after_hours_activity`, `file_activity_count`.
- **Scope Limitation:** SHAP attributions are computed strictly for Isolation Forest. Autoencoder uses a non-SHAP squared reconstruction error fallback. Late fusion does not have an integrated explainer.
- **Verification Status:** **IMPLEMENTED (IF Only)**. Operational and verified on Isolation Forest.

---

### Module 6: Risk-Explanation Alignment (REA)

- **Legacy Saturation Diagnosis (`src/diagnose_rea.py`):**
  The original formula used a thresholded step function checking whether `|v_j| >= 1.0` for top-k attributed features. Because high-scoring anomaly instances inherently exhibit extreme standardized feature values ($\ge 1.0$), 100% of top attribution mass fell on features meeting this condition, resulting in an uninformative $REA = 1.0000$ saturation across all risk tiers.
- **Refactored Continuous REA Formulation (`src/rea.py`):**
  To resolve saturation, REA was redesigned as a continuous, bounded metric:
  $$\text{REA}_i = \sum_{f \in J_k} w_f \cdot C_f$$
  Where:
  - $J_k$: Top-$k$ features ranked by absolute SHAP attribution ($|\phi_f|$).
  - $w_f = \frac{|\phi_f|}{\sum_{j \in J_k} |\phi_j|}$: Normalized attribution mass ($0 \le w_f \le 1, \sum w_f = 1$).
  - $E_f = 1 - \exp\left(-\frac{|v_f|}{\tau}\right)$: Continuous feature extremity, where $v_f$ is standardized feature value, and $\tau = 1.0$ is the saturation temperature.
  - $C_f$: Directional concordance enforcing that positive attributions align with positive extremity:
    $$C_f = \begin{cases} E_f \cdot 1.0 & \text{if } \phi_f \ge 0 \text{ and } v_f \ge 0 \\ E_f \cdot 0.2 & \text{if } \phi_f \ge 0 \text{ and } v_f < 0 \text{ (penalty)} \\ 1.0 - E_f & \text{if } \phi_f < 0 \end{cases}$$
- **Attribution Control Baselines:**
  - **Genuine Model SHAP REA:** **0.9928 $\pm$ 0.0060**
  - **Shuffled Attribution Baseline (30 Monte Carlo trials):** **0.6014 $\pm$ 0.0294**
  - **Random Uniform Baseline (30 trials):** **0.4420 $\pm$ 0.0327**
  - **Chance-Corrected REA:** $\frac{\text{Genuine} - \text{Random}}{1 - \text{Random}} = \frac{0.9928 - 0.4420}{1 - 0.4420} = \mathbf{0.9872}$
- **Feature-Deletion Explanation Fidelity:**
  Masking top-$k$ attributed features to neutral baseline ($0.0$) in standardized space produces significant anomaly score drops:
  - $k=1$: $16.9\%$ score drop
  - $k=2$: $37.2\%$ score drop
  - $k=3$: $56.8\%$ score drop
  - $k=5$: $103.8\%$ score drop
- **Verification Status:** **VERIFIED COMPLETE**. Mathematically bounded in $[0, 1]$, non-saturating, and verified against shuffled baselines and feature deletion.

---

### Module 7: Evaluation & Ground Truth

- **Ground-Truth Extraction Pipeline (`src/ground_truth.py`):**
  - Parses 70 official scenario files in `data/reference/answers/r4.2-1/`, `r4.2-2/`, `r4.2-3/`.
  - Filters strictly for dataset 4.2 (eliminating contamination from 191 multi-release records in `insiders.csv`).
  - Total extracted ground truth: **966 malicious user-days** across **70 unique users**.
  - Scenario counts: Scenario 1: 85, Scenario 2: 861, Scenario 3: 20 (Sum = 966).
  - Chronological Test Set Positives ($\ge 2010-12-18$): **266 malicious user-days** across **20 active users** (0.2936% base rate).
- **Daily Screening Metrics on CERT R4.2 Test Set (90,598 Rows, 98th Percentile Threshold):**

| Metric | Isolation Forest | Autoencoder | Combined Late Fusion |
|:---|---:|---:|---:|
| Total Test Rows | 90,598 | 90,598 | 90,598 |
| Malicious User-Days ($y=1$) | 266 | 266 | 266 |
| Flagged Alerts ($Pred=1$) | 1,576 | 1,645 | **1,540** |
| Alert Rate | 1.74% | 1.82% | **1.70%** |
| True Positives (TP) | 1 | 0 | **2** |
| False Positives (FP) | 1,575 | 1,645 | **1,538** |
| False Negatives (FN) | 265 | 266 | 264 |
| True Negatives (TN) | 89,022 | 88,953 | **89,058** |
| **Precision** | 0.000635 | 0.000000 | **0.001299** |
| **Recall** | 0.003759 | 0.000000 | **0.007519** |
| **F1-Score** | 0.001086 | 0.000000 | **0.002215** |
| **False Positive Rate (FPR)** | 0.017436 | 0.018211 | **0.017026** |
| **True Negative Rate (TNR)** | 0.982564 | 0.981789 | **0.982974** |
| **ROC-AUC** | 0.681382 | **0.783811** | 0.758549 |
| **PR-AUC** | 0.004558 | **0.007158** | 0.005916 |

- **Scenario Incident Window Coverage (20 Eligible Test Scenarios):**
  - Isolation Forest: 3 / 20 detected (15.0% coverage)
  - Autoencoder: 1 / 20 detected (5.0% coverage)
  - Combined Late Fusion: 2 / 20 detected (10.0% coverage)
- **Verification Status:** **VERIFIED COMPLETE**. Zero data leakage; results recomputed and verified against saved CSV artifacts.

---

### Module 8: Interactive SOC Dashboard

- **File Path:** `dashboard/app.py` (714 lines).
- **Framework:** Streamlit (`st.set_page_config`, wide layout, custom slate/navy SOC CSS theme).
- **Implemented Pages (7 Dedicated Consoles):**
  1. `1. Overview & System Status`: KPI cards (Evaluated rows, monitored users, alerts, ground truth), alert volume trend, model configs.
  2. `2. Behavioral Risk Monitoring`: Analyst triage, score histograms, risk tier breakdown, top-150 ranked anomalies with multi-perspective filters.
  3. `3. Drift & Adaptive Calibration`: Standardized drift score timeline, threshold trajectory, policy comparison table (Fixed vs Continuous vs Drift-Triggered).
  4. `4. Explainable AI (SHAP)`: Global feature importance bar chart, interactive user-day sample selector, local waterfall/bar attributions.
  5. `5. Risk–Explanation Alignment (REA)`: Control comparison (Genuine vs Shuffled), risk-tier breakdown, sensitivity grid, instance-level REA table.
  6. `6. Evaluation & Benchmarks`: Daily detection performance table, scenario coverage summary, incident window details.
  7. `7. Provenance & Feature Schema`: Ingests and renders `reports/DATASET_MANIFEST.md` feature dictionary.
- **Verification Status:** **VERIFIED COMPLETE**. All 15 required artifact files load cleanly.

---

### Module 9: Continuous Monitoring & Sequential Logging

- **Sequential Batch Engine (`src/drift.py` & `src/run_drift_triggered_experiment.py`):**
  - Evaluates 22 chronological test batches (7 days per batch, dates `2010-12-18` to `2011-05-17`).
  - Standardized mean shift against a 56-day sliding window computed before scoring.
  - Generates comprehensive batch logs: `drift_triggered_batch_log.csv` and `batch_metrics.csv`.
  - Strict causal timing: Current batch is scored using thresholds derived prior to batch observation; reference buffers are updated strictly after decision logging.
- **Verification Status:** **VERIFIED COMPLETE**.
