# Project Audit Report: Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening

**Date of Audit:** October 29, 2026  
**Auditor:** Senior Research Engineer & Cybersecurity Architect  
**Project:** Final-Year Capstone Research Project (Mohan Babu University, Batch A8-16)  
**Project Title:** Adaptive Risk-Aware Anomaly Detection with Explainable AI  
**Research Focus:** Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening  
**Target Dataset:** CERT Insider Threat Test Dataset, Release R4.2 (CMU SEI)  
**Base Reference Paper:** N. Baghalizadeh Moghadam, F. Cuppens, and N. Boulahia-Cuppens, *"Explainable multi-modal unsupervised learning for insider threat detection in enterprise environments,"* Journal of Information Security and Applications, vol. 102, p. 104581, 2026.

---

## 1. Executive Summary & Research Alignment

The research goal is to extend unsupervised User and Entity Behavior Analytics (UEBA) for insider threat anomaly screening by addressing a fundamental limitation identified in the base paper (Moghadam et al., 2026): **enterprise behavior naturally drifts over time, yet traditional UEBA fixes normalization baselines, calibration reference distributions, and alert thresholds after initial training.** 

Furthermore, while prior work evaluates explanations qualitatively, this research proposes:
1. **Drift-aware recalibration** of anomaly score reference distributions.
2. **Adaptive risk boundaries** that evolve with non-stationary behavioral drift.
3. **Risk–Explanation Alignment (REA)** to quantitatively assess whether top SHAP-attributed features reflect genuine behavioral extremities consistent with assigned risk levels.
4. **Post-hoc ground-truth evaluation** strictly separated from unsupervised screening using CERT R4.2 answer keys.
5. **An interactive, research-grade Streamlit dashboard** matching modern cybersecurity SOC operations.

The proposed architecture from the project specification comprises nine functional modules:
1. Dataset Acquisition & Preprocessing
2. User-Day Behavioral Feature Engineering
3. Anomaly Detection (Autoencoder + Isolation Forest)
4. Risk Calibration & Fusion (Percentile calibration, Late fusion, Adaptive thresholds)
5. Explainability (SHAP attribution)
6. Risk–Explanation Alignment (REA metric)
7. Evaluation & Comparative Experiments
8. Interactive Dashboard (Streamlit)
9. Continuous Monitoring & Feedback Loop

---

## 2. Git & Version Control Audit

- **Initial State:** The repository was uninitialized (`fatal: not a git repository`).
- **Action Taken:** Executed `git init` and created baseline commit `a1e6852` containing the unedited source code, configurations, and reference data to guarantee a safe rollback checkpoint.
- **Gitignore Review:** `.gitignore` properly excludes `.venv/`, `__pycache__/`, `data/raw/*`, and heavy experiment dumps, while preserving reproducibility scripts.

---

## 3. Dataset Audit & Resolution of the 15 vs. 23 Feature Discrepancy

### 3.1 Inventory of Processed Data Files

| File Path | Rows | Columns | Unique Users | Date Range | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/processed/feature_matrix_v1.parquet` | 330,452 | 33 | 1,000 | 2010-01-02 to 2011-05-17 | Primary CERT R4.2 daily behavioral matrix |
| `data/processed/master_behavioral_matrix.parquet` | 330,452 | 17 | 1,000 | 2010-01-02 to 2011-05-17 | Legacy 7-feature count matrix with metadata & OCEAN |
| `data/processed/synthetic_user_day_features.csv` | 1,500 | 7 | 25 | 2025-01-01 to 2025-03-01 | Synthetic smoke-test data only |

### 3.2 Resolution of the 15 vs. 23 Feature Discrepancy

An apparent discrepancy was reported in prior project notes between 15 features and 23 features. Our audit of `data/processed/feature_matrix_v1.parquet` and `src/data_loader.py` resolves this discrepancy completely:

1. **Total Columns in `feature_matrix_v1.parquet`:** 33 columns.
   - **Identifiers (2):** `user`, `day`
   - **Categorical Metadata (3):** `role`, `department`, `functional_unit`
   - **Static Psychometric Traits (5):** `O`, `C`, `E`, `A`, `N` (OCEAN Big-Five personality traits)
   - **Numeric Behavioral & Derived Features (23):** 
     1. `total_logon_activity`
     2. `after_hours_activity`
     3. `after_hours_ratio`
     4. `http_activity_count`
     5. `total_emails`
     6. `avg_sentiment`
     7. `file_activity_count`
     8. `usb_activity_count`
     9. `sentiment_negative_flag`
     10. `sentiment_strong_negative_flag`
     11. `weekday`
     12. `is_weekend`
     13. `login_hour_mean`
     14. `login_hour_std`
     15. `login_hour_range_p90_p10`
     16. `total_logon_activity_z_user`
     17. `http_activity_count_z_user`
     18. `total_emails_z_user`
     19. `file_activity_count_z_user`
     20. `usb_activity_count_z_user`
     21. `sentiment_z_user`
     22. `logon_7d_mean`
     23. `sentiment_30d_std`

2. **Root Cause of Exclusion (23 -> 15):**
   Features 16 through 23 (`*_z_user`, `logon_7d_mean`, `sentiment_30d_std`) were computed across the entire historical sequence or without strict rolling lookback windows. Computing per-user z-scores over the entire dataset causes **temporal data leakage** (future events leak into the historical standardization baseline).
   To enforce scientific rigor and prevent temporal leakage, `src/data_loader.py` was patched with `EXCLUDED_FEATURES` to filter out those 8 features:
   $$23 \text{ features} - 8 \text{ leakage-prone features} = 15 \text{ leakage-free features}$$
3. **Audit Finding:** The 15 numeric features used by the unsupervised models are strictly causally valid at daily prediction time.

---

## 4. Ground-Truth & Answer Key Audit

### 4.1 Multi-Release Contamination in Answer Key
- In `data/reference/answers/insiders.csv`, 191 records span all CERT releases ($r2.0, r3.1, r3.2, r4.1, r4.2, r5.1, r5.2, r6.1, r6.2$).
- The script `src/run_scenario_evaluation.py` previously attempted to match all 191 records against CERT R4.2 anomaly scores without filtering by `dataset == 4.2`.
- In addition, subdirectories `data/reference/answers/r4.2-1/`, `r4.2-2/`, and `r4.2-3/` contain exactly **70 detailed CSV logs** detailing the exact malicious log actions for all 70 malicious users in CERT R4.2 across Scenarios 1, 2, and 3.
- Parsing these 70 files extracts **966 exact ground-truth malicious user-days** across the dataset:
  - Train period ($< 2010-12-18$): 700 malicious user-days across 54 users.
  - Chronological Test period ($\ge 2010-12-18$): 266 malicious user-days across 20 users.
- **Remediation:** We create a dedicated ground-truth mapper (`src/ground_truth.py`) that accurately compiles user-day ground truth exclusively for CERT R4.2, enabling authentic calculation of Precision, Recall, F1, PR-AUC, ROC-AUC, Precision@k, and scenario coverage without leakage.

---

## 5. Model, Calibration & Drift Audit

### 5.1 Anomaly Models (`src/models.py`)
- **Isolation Forest:** Correctly configured with $n\_estimators=200$, random seed 42. It correctly negates sklearn's `decision_function` so that higher values indicate higher anomaly risk.
- **Autoencoder:** Keras-based 4-layer autoencoder with StandardScaler fitted strictly on training data. Anomaly score is mean squared reconstruction error ($\text{MSE}$).
- **Score Direction Consistency:** Both models produce higher raw scores for higher anomaly intensity.

### 5.2 Score Calibration & Late Fusion (`src/calibration.py`)
- Maps raw scores to empirical percentiles $[0, 1]$ using training/reference cumulative distribution functions.
- Fuses calibrated scores via equal-weight mean late fusion:
  $$z_{u,d} = \frac{1}{2}\left(c^{(IF)}_{u,d} + c^{(AE)}_{u,d}\right)$$

### 5.3 Drift & Adaptive Calibration (`src/drift.py`)
- Evaluates population shift across rolling 7-day batches against a 56-day reference window using standardized mean shift.
- Sequential adaptation logic correctly scores each test batch **before** the batch is incorporated into future reference windows, avoiding future leakage.
- Comparing fixed baseline vs continuous adaptive vs drift-triggered adaptation confirms that drift-triggered recalibration reduces alert churn while responding to actual shifts.

---

## 6. Explainability & REA Saturation Audit

### 6.1 SHAP Explanations (`src/explainability.py`)
- Uses `shap.KernelExplainer` with a representative background sample from the training set.
- Explains the Isolation Forest anomaly scoring function.
- Successfully explains top anomalous user-days and generates aggregate feature importance (top drivers: `after_hours_ratio`, `after_hours_activity`, `file_activity_count`).

### 6.2 REA Saturation Diagnosis (`src/rea.py` & `src/diagnose_rea.py`)
- **Severe Defect Identified:** In `rea_risk_level_summary.csv`, REA was reported as $1.0000$ across all risk groups (Low, Medium, High).
- **Mathematical Cause of Saturation:**
  The original formula checked whether `abs(values[i, indices]) >= 1.0` for top-k attributed features. For any anomalous user-day flagged by the detector, virtually all top-attributed features already have normalized deviations $\ge 1.0$ (or unstandardized counts $\ge 1$). Therefore, $100\%$ of the attribution mass belonged to features with value $\ge 1.0$, resulting in an uninformative $REA = 1.0$ saturation.
- **Scientific Solution:**
  Redefine and validate REA with a principled, bounded formulation:
  1. Directional alignment: Do positive SHAP attributions correspond to positive deviations in risk features?
  2. Proportional risk-explanation consistency: Weighted correlation between relative feature extremeness and normalized attribution magnitude.
  3. Continuous alignment score in $[0, 1]$ with verified dispersion across low, medium, and high risk tiers, supplemented by shuffled-attribution baseline controls.

---

## 7. Streamlit Dashboard Audit (`dashboard/app.py`)

- **Current State:** A single-file script of only 41 lines.
- **Defects:**
  - Hardcoded to read `experiments/results/scored_user_days.csv` (which contained only 450 synthetic rows).
  - Completely ignored the 90,598 CERT R4.2 test results, the Autoencoder + Isolation Forest fair comparison, drift logs, SHAP attributions, REA sensitivity, and scenario evaluations.
  - Lacked the dark cybersecurity theme shown in the user's reference screenshot (`media_1793292322714_bf85265e.png` - "EasyAccess Management Console" / "Behavior Analysis").
  - Did not implement the required 7-page structure requested in Section 11 of the master prompt.
- **Remediation Plan:** Rebuild `dashboard/app.py` with multi-page navigation, custom CSS matching the sleek dark cybersecurity theme, and interactive views loading real experiment artifacts with graceful empty states and synthetic indicators.

---

## 8. Summary of Deficiencies, Severity, and Prioritized Fixes

| ID | Issue Description | Severity | Impact | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Uninitialized Git repository | Medium | Risk of untracked changes | `git init` executed, initial commit created |
| **D2** | Answer-key evaluation parsed non-R4.2 releases | High | Invalid scenario coverage counts | Build `src/ground_truth.py` strictly for CERT R4.2 (70 insiders, 966 malicious user-days) |
| **D3** | REA metric saturated at 1.0 | High | Ineffective research metric | Implement calibrated directional alignment & continuous alignment score with baseline controls |
| **D4** | Dashboard disconnected from CERT R4.2 results | High | Demonstration used 450 synthetic rows | Redesign dashboard to display real CERT R4.2 outputs across 7 structured pages |
| **D5** | Dashboard aesthetic mismatched reference image | Medium | Substandard UI / research presentation | Apply modern dark cybersecurity styling (navy/teal, metric cards, styled data tables) |
| **D6** | Tests implemented as standalone scripts | Medium | Automated testing (`unittest`/`pytest`) failed | Build structured unit tests in `tests/` with deterministic synthetic fixtures |
| **D7** | Missing end-to-end experiment runner | Medium | Fragmented execution steps | Build unified `src/experiment_runner.py` with CLI flags for reproducibility |

---

## 9. File-by-File Change Plan

1. **`reports/PROJECT_AUDIT.md`**: Complete system audit document (this file).
2. **`reports/IMPLEMENTATION_PLAN.md`**: Staged engineering and research plan.
3. **`reports/DATASET_MANIFEST.md`**: Traceable dataset provenance and feature dictionary.
4. **`src/ground_truth.py`**: Clean parser and user-day label builder for CERT R4.2 (70 insider files, 966 days).
5. **`src/rea.py`**: Improved, mathematically defensible, bounded REA metric with directional consistency, continuous alignment, and shuffled baseline diagnostics.
6. **`src/evaluation.py`**: Enhanced metrics module supporting Precision, Recall, F1, PR-AUC, ROC-AUC, FPR, TPR, and scenario-level coverage.
7. **`src/run_scenario_evaluation.py`**: Updated scenario evaluation using verified R4.2 labels.
8. **`src/run_rea_experiment.py`**: Experiment runner for REA with sensitivity and baseline comparison.
9. **`src/experiment_runner.py`**: Master orchestration script for running baseline, drift, SHAP, REA, and evaluation pipelines.
10. **`tests/test_data_loader.py`, `tests/test_models.py`, `tests/test_drift.py`, `tests/test_rea.py`, `tests/test_evaluation.py`**: Comprehensive suite of fast, isolated unit tests.
11. **`dashboard/app.py` & components**: Full 7-page Streamlit application matching the reference screenshot aesthetic.
12. **`README.md`**: Thoroughly updated documentation with PowerShell run commands, findings, and research limitations.
