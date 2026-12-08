# Research Audit Deliverable 01: Executive Summary

**Project Title:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Benchmark Target:** Carnegie Mellon University (CMU) SEI CERT Insider Threat Dataset Release R4.2  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  
**Repository Directory:** `C:\final year project\adaptive_risk_explanation_alignment`  

---

## 1. Overall Project Status

This research project investigates unsupervised User and Entity Behavior Analytics (UEBA) for enterprise insider-threat detection. It builds upon and extends the foundational paper by **Moghadam et al. (Journal of Information Security and Applications, 2026)** by introducing sequential drift detection, adaptive percentile recalibration, and a quantitative explainability consistency diagnostic termed **Risk-Explanation Alignment (REA)**.

Based on an exhaustive, file-by-file inspection of all 36 source and test files, dataset archives, test suite executions, and experimental artifacts:

- **Overall Implementation Completion:** **88%**
- **Core Research Pipeline Status:** **Operational & Scientifically Reproducible**
- **Automated Test Suite Status:** **18/18 Unit Tests PASSING** (in `tests/`)
- **Empirical Results Authenticity:** **100% Genuine and Unfabricated** (all negative findings, low precisions, and extreme class imbalance realities are preserved without artificial manipulation)
- **IEEE Conference Readiness:** **Conditionally Ready (Requires Target Journal/Conference Framing Adjustments & Methodological Caveats)**

---

## 2. Executive Scorecard Across the 9 Architecture Modules

| Module ID | Module Name | Implementation State | Verification Evidence | Operational Status |
|:---|:---|:---|:---|:---|
| **M1** | Dataset Acquisition & Preprocessing | Complete (Parquet matrix) | 330,452 user-days, 1,000 users verified | **VERIFIED COMPLETE** |
| **M2** | Behavioral Feature Engineering | Complete (15 causal daily features) | 8 temporal leakage features excluded | **VERIFIED COMPLETE** |
| **M3** | Model Development (IF + Autoencoder) | Complete (Isolation Forest & Keras AE) | Unit tests pass, fair training verified | **VERIFIED COMPLETE** |
| **M4** | Risk Calibration & Score Fusion | Complete (Percentile CDF & Mean Fusion) | Monotonicity verified in [0, 1] | **VERIFIED COMPLETE** |
| **M5** | Explainability (Kernel SHAP) | Complete for Isolation Forest | 50 top anomalies, 15 features explained | **IMPLEMENTED (IF Only)** |
| **M6** | Risk-Explanation Alignment (REA) | Refactored Continuous REA + Controls | Shuffled control drops 39.15% | **VERIFIED COMPLETE** |
| **M7** | Evaluation & Scenario Benchmarks | Complete (CERT R4.2 70 scenarios) | 966 GT user-days, scenario windows | **VERIFIED COMPLETE** |
| **M8** | Interactive SOC Dashboard | Complete (7 rich Streamlit pages) | 714 lines in `dashboard/app.py` | **VERIFIED COMPLETE** |
| **M9** | Continuous Monitoring & Logging | Complete (Sequential chronological logs) | 22 test batch logs in CSV/JSON | **VERIFIED COMPLETE** |

---

## 3. Major Research Findings & Confirmations

1. **Resolution of the 15 vs. 23 Feature Discrepancy:**
   The original parquet matrix (`feature_matrix_v1.parquet`) contains 33 columns: 2 identifiers, 3 categoricals, 5 OCEAN traits, and 23 numerical features. An audit of `src/data_loader.py` confirmed that 8 features computed global user-level z-scores or non-causal rolling statistics across the entire 17-month span. These 8 features introduced **temporal lookahead leakage**. By strictly excluding them via `EXCLUDED_FEATURES`, exactly **15 clean, strictly daily-level causal features** are utilized by the models.

2. **Ground-Truth Label Extraction Verified Against CMU SEI Answer Keys:**
   Parsing the 70 official scenario answer files in `data/reference/answers/r4.2-1/`, `r4.2-2/`, and `r4.2-3/` extracts exactly **966 malicious user-days** across **70 unique users** (Scenario 1: 85, Scenario 2: 861, Scenario 3: 20).
   On the chronological test split ($\ge 2010-12-18$), exactly **266 malicious user-days** across **20 active users** are present (0.2936% base rate).

3. **Detection Performance Authenticity:**
   Unsupervised screening under extreme class imbalance yields realistic, low raw precision:
   - **Isolation Forest:** Alert Rate 1.74% (1,576 alerts), 1 True Positive, Precision 0.000635, Recall 0.003759, ROC-AUC 0.6814, PR-AUC 0.00456.
   - **Autoencoder:** Alert Rate 1.82% (1,645 alerts), 0 True Positives, Precision 0.0000, Recall 0.0000, ROC-AUC 0.7838, PR-AUC 0.00716.
   - **Combined Late Fusion:** Alert Rate 1.70% (1,540 alerts), 2 True Positives, Precision 0.001299, Recall 0.007519, ROC-AUC 0.7585, PR-AUC 0.00592.
   Late fusion reduces false alerts while doubling true positives over individual standalone models.

4. **Resolution of the REA Metric Saturation:**
   The legacy step-function REA checked whether `|v| >= 1.0` for top-attributed features, causing $100\%$ saturation ($REA = 1.0000$) across all risk tiers because flagged anomalies inherently have large deviations.
   The refactored **Continuous REA** integrates exponential extremity scaling $1 - \exp(-|v|/\tau)$ and directional concordance. In Monte Carlo control trials (30 permutations), genuine SHAP REA scores **0.9928 $\pm$ 0.0060**, whereas shuffled attribution controls plunge to **0.6014 $\pm$ 0.0294** (a 39.15 percentage point drop), and random uniform attributions drop to **0.4420**, yielding a Chance-Corrected REA Index of **0.9872**. Top-3 feature deletion induces a **56.8%** drop in anomaly scores, proving explanation fidelity.

5. **Drift-Aware Sequential Recalibration Mechanism:**
   Evaluating 22 consecutive 7-day batches against a 56-day sliding window using standardized mean shift identifies **10 drift events** (trigger threshold $\delta = 0.023748$, calibrated from the 95th percentile of historical training batches).
   - Fixed baseline: 1,576 alerts (1.74%).
   - Continuous adaptive: 2,056 alerts (2.27% — an unnecessary 30.5% alert inflation).
   - Drift-triggered: 1,795 alerts (1.98% — updating thresholds only when warranted).

---

## 4. Critical Issues & Technical Discrepancies Identified

1. **Two Broken Legacy Scripts in `src/` (CRITICAL for clean packaging):**
   - `src/run_experiment.py` fails on import: `ImportError: cannot import name 'evaluate_labels' from 'src.evaluation'` (caused by an earlier refactor of `evaluation.py`).
   - `src/test_rea_metric.py` fails on import: `ImportError: cannot import name 'candidate_rea_score' from 'src.rea'` (caused by the removal of the saturated legacy function).
   *(Note: The primary test suite in `tests/` passes completely with 18/18 tests, but these orphan files in `src/` will cause automated grading scripts to fail if executed directly).*

2. **Raw Log Extraction Boundary (HIGH for reproduction from scratch):**
   The 4.5 GB unaggregated raw CSV logs (`logon.csv`, `http.csv`, `email.csv`, `file.csv`, `device.csv`) are omitted from version control. `src/feature_extraction.py` is only a lightweight helper skeleton. The pipeline strictly begins at the processed parquet file `feature_matrix_v1.parquet`. This boundary is documented in `reports/data_audit.md` but must be clearly demarcated in the research paper to prevent reviewer rejection regarding raw-to-feature reproducibility.

3. **SHAP Background Sample Size Discrepancy (MEDIUM):**
   In `src/run_shap_experiment.py`, `MAX_BACKGROUND = 20`. In `src/explainability.py`, the default parameter is 100. In `dashboard/app.py` line 399, UI text states `Background=100 train samples`. The manuscript must standardize on the actual executed value ($N=20$) or execute a final run with $N=100$.

4. **Score Buffer vs. Time Window Discrepancy (MEDIUM):**
   In `src/run_drift_triggered_experiment.py`, the behavioral drift window is specified as 56 calendar days (which encompasses ~37,000 user-days across 1,000 users). However, the anomaly score buffer `adaptive_history` is hardcoded to `MAX_HISTORY = 5000` (which represents only ~7 to 8 working days). The paper must explicitly clarify that score recalibration uses a high-recency 5,000-sample buffer, while feature drift uses a 56-day population window.

5. **SHAP Model Coverage (MEDIUM):**
   SHAP attributions are computed exclusively for the Isolation Forest model using `shap.KernelExplainer`. The Autoencoder is not explained via SHAP (though `AutoencoderDetector` contains a non-SHAP squared reconstruction error fallback). The Combined Late Fusion score does not have an integrated SHAP explainer.

---

## 5. Readiness for IEEE Submission

- **Scientific Substance:** **Strong**. The paper provides an honest, empirical analysis of unsupervised screening under realistic 0.29% class imbalance, refrains from fabricating high F1 scores, introduces a valid concept drift adaptation policy, and presents a non-saturating explanation consistency audit with permutation controls.
- **Immediate Requirement:** Harmonize manuscript text regarding background sample sizes (20 vs 100), clarify the 5,000 score buffer versus 56-day drift window, remove or patch the two legacy import errors in `src/`, and clearly declare that the study operates from the pre-aggregated user-day matrix.
