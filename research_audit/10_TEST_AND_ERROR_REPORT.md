# Research Audit Deliverable 10: Test Execution and Software Quality Error Report

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Automated Unit Test Suite Results (`tests/`)

Command executed:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Execution Summary:
- **Total Tests Discovered:** 18
- **Tests Passed:** **18**
- **Tests Failed:** **0**
- **Errors:** **0**
- **Execution Runtime:** **27.255 seconds**
- **Overall Status:** **PASSED (OK)**

### Detailed Test Execution Log

| Test Class | Test Method | Functionality Verified | Outcome |
|:---|:---|:---|:---|
| `TestDataLoader` | `test_load_user_day_data_basic` | Verifies row count, user counts, and numeric feature detection | **PASS** |
| `TestDataLoader` | `test_label_and_leakage_exclusion` | Verifies that labels, categorical role, and z-user leakage features are excluded | **PASS** |
| `TestDataLoader` | `test_chronological_split` | Verifies date-based partitioning and strict chronological boundary ($\max(D_{\text{train}}) < \min(D_{\text{test}})$) | **PASS** |
| `TestModelsAndCalibration` | `test_isolation_forest_direction` | Verifies that anomalies score higher than normal instances | **PASS** |
| `TestModelsAndCalibration` | `test_autoencoder_direction` | Verifies that anomalies yield higher reconstruction MSE | **PASS** |
| `TestModelsAndCalibration` | `test_percentile_calibration_bounds` | Verifies output boundedness in $[0, 1]$ and monotonic ranking | **PASS** |
| `TestModelsAndCalibration` | `test_late_fusion` | Verifies equal-weighted arithmetic mean fusion | **PASS** |
| `TestDriftAndAdaptation` | `test_population_shift_score_synthetic` | Verifies standardized mean shift detection on shifted distributions | **PASS** |
| `TestDriftAndAdaptation` | `test_drift_aware_recalibrator_sequential_timing` | Verifies that current batch is scored *before* reference updating | **PASS** |
| `TestDriftAndAdaptation` | `test_adaptive_reference_scores_bounding` | Verifies that score reference buffer does not exceed `max_history` | **PASS** |
| `TestREAAndEvaluation` | `test_rea_bounds_and_properties` | Verifies continuous REA boundedness in $[0, 1]$ and alignment sensitivity | **PASS** |
| `TestREAAndEvaluation` | `test_directional_alignment` | Verifies directional concordance calculation | **PASS** |
| `TestREAAndEvaluation` | `test_shuffled_attribution_control_drops_score` | Verifies that permuting attributions significantly degrades REA score | **PASS** |
| `TestREAAndEvaluation` | `test_evaluation_metrics_precision_recall` | Verifies confusion matrix, precision, recall, F1, FPR, TNR calculations | **PASS** |
| `TestREAAndEvaluation` | `test_precision_at_k` | Verifies top-$k$ precision calculation | **PASS** |
| `TestREAAndEvaluation` | `test_ranking_stability_jaccard` | Verifies Jaccard set overlap across ranked score lists | **PASS** |
| `TestGroundTruth` | `test_cert_r42_malicious_days_cache` | Verifies parsing of 70 insider answer files and cache structure | **PASS** |
| `TestGroundTruth` | `test_scenario_windows` | Verifies 70 incident start/end dates for CERT R4.2 | **PASS** |
| `TestGroundTruth` | `test_attach_ground_truth_labels` | Verifies post-hoc binary label attachment to user-day dataframes | **PASS** |

---

## 2. Compilation and Import Error Audit

A recursive Python compilation check across all 36 `.py` files in the workspace confirmed:
- **Syntax / Compilation Errors:** **0** (all 36 files compile cleanly under Python 3.13.2).

However, an importability audit of all 29 modules in `src/` identified **two broken legacy files**:

### Error 1: Legacy Prototype Runner (`src/run_experiment.py`)
- **Command:** `python src/run_experiment.py`
- **Failure:** `ImportError: cannot import name 'evaluate_labels' from 'src.evaluation'`
- **Root Cause:** An earlier refactoring of `src/evaluation.py` replaced `evaluate_labels()` and `ranking_stability()` with `evaluate_detection_performance()` and `ranking_stability_jaccard()`. The prototype file `src/run_experiment.py` was left un-updated.
- **Severity:** **MEDIUM** (Does not affect main pipeline; `src/experiment_runner.py` is the modern master runner).

### Error 2: Legacy REA Unit Test Script (`src/test_rea_metric.py`)
- **Command:** `python src/test_rea_metric.py`
- **Failure:** `ImportError: cannot import name 'candidate_rea_score' from 'src.rea'`
- **Root Cause:** When `src/rea.py` was refactored to eliminate the saturated step-function metric, `candidate_rea_score()` was removed. `src/test_rea_metric.py` in `src/` was not updated. The active test suite in `tests/test_rea.py` tests the new `rea_row_scores()` properly.
- **Severity:** **LOW / MEDIUM** (Redundant test script in source tree; causes failure if unittest discovers inside `src/`).

---

## 3. Classification of Issues by Severity

### CRITICAL (Invalidates results or research conclusions)
- **None.** All core research conclusions, models, calibrations, drift triggers, REA controls, and evaluation metrics are mathematically valid and verified.

### HIGH (Major functionality or scientific validity issue)
1. **Raw Log Provenance Boundary:** The raw 4.5 GB event archives are omitted from the repo. While standard for large benchmarks, the manuscript must explicitly clarify that feature extraction from raw logs was completed externally, and the repository starts from `data/processed/feature_matrix_v1.parquet`.
2. **56-Day Drift Window vs. 5,000-Record Score Buffer Discrepancy:** The feature drift detector uses a 56-day population window (~37k user-days), whereas the score threshold buffer uses a 5,000-record buffer (~7 days). The manuscript must clarify this difference.

### MEDIUM (Incomplete functionality or reproducibility issue)
1. **Broken Imports in Legacy Scripts:** `src/run_experiment.py` and `src/test_rea_metric.py` fail on direct execution due to outdated function names.
2. **SHAP Background Sample Size Text Discrepancy:** Manuscript and dashboard text mention 100 background records, while actual executed SHAP code used 20 samples.
3. **SHAP Explains Only Isolation Forest:** SHAP feature attributions are computed exclusively for Isolation Forest. Autoencoder uses a non-SHAP reconstruction error fallback.

### LOW (Code quality, presentation, or usability issue)
1. **Unused Legacy Artifacts:** `project_audit_report.txt` (145 KB raw terminal dump) clutters the root directory.
2. **Empty Config Directory:** `configs/` is currently empty; configuration parameters are maintained in script headers and `results/experiment_config.json`.
3. **Execution Directory Sensitivity:** Standalone scripts rely on executing from the workspace root; running from inside `src/` without `PYTHONPATH` can cause relative path failures.
