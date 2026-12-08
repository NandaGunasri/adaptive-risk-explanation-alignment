# Research Audit Deliverable 02: Complete Project Structure & File Inventory

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Workspace Root:** `C:\final year project\adaptive_risk_explanation_alignment`  

---

## 1. Complete Project Directory Tree

```
adaptive_risk_explanation_alignment/
├── .gitignore                                  (148 bytes)
├── README.md                                   (12,522 bytes)
├── requirements.txt                            (114 bytes)
├── project_audit_report.txt                    (145,126 bytes - Legacy PowerShell dump)
├── artifacts/
│   ├── keras/
│   │   └── keras.json                          (29 bytes)
│   └── matplotlib/
│       └── fontlist-v3.11.0.json               (109,796 bytes)
├── configs/                                    (Empty directory)
├── dashboard/
│   └── app.py                                  (28,930 bytes, 714 lines - Streamlit SOC Console)
├── data/
│   ├── processed/
│   │   ├── cert_r42_ground_truth_user_days.csv (21,275 bytes, 967 lines)
│   │   ├── feature_matrix_v1.parquet           (9,578,896 bytes - 330,452 rows × 33 cols)
│   │   ├── master_behavioral_matrix.parquet    (2,895,314 bytes - 330,452 rows × 17 cols)
│   │   ├── synthetic_user_day_features.csv     (58,761 bytes - Smoke test data)
│   │   └── README.txt                          (73 bytes)
│   ├── raw/
│   │   └── README.txt                          (88 bytes - External raw log notice)
│   └── reference/
│       └── answers/                            (CERT scenario answer files)
│           ├── insiders.csv                    (13,792 bytes - All releases r2 to r6.2)
│           ├── license.txt                     (3,923 bytes)
│           ├── readme.txt                      (2,642 bytes)
│           ├── r2.csv, r3.1-*, r3.2-*, r4.1-*  (Legacy multi-release answer keys)
│           ├── r4.2-1/                         (30 CSV logs for Scenario 1 actors)
│           ├── r4.2-2/                         (30 CSV logs for Scenario 2 actors)
│           ├── r4.2-3/                         (10 CSV logs for Scenario 3 actors)
│           └── r5.1-*, r5.2-*, r6.1-*, r6.2-*  (Other CERT release answer files)
├── experiments/
│   └── results/                                (Legacy results cache)
│       ├── ae_if_fair_anomaly_scores.csv       (17,645,248 bytes)
│       ├── ae_if_fair_comparison.csv           (390 bytes)
│       ├── ae_if_fair_experiment_summary.json  (1,275 bytes)
│       ├── cert_r42_model_evaluation.csv       (729 bytes)
│       ├── drift_triggered_anomaly_scores.csv  (10,161,718 bytes)
│       ├── drift_triggered_batch_log.csv       (3,650 bytes)
│       ├── drift_triggered_comparison.csv      (659 bytes)
│       ├── drift_triggered_summary.json        (2,344 bytes)
│       ├── feature_deletion_fidelity.csv       (241 bytes)
│       ├── historical_drift_calibration.csv    (1,876 bytes)
│       ├── injected_anomaly_results.csv        (852 bytes)
│       ├── rea_control_comparison.csv          (463 bytes)
│       ├── rea_risk_level_summary.csv          (601 bytes)
│       ├── rea_row_scores.csv                  (11,969 bytes)
│       ├── rea_sensitivity.csv                 (541 bytes)
│       ├── scenario_window_evaluation.csv      (5,275 bytes)
│       ├── scenario_window_summary.csv         (213 bytes)
│       ├── seed_reproducibility.csv            (367 bytes)
│       ├── seed_reproducibility_summary.csv    (272 bytes)
│       ├── shap_explanations.csv               (82,557 bytes)
│       └── shap_feature_importance.csv         (628 bytes)
├── reports/
│   ├── DATASET_MANIFEST.md                     (7,429 bytes - Feature provenance dictionary)
│   ├── data_audit.md                           (4,320 bytes - Audit of parquet matrices)
│   ├── EXPERIMENT_RESULTS.md                   (5,783 bytes - Comprehensive tabular logs)
│   ├── IMPLEMENTATION_PLAN.md                  (6,020 bytes - Architecture staging plan)
│   ├── PROJECT_AUDIT.md                        (13,624 bytes - Technical audit report)
│   ├── REA_VALIDATION.md                       (6,597 bytes - REA formulation & controls)
│   └── RESEARCH_PAPER.md                       (17,490 bytes - Full IEEE-style manuscript)
├── results/                                    (Primary publication output directory)
│   ├── batch_metrics.csv                       (3,650 bytes)
│   ├── drift_sensitivity.csv                   (1,014 bytes)
│   ├── drift_sensitivity_batches.csv           (13,386 bytes)
│   ├── experiment_config.json                  (923 bytes)
│   ├── experiment_metrics.csv                  (729 bytes)
│   ├── feature_deletion_fidelity.csv           (241 bytes)
│   ├── injected_anomaly_results.csv            (852 bytes)
│   ├── rea_control_comparison.csv              (463 bytes)
│   ├── rea_metrics.csv                         (318 bytes)
│   ├── rea_risk_level_summary.csv              (601 bytes)
│   ├── rea_row_scores.csv                      (11,969 bytes)
│   ├── rea_sensitivity.csv                     (541 bytes)
│   ├── seed_reproducibility.csv                (367 bytes)
│   ├── seed_reproducibility_summary.csv        (272 bytes)
│   └── figures/                                (Publication plots)
│       ├── fig1_roc_pr_curves.pdf / .png       (ROC and PR curves on test set)
│       ├── fig2_drift_and_threshold_trajectory.pdf / .png (Population shift & thresholds)
│       ├── fig3_rea_control_distributions.pdf / .png (Genuine vs Shuffled controls)
│       ├── fig4_drift_sensitivity_curve.pdf / .png (Sensitivity across cutoffs)
│       └── fig5_feature_deletion_fidelity.pdf / .png (Score drops upon masking)
├── src/                                        (Core source code and experiment scripts)
│   ├── __init__.py                             (0 bytes)
│   ├── audit_dataset.py                        (1,566 bytes - Parquet inspection tool)
│   ├── calibrate_drift.py                      (2,291 bytes - Training drift cutoff estimator)
│   ├── calibration.py                          (1,026 bytes - PercentileCalibrator & fusion)
│   ├── data_loader.py                          (4,005 bytes - Parquet loader & date split)
│   ├── diagnose_rea.py                         (2,864 bytes - Saturated REA diagnosis)
│   ├── drift.py                                (5,175 bytes - DriftAwareRecalibrator engine)
│   ├── evaluation.py                           (4,205 bytes - Precision, Recall, AUC, Jaccard)
│   ├── experiment_runner.py                    (2,662 bytes - Master orchestrator CLI)
│   ├── explainability.py                       (4,134 bytes - Kernel SHAP explainer)
│   ├── feature_extraction.py                   (2,173 bytes - Event aggregation template)
│   ├── generate_publication_figures.py         (10,239 bytes - Matplotlib vector generator)
│   ├── ground_truth.py                         (4,938 bytes - CERT R4.2 answer key parser)
│   ├── inspect_dataset.py                      (862 bytes - Quick dataset inspection)
│   ├── models.py                               (3,075 bytes - IsolationForest & Autoencoder)
│   ├── rea.py                                  (8,349 bytes - Continuous REA & diagnostics)
│   ├── run_cert_ae_if_experiment.py            (7,585 bytes - Fair baseline comparison runner)
│   ├── run_cert_experiment.py                  (15,478 bytes - Extended detector script)
│   ├── run_controlled_injection_experiment.py  (7,718 bytes - 5 synthetic anomaly tests)
│   ├── run_drift_sensitivity_experiment.py     (6,817 bytes - Drift parameter grid)
│   ├── run_drift_triggered_experiment.py       (9,902 bytes - Drift adaptation policy test)
│   ├── run_experiment.py                       (5,701 bytes - Legacy prototype runner [BROKEN IMPORT])
│   ├── run_rea_experiment.py                   (10,671 bytes - REA controls & deletion test)
│   ├── run_scenario_evaluation.py              (6,095 bytes - CERT R4.2 window evaluation)
│   ├── run_seed_reproducibility.py             (5,370 bytes - Multi-seed 42, 100, 2026 test)
│   ├── run_shap_direction_analysis.py          (3,403 bytes - Concordance check)
│   ├── run_shap_experiment.py                  (3,957 bytes - SHAP generation runner)
│   ├── test_drift.py                           (1,445 bytes - Standalone drift smoke test)
│   ├── test_explainability.py                  (1,882 bytes - Standalone SHAP smoke test)
│   └── test_rea_metric.py                      (1,332 bytes - Legacy REA test [BROKEN IMPORT])
└── tests/                                      (Formal automated unit test suite)
    ├── test_data_loader.py                     (2,810 bytes - Tests split, schema, leakage)
    ├── test_drift.py                           (2,790 bytes - Tests sequential timing, drift)
    ├── test_ground_truth.py                    (1,520 bytes - Tests R4.2 answer parsing)
    ├── test_models.py                          (2,240 bytes - Tests score direction, calibration)
    └── test_rea.py                             (3,105 bytes - Tests continuous REA bounds)
```

---

## 2. Source-File Inventory & Responsibility Matrix

| File Path | Responsibility | Important Functions / Classes | Called By | Verification Status |
|:---|:---|:---|:---|:---|
| `src/data_loader.py` | Loads Parquet/CSV data, enforces chronological date-based split, and excludes 8 leakage features. | `load_user_day_data()`, `chronological_split()`, `EXCLUDED_FEATURES` | All experiment runners, test suite, dashboard | **VERIFIED OPERATIONAL** |
| `src/ground_truth.py` | Parses 70 official CERT R4.2 scenario CSVs, extracts 966 malicious user-days, and maps scenario windows. | `get_cert_r42_malicious_user_days()`, `get_cert_r42_scenario_windows()`, `attach_ground_truth_labels()` | `run_scenario_evaluation.py`, `run_drift_triggered_experiment.py`, `test_ground_truth.py` | **VERIFIED OPERATIONAL** |
| `src/models.py` | Defines unsupervised detectors: scikit-learn Isolation Forest and Keras 4-layer Autoencoder. | `AutoencoderDetector`, `IsolationForestDetector`, `feature_reconstruction_contributions()` | `run_cert_ae_if_experiment.py`, `run_seed_reproducibility.py`, `test_models.py` | **VERIFIED OPERATIONAL** |
| `src/calibration.py` | Maps raw anomaly scores to $[0, 1]$ empirical cumulative percentiles and computes equal-weighted late fusion. | `PercentileCalibrator.fit()`, `PercentileCalibrator.transform()`, `late_fusion()` | `run_cert_ae_if_experiment.py`, `test_models.py`, `models.py` | **VERIFIED OPERATIONAL** |
| `src/drift.py` | Computes standardized population shift and manages sequential chronological recalibration buffers. | `population_shift_score()`, `adaptive_reference_scores()`, `adaptive_risk_threshold()`, `DriftAwareRecalibrator` | `run_drift_triggered_experiment.py`, `test_drift.py` | **VERIFIED OPERATIONAL** |
| `src/explainability.py`| Wraps `shap.KernelExplainer` for Isolation Forest decision function explanations. | `explain_isolation_forest()` | `run_shap_experiment.py`, `test_explainability.py` | **VERIFIED OPERATIONAL** |
| `src/rea.py` | Formulates continuous, bounded REA metric, directional concordance, and Monte Carlo permutation controls. | `rea_row_scores()`, `compute_directional_alignment()`, `evaluate_rea_diagnostics()` | `run_rea_experiment.py`, `tests/test_rea.py` | **VERIFIED OPERATIONAL** |
| `src/evaluation.py` | Computes Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, and Precision@k. | `evaluate_detection_performance()`, `precision_at_k()`, `ranking_stability_jaccard()` | All scenario evaluation and benchmark runners | **VERIFIED OPERATIONAL** |
| `src/experiment_runner.py` | CLI master orchestrator executing baseline, drift, SHAP, REA, and evaluation stages reproducibly. | `main()`, `run_stage()` | User CLI entry point | **VERIFIED OPERATIONAL** |
| `src/run_cert_ae_if_experiment.py` | Trains IF and AE on 70% chronological split and generates fair calibrated baseline predictions. | `main()` | `experiment_runner.py --baseline` | **VERIFIED OPERATIONAL** |
| `src/run_drift_triggered_experiment.py` | Evaluates 22 test batches under Fixed, Continuous, and Drift-Triggered policies. | `main()`, `percentile_scores()` | `experiment_runner.py --drift` | **VERIFIED OPERATIONAL** |
| `src/run_shap_experiment.py` | Computes SHAP attributions for top 50 test anomaly records using training background. | `main()` | `experiment_runner.py --shap` | **VERIFIED OPERATIONAL** |
| `src/run_rea_experiment.py` | Evaluates continuous REA, 30 shuffled trials, random controls, and feature-deletion fidelity. | `run_full_rea_evaluation()` | `experiment_runner.py --rea` | **VERIFIED OPERATIONAL** |
| `src/run_scenario_evaluation.py` | Computes post-hoc detection metrics and scenario window coverage across 70 CERT R4.2 insiders. | `main()` | `experiment_runner.py --eval` | **VERIFIED OPERATIONAL** |
| `src/run_seed_reproducibility.py` | Multi-seed stability runner evaluating seeds 42, 100, and 2026 for IF, AE, and Fusion. | `run_reproducibility()` | Standalone script | **VERIFIED OPERATIONAL** |
| `src/run_controlled_injection_experiment.py` | Evaluates drift detection and adaptation across 5 synthetic controlled shift scenarios. | `run_controlled_injection_study()` | Standalone script | **VERIFIED OPERATIONAL** |
| `src/run_drift_sensitivity_experiment.py` | Evaluates drift cutoff grid ($\delta \in [0.015, 0.05]$) across test batches. | `run_drift_sensitivity()` | Standalone script | **VERIFIED OPERATIONAL** |
| `src/generate_publication_figures.py` | Generates 300-DPI publication figures (Fig 1 through Fig 5) in PDF and PNG. | `generate_all_figures()` | Standalone script | **VERIFIED OPERATIONAL** |
| `src/calibrate_drift.py` | Derives drift threshold $\delta = 0.023748$ from 42 historical training batches. | Script body | Historical derivation tool | **VERIFIED OPERATIONAL** |
| `src/run_experiment.py` | Early legacy prototype script. | `main()`, `make_synthetic()` | Disconnected | **FAILED (ImportError: evaluate_labels)** |
| `src/test_rea_metric.py` | Early test script written for legacy saturated REA. | `main()` | Disconnected | **FAILED (ImportError: candidate_rea_score)** |
| `dashboard/app.py` | 7-page interactive SOC UEBA management console built with Streamlit. | Streamlit application body | User UI entry point | **VERIFIED OPERATIONAL** |

---

## 3. Identification of Entry Points

1. **Master Research CLI Entry Point:**  
   `python src/experiment_runner.py --all`  
   Executes baseline training, drift recalibration, SHAP attribution, REA diagnostics, and CERT scenario evaluation in sequence.

2. **Interactive SOC Dashboard Entry Point:**  
   `streamlit run dashboard/app.py`  
   Launches the multi-page visualization and operational console.

3. **Automated Test Suite Entry Point:**  
   `python -m unittest discover -s tests -p "test_*.py" -v`  
   Executes all 18 formal unit tests.

4. **Publication Figure Generation Entry Point:**  
   `python src/generate_publication_figures.py`  
   Generates Figs 1 to 5 in vector PDF and raster PNG formats inside `results/figures/`.

---

## 4. Dependencies and Environment Audit

From `requirements.txt` and active virtual environment `.venv` (Python 3.13.2):
- `numpy==2.5.4`
- `pandas==3.1.0`
- `scikit-learn==1.9.1`
- `tensorflow==2.21.0` / `keras==3.15.1`
- `shap==0.54.1`
- `streamlit==1.66.1`
- `pyarrow==26.0.0`
- `matplotlib==3.11.2`

All dependencies are installed in `.venv` and verified functional.

---

## 5. Unused, Duplicate, or Suspicious Files

1. **`project_audit_report.txt` (145 KB):**  
   A raw, unformatted PowerShell execution transcript from October 29, 2026. It contains redundant log dumps and should be archived or deleted to keep the repository clean.
2. **`src/run_experiment.py` (5.7 KB):**  
   An outdated prototype script that attempts to import non-existent functions `evaluate_labels` and `ranking_stability` from `src/evaluation.py`.
3. **`src/test_rea_metric.py` (1.3 KB):**  
   An unmaintained test script in `src/` that attempts to import `candidate_rea_score` (the legacy saturated formula). Formal unit tests in `tests/test_rea.py` supersede this file.
4. **`configs/` (Empty Directory):**  
   Contains no files; configuration is currently stored in `results/experiment_config.json` and in script constants.
5. **`experiments/results/backup_before_leakage_fix/`:**  
   A backup directory preserving historical anomaly scores before the 8 temporal leakage features were excluded. This should remain preserved for audit provenance.
