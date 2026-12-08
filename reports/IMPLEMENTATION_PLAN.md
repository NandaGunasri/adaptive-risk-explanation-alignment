# Implementation Plan: Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening

**Date:** October 29, 2026  
**Status:** In Progress — Stage-by-Stage Implementation  

---

## 1. Overview and Objectives

This implementation plan translates the architectural requirements of the final-year research project into structured, testable engineering phases. It preserves all valid existing implementations, resolves identified deficiencies (such as REA saturation and multi-release answer key mixing), establishes an auditable ground-truth pipeline for CERT R4.2, and creates a research-grade Streamlit dashboard aligned with the reference interface.

---

## 2. Phase-by-Phase Roadmap

### Phase 1: Audit and Baseline Checkpoint (Completed)
- [x] Initialized Git repository and created baseline commit `a1e6852`.
- [x] Inspected processed datasets, schemas, rows, dates, and column structures.
- [x] Resolved the 15 vs. 23 feature discrepancy (causal daily features vs. leakage-prone historical z-scores).
- [x] Produced `reports/PROJECT_AUDIT.md`.

### Phase 2: Dataset Integrity & Provenance Documentation
- [x] Document complete dataset manifest (`reports/DATASET_MANIFEST.md`) with feature descriptions, provenance, row counts, and date ranges.
- [x] Build `src/ground_truth.py` to extract exact ground-truth user-days for CERT R4.2 from the 70 insider answer files in `data/reference/answers/r4.2-*`.

### Phase 3: Core Model & Evaluation Enhancements
- [x] Verify `src/data_loader.py` and `src/models.py` (Isolation Forest + Autoencoder).
- [x] Enhance `src/evaluation.py` to calculate Precision, Recall, F1, FPR, TNR, PR-AUC, ROC-AUC, Precision@k, and scenario coverage without target leakage.
- [x] Update `src/run_scenario_evaluation.py` to evaluate models against verified CERT R4.2 user-day ground truth.

### Phase 4: Adaptive Risk Calibration & Drift Verification
- [x] Verify `src/drift.py` and `src/run_drift_triggered_experiment.py`.
- [x] Ensure that test batches are scored against references available strictly prior to the batch date window.
- [x] Generate comparative logs for:
  - Fixed baseline policy
  - Continuous adaptive recalibration policy
  - Drift-triggered recalibration policy

### Phase 5: SHAP Explainability & REA Research Metric Reformulation
- [x] Audit `src/explainability.py` for kernel SHAP attributions and background sampling.
- [x] Reformulate `src/rea.py`:
  - Replace the saturating step-threshold rule with continuous directional alignment and feature extremeness weighting.
  - Implement randomized/shuffled attribution baseline controls to test whether REA provides signal beyond random attribution.
  - Compute REA across low-, medium-, and high-risk tiers.
- [x] Execute `src/run_rea_experiment.py` and log sensitivity analysis.

### Phase 6: Automated Test Suite
- [x] Build automated unit tests in `tests/`:
  - `test_data_loader.py`: schema verification, chronological split, label exclusion.
  - `test_models.py`: score direction consistency, autoencoder reconstruction.
  - `test_drift.py`: sequential batch scoring, reference updates, threshold adjustment.
  - `test_rea.py`: bounds $[0, 1]$, zero-attribution handling, sensitivity, dispersion.
  - `test_evaluation.py`: metric calculations, ground-truth mapping.
- [x] Run test suite and document verified passes.

### Phase 7: Interactive Streamlit Dashboard (7 Pages)
- [x] Build comprehensive `dashboard/app.py` with modern dark cybersecurity aesthetic (navy/teal palette, metric badges, custom cards) reflecting the reference image.
- [x] Implement the 7 dedicated pages:
  - **Page 1: Overview** (Executive KPIs, model architecture diagram, dataset provenance).
  - **Page 2: Behavioral Risk Monitoring** (Risk timelines, anomaly score distributions, alert volumes, top-ranked user-days).
  - **Page 3: Drift & Adaptive Calibration** (Feature shift timeline, threshold adaptation logs, fixed vs. adaptive comparison).
  - **Page 4: Explainable AI (SHAP)** (Interactive user-day drill-down, local SHAP waterfall/bar charts, global feature importance).
  - **Page 5: Risk–Explanation Alignment (REA)** (Metric definition, risk-group distribution, sensitivity curves, shuffled control comparison).
  - **Page 6: Evaluation & Comparisons** (Ground-truth scenario coverage, confusion metrics, PR/ROC evaluation, model comparison tables).
  - **Page 7: Data & Experiment Provenance** (Reproducibility parameters, feature dictionary, training/test splits, run history).

### Phase 8: Orchestration, Documentation & Final Verification
- [x] Build unified `src/experiment_runner.py` for full pipeline reproducibility.
- [x] Update `README.md` with complete architecture overview, experiment summaries, PowerShell execution instructions, and research limitations.
- [x] Perform complete end-to-end acceptance checks.

---

## 3. File-by-File Change Plan

| File | Nature of Change | Justification |
| :--- | :--- | :--- |
| `reports/DATASET_MANIFEST.md` | New | Comprehensive schema, provenance, and feature documentation |
| `src/ground_truth.py` | New | High-fidelity parser for CERT R4.2 70 insider answer files (966 malicious user-days) |
| `src/rea.py` | Overwrite / Enhance | Reformulate REA metric to prevent 1.0 saturation; add directional alignment and baseline controls |
| `src/evaluation.py` | Enhance | Add comprehensive classification and ranking metrics with error handling |
| `src/run_scenario_evaluation.py` | Enhance | Integrate with `src/ground_truth.py` for accurate CERT R4.2 evaluation |
| `src/run_rea_experiment.py` | Enhance | Execute improved REA metric with sensitivity analysis and baseline controls |
| `src/experiment_runner.py` | New | Single command entrypoint for reproducible execution |
| `tests/test_*.py` | New | Fast, deterministic unit tests with synthetic fixtures |
| `dashboard/app.py` | Redesign | Full 7-page dashboard with dark cybersecurity styling |
| `README.md` | Update | Complete documentation with setup instructions, results, and limitations |
