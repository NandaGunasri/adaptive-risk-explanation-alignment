# Research Audit Deliverable 13: Exact Reproduction Commands

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  
**Operating System:** Windows 11 / Windows PowerShell  

---

## 1. Environment Activation & Verification

All commands must be executed from the repository root:
`C:\final year project\adaptive_risk_explanation_alignment`

```powershell
# 1. Activate existing Python 3.13 virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 2. Verify Python version and key packages
python -V
# Expected: Python 3.13.2

# 3. Verify critical libraries
python -c "import numpy, pandas, sklearn, tensorflow, keras, shap, streamlit; print('All core libraries verified successfully!')"
```

---

## 2. Automated Test Suite Execution (18 Formal Unit Tests)

Executes all 18 unit tests across data loading, leakage prevention, drift calibration, models, REA bounds, and ground truth mapping:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
- **Expected Runtime:** ~25 to 30 seconds.
- **Expected Output:** `Ran 18 tests in ... OK`.

---

## 3. End-to-End Experiment Execution via Master Orchestrator

Executes all core experimental stages in chronological sequence:

```powershell
# Run the complete experimental pipeline end-to-end:
python src/experiment_runner.py --all
```

Or execute individual stages modularly:

```powershell
# Stage 1: Unsupervised Model Baseline Training (Isolation Forest + Autoencoder)
python src/experiment_runner.py --baseline
# Output: experiments/results/ae_if_fair_anomaly_scores.csv, ae_if_fair_comparison.csv

# Stage 2: Drift-Aware Sequential Recalibration (22 Test Batches)
python src/experiment_runner.py --drift
# Output: experiments/results/drift_triggered_anomaly_scores.csv, drift_triggered_batch_log.csv

# Stage 3: Explainable AI (Kernel SHAP Feature Attributions)
python src/experiment_runner.py --shap
# Output: experiments/results/shap_explanations.csv, shap_feature_importance.csv

# Stage 4: Risk-Explanation Alignment (Continuous REA & Controls)
python src/experiment_runner.py --rea
# Output: experiments/results/rea_row_scores.csv, rea_control_comparison.csv, results/rea_metrics.csv

# Stage 5: Post-Hoc CERT R4.2 Benchmark & Scenario Window Evaluation
python src/experiment_runner.py --eval
# Output: experiments/results/cert_r42_model_evaluation.csv, scenario_window_evaluation.csv
```

---

## 4. Advanced Experimental Rigor & Validation Scripts

```powershell
# 1. Multi-Seed Reproducibility Experiment (Seeds 42, 100, 2026)
python src/run_seed_reproducibility.py
# Output: results/seed_reproducibility.csv, results/seed_reproducibility_summary.csv

# 2. Controlled Injected Drift and Synthetic Anomaly Study (5 Scenarios)
python src/run_controlled_injection_experiment.py
# Output: results/injected_anomaly_results.csv

# 3. Drift-Cutoff Sensitivity Grid Analysis (delta in [0.015, 0.050])
python src/run_drift_sensitivity_experiment.py
# Output: results/drift_sensitivity.csv, results/drift_sensitivity_batches.csv

# 4. Historical Drift Calibration Derivation (from Training History)
python src/calibrate_drift.py
# Output: experiments/results/historical_drift_calibration.csv
```

---

## 5. Generate Publication Figures (Vector PDFs & High-Res PNGs)

Generates all 5 conference paper figures in `results/figures/`:

```powershell
python src/generate_publication_figures.py
```
- **Generated Figures:**
  - `fig1_roc_pr_curves.pdf / .png` (ROC and PR curves on CERT R4.2 test set)
  - `fig2_drift_and_threshold_trajectory.pdf / .png` (Standardized shift and threshold timeline)
  - `fig3_rea_control_distributions.pdf / .png` (Genuine vs Shuffled vs Random REA distributions)
  - `fig4_drift_sensitivity_curve.pdf / .png` (Sensitivity across cutoff parameters)
  - `fig5_feature_deletion_fidelity.pdf / .png` (Score drops upon masking top-k features)

---

## 6. Launch Interactive SOC UEBA Dashboard

Launches the 7-page Streamlit SOC management console:

```powershell
streamlit run dashboard/app.py
```
- **Default Port:** `http://localhost:8501`
- **Dashboard Pages Available:**
  1. Overview & System Status
  2. Behavioral Risk Monitoring
  3. Drift & Adaptive Calibration
  4. Explainable AI (SHAP)
  5. Risk–Explanation Alignment (REA)
  6. Evaluation & Benchmarks
  7. Provenance & Feature Schema
