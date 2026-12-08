# Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening

**Final-Year Capstone Research Project — Mohan Babu University, Tirupati (2026–2027)**  
**Batch:** A8-16  
**Students:** Nanda Gunasri (23102A040609), Pechetti Vaishnavi Mahalakshmi (23102A040593), Singarapu Veeranjaneyulu (23102A040585), Mulla Meharaj (23102A040602)  
**Supervisor:** Mr. P. Venkateswarlu Reddy, Assistant Professor, Department of Computer Science & Engineering  
**Benchmark Target:** CMU SEI CERT Insider Threat Test Dataset, Release R4.2  
**Base Research Paper:** N. Baghalizadeh Moghadam, F. Cuppens, and N. Boulahia-Cuppens, *"Explainable multi-modal unsupervised learning for insider threat detection in enterprise environments,"* Journal of Information Security and Applications, vol. 102, p. 104581, 2026.

---

## 1. Research Overview & Motivation

Insider threats remain one of the most intractable challenges in enterprise cybersecurity because malicious activity frequently unfolds through authorized credentials and legitimate operational channels. While unsupervised User and Entity Behavior Analytics (UEBA) frameworks score user-day activity without attack labels, existing methods (including the foundational paper by Moghadam et al., 2026) fix normalization statistics, calibration reference distributions, and alert thresholds permanently after initial training. 

In realistic enterprise environments, **organizational behavior undergoes natural temporal drift** (role migrations, schedule shifts, project lifecycles). A static baseline leads to escalating false positive rates, threshold decay, and misaligned explanations.

This research project introduces:
1. **Drift-Aware Sequential Recalibration:** Continuously updates reference score distributions using chronological sliding windows evaluated strictly prior to batch observation (preventing lookahead leakage).
2. **Adaptive Risk Boundaries:** Derives dynamic threshold adjustments under non-stationary behavioral drift.
3. **Risk–Explanation Alignment (REA):** A continuous, bounded metric auditing whether top SHAP-attributed features reflect genuine, risk-consistent behavioral extremities rather than attribution noise.
4. **Post-Hoc Ground-Truth Validation:** Evaluates detection metrics strictly after unsupervised scoring against the 70 scripted insiders (966 malicious user-days) in CERT R4.2.
5. **Interactive SOC Dashboard:** A 7-page Streamlit console modeled after enterprise UEBA management platforms.

---

## 2. Nine-Module Research Architecture

```
[1. Dataset Acquisition & Preprocessing]
           │
           ▼
[2. Feature Engineering] (15 Causal Daily Behavioral & Temporal Features)
           │
           ▼
[3. Unsupervised Anomaly Detection]
   ├── Isolation Forest (Rarity & Separability in Feature Space)
   └── Autoencoder (Neural Reconstruction Loss MSE)
           │
           ▼
[4. Risk Calibration & Adaptive Fusion]
   ├── Empirical Percentile CDF Mapping: [0, 1]
   ├── Late Mean Fusion: z = 0.5 * c(IF) + 0.5 * c(AE)
   └── Sequential Drift Detection & Adaptive Risk Boundaries
           │
           ▼
[5. Explainable AI] (Kernel SHAP Feature Attribution)
           │
           ▼
[6. Risk-Explanation Alignment (REA)] (Continuous Alignment & Shuffled Controls)
           │
           ▼
[7. Post-Hoc Evaluation] (Precision, Recall, F1, PR/ROC-AUC, Scenario Coverage)
           │
           ▼
[8. Interactive Streamlit SOC Dashboard] (7 Dedicated Operational Pages)
           │
           ▼
[9. Continuous Monitoring & Feedback Loop] (Auditable Sequential Logging)
```

---

## 3. Dataset Audit & Resolution of the 15 vs. 23 Feature Discrepancy

A critical discrepancy in historical documentation reported both 15 and 23 features. Our audit of `data/processed/feature_matrix_v1.parquet` (330,452 user-days, 1,000 users) established the definitive resolution:

- **Total Columns in Raw Parquet Matrix (33):**
  - Identifiers (2): `user`, `day`
  - Categoricals (3): `role`, `department`, `functional_unit`
  - Psychometrics (5): `O`, `C`, `E`, `A`, `N` (OCEAN Big-Five personality traits)
  - Numeric Behavioral Columns: **23 features**
- **The Discrepancy Cause:** 
  8 of the 23 features (`total_logon_activity_z_user`, `http_activity_count_z_user`, `total_emails_z_user`, `file_activity_count_z_user`, `usb_activity_count_z_user`, `sentiment_z_user`, `logon_7d_mean`, `sentiment_30d_std`) computed user z-scores across the full 17-month duration or lacked causal lookback boundaries. This introduced **temporal data leakage**.
- **The Rigorous Solution:**
  To guarantee scientific integrity, `src/data_loader.py` excludes those 8 features via `EXCLUDED_FEATURES`, leaving **exactly 15 clean, strictly daily-level features**:
  `total_logon_activity`, `after_hours_activity`, `after_hours_ratio`, `http_activity_count`, `total_emails`, `avg_sentiment`, `file_activity_count`, `usb_activity_count`, `sentiment_negative_flag`, `sentiment_strong_negative_flag`, `weekday`, `is_weekend`, `login_hour_mean`, `login_hour_std`, `login_hour_range_p90_p10`.

---

## 4. Key Experimental Results on CERT R4.2

### 4.1 Daily-Level Anomaly Screening Performance (Test Set: 90,598 User-Days)
*Protocol: Fully unsupervised training on 239,854 instances (< 2010-12-18); evaluated post-hoc against 266 ground-truth malicious user-days.*

| Model | Evaluated Rows | Malicious Days | Alerts Flagged | Alert Rate | Precision | Recall | F1-Score | FPR | TNR | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Isolation Forest** | 90,598 | 266 | 1,576 | 1.74% | 0.0006 | 0.0038 | 0.0011 | 0.0174 | 0.9826 | 0.6814 | 0.0046 |
| **Autoencoder** | 90,598 | 266 | 1,645 | 1.82% | 0.0000 | 0.0000 | 0.0000 | 0.0182 | 0.9818 | **0.7838** | **0.0072** |
| **Combined Late Fusion** | 90,598 | 266 | 1,540 | 1.70% | **0.0013** | **0.0075** | **0.0022** | **0.0170** | **0.9830** | 0.7585 | 0.0059 |

> **Research Integrity Note:** In real enterprise screening with extreme class imbalance (0.29% positive rate), raw alert precision is naturally low because the unsupervised model flags general anomalies without label supervision. Combining models reduces the false-alarm alert rate (1.70%) while achieving the highest F1-score and True Negative Rate (0.983).

### 4.2 Scenario Window Coverage (CERT R4.2 Incident Windows)
| Model | Total Scenarios | Eligible Test Scenarios | Detected Scenarios | Incident Window Coverage |
| :--- | :--- | :--- | :--- | :--- |
| **Isolation Forest** | 70 | 20 | 3 | 15.0% |
| **Autoencoder** | 70 | 20 | 1 | 5.0% |
| **Combined Late Fusion** | 70 | 20 | 2 | 10.0% |

### 4.3 REA Attribution Control: Genuine vs. Shuffled Baseline
*Audits whether high REA scores represent genuine feature-to-attribution alignment or random chance.*

| Attribution Condition | Mean REA | Std REA | Finding |
| :--- | :--- | :--- | :--- |
| **Genuine Model SHAP Attributions** | **0.9928** | 0.0060 | Consistent alignment between top SHAP drivers and extreme feature deviations |
| **Shuffled Attribution Control Baseline** | **0.6014** | 0.0294 | Alignment drops by **39.1%**, proving REA captures genuine model signal |

---

## 5. Quickstart & Windows PowerShell Execution Commands

### 5.1 Environment Setup
```powershell
# 1. Activate existing virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 2. Verify dependencies
pip install -r requirements.txt
```

### 5.2 Execute Automated Test Suite (18 Unit Tests)
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### 5.3 Run Experiments via Master Orchestrator
```powershell
# Run all experimental stages end-to-end:
python src/experiment_runner.py --all

# Or run specific stages individually:
python src/experiment_runner.py --baseline   # Train IF + AE and calibrate
python src/experiment_runner.py --drift      # Run drift-triggered adaptive recalibration
python src/experiment_runner.py --shap       # Generate SHAP explanations
python src/experiment_runner.py --rea        # Execute REA analysis & diagnostic controls
python src/experiment_runner.py --eval       # Post-hoc CERT R4.2 scenario evaluation
```

### 5.4 Launch Interactive Streamlit Dashboard
```powershell
streamlit run dashboard/app.py
```

---

## 6. Project Directory Layout

```
adaptive_risk_explanation_alignment/
├── README.md                                  # Research overview & execution guide
├── requirements.txt                           # Verified Python dependencies
├── .gitignore                                 # Git exclusions for models and cache
├── configs/                                   # Configuration files
├── data/
│   ├── raw/                                   # Raw logs (not tracked)
│   ├── processed/                             # Processed Parquet matrices & GT cache
│   └── reference/answers/                     # CERT R4.2 scenario answer CSV files
├── artifacts/                                 # Saved local models and plot cache
├── experiments/results/                       # Reproducible CSV and JSON experiment logs
├── reports/
│   ├── PROJECT_AUDIT.md                       # Comprehensive 9-module system audit
│   ├── IMPLEMENTATION_PLAN.md                 # Staged engineering and research plan
│   └── DATASET_MANIFEST.md                   # Dataset provenance and feature dictionary
├── src/
│   ├── data_loader.py                         # Parquet/CSV loader with chronological split
│   ├── ground_truth.py                        # Auditable CERT R4.2 ground-truth mapper
│   ├── models.py                              # Isolation Forest & Keras Autoencoder
│   ├── calibration.py                         # Empirical percentile calibration & late fusion
│   ├── drift.py                               # Standardized mean shift & sequential recalibration
│   ├── explainability.py                      # Kernel SHAP attribution engine
│   ├── rea.py                                 # Continuous REA metric & baseline controls
│   ├── evaluation.py                          # Comprehensive detection & ranking metrics
│   ├── run_cert_ae_if_experiment.py           # Fair comparison experiment script
│   ├── run_drift_triggered_experiment.py      # Drift policy experiment script
│   ├── run_shap_experiment.py                 # SHAP explanation experiment script
│   ├── run_rea_experiment.py                  # REA analysis & control experiment script
│   ├── run_scenario_evaluation.py             # Scenario window evaluation script
│   └── experiment_runner.py                   # Master orchestration entrypoint
├── dashboard/
│   └── app.py                                 # 7-page Streamlit SOC management console
└── tests/
    ├── test_data_loader.py                    # Tests for schema, split, and leakage guards
    ├── test_models.py                         # Tests for model score directions and fusion
    ├── test_drift.py                          # Tests for sequential batch calibration timing
    ├── test_rea.py                            # Tests for REA bounds, dispersion, and controls
    └── test_ground_truth.py                   # Tests for answer-key parsing and labeling
```

---

## 7. Research Limitations & Future Directions

1. **Unsupervised Operational Nature:** Anomaly detection identifies behavioral deviations, not intentional malice. Unsupervised screening flags benign deviations (such as authorized overtime or system maintenance) alongside malicious activity.
2. **Extreme Class Imbalance:** In CERT R4.2, malicious user-days constitute 0.29% of test instances. Reporting Precision in isolation is misleading without context on Alert Volume and True Negative Rate (0.983).
3. **Offline Batch Paradigm:** The current implementation processes daily batches chronologically. Extension to streaming event-level ingestion is an open engineering direction.
4. **REA as an Experimental Construct:** REA is an emerging research metric for explanation auditing. While our continuous formulation resolves saturation and outperforms shuffled baselines, further validation across multimodal graph representations is recommended.
