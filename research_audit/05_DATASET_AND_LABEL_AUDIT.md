# Research Audit Deliverable 05: Dataset and Ground-Truth Label Audit

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Processed Dataset Verification

The primary empirical dataset evaluated in this research is stored in `data/processed/feature_matrix_v1.parquet`. An independent recalculation from the parquet file produced the following verified properties:

| Metric | Historical Claim | Verified Actual Value | Discrepancy / Audit Finding |
|:---|---:|---:|:---|
| **Total Rows (User-Days)** | 330,452 | **330,452** | Exact match |
| **Unique Enterprise Users** | 1,000 | **1,000** | Exact match |
| **Calendar Date Range** | 2010-01-02 to 2011-05-17 | **2010-01-02 to 2011-05-17** | Exact match (501 unique calendar days) |
| **Total Columns in Parquet** | 33 | **33** | Exact match |
| **Numeric Behavioral Features** | 23 | **23** | Exact match (before leakage exclusion) |
| **Retained Causal Features** | 15 | **15** | Exact match (used for modeling & SHAP) |
| **Duplicate Keys `(user, day)`** | 0 | **0** | Zero duplicate user-days |
| **Missing Values (15 Model Features)** | 0 | **0** | Clean, zero missing values in model inputs |
| **Missing Values (Categoricals)** | Reported | `dept`: 36,125; `func`: 31,973; `role`: 31,281 | Unused in anomaly detectors |
| **Missing Values (Rolling Features)**| Reported | `sentiment_30d_std`: 2,000; `logon_7d_mean`: 2,000 | Excluded due to lookahead leakage |

### Records Per User and Records Per Day Distributions
- **Mean records per user:** $330.45 \pm 14.22$ user-days.
- **Min / Max records per user:** 286 / 358 user-days (reflects typical business days with varying weekend activity).
- **Mean records per calendar day:** $659.58 \pm 312.18$ user-days.
  - Normal business days: ~950 to 990 active users per day.
  - Weekends and holidays: ~40 to 120 active users per day.

---

## 2. Definitive Resolution of the 15 vs. 23 Feature Discrepancy

A persistent discrepancy in historical project notes reported both 15 features and 23 features. Our audit of `feature_matrix_v1.parquet` and `src/data_loader.py` definitively resolves this:

```
Total Columns in feature_matrix_v1.parquet: 33
├── Primary Identifiers (2): [user, day]
├── Categorical Metadata (3): [role, department, functional_unit]
├── Static Psychometrics (5): [O, C, E, A, N] (Big-Five OCEAN traits)
└── Numeric Behavioral Features (23)
    ├── Excluded Temporal Leakage Features (8)
    └── Retained Clean Causal Daily Features (15)
```

### Table 1: Complete Column Classification and Leakage Audit

| Column Name | Data Type | Classification | Leakage Risk | Modeling Action | Justification |
|:---|:---|:---|:---|:---|:---|
| `user` | string | Identifier | None | Normalized to `user_id` | Key |
| `day` | datetime64 | Identifier | None | Normalized to `date` | Key |
| `role` | string | Categorical | None | Excluded | Unsupervised models focus on behavioral telemetry |
| `department` | string | Categorical | None | Excluded | Metadata only |
| `functional_unit`| string | Categorical | None | Excluded | Metadata only |
| `O`, `C`, `E`, `A`, `N` | int64 | Static Personality | None | Excluded | Static traits withheld from daily anomaly screening |
| `total_logon_activity_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `http_activity_count_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `total_emails_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `file_activity_count_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `usb_activity_count_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `sentiment_z_user` | float64 | Rolling Feature | **CRITICAL LEAKAGE** | **EXCLUDED** | User z-score computed over entire 17-month dataset |
| `logon_7d_mean` | float64 | Rolling Feature | **LEAKAGE** | **EXCLUDED** | Unconstrained rolling mean lacking causal boundaries |
| `sentiment_30d_std` | float64 | Rolling Feature | **LEAKAGE** | **EXCLUDED** | 30-day standard deviation across arbitrary boundaries |
| `total_logon_activity` | int64 | Daily Behavioral | None | **ACTIVE** | Daily logon count |
| `after_hours_activity` | int64 | Daily Behavioral | None | **ACTIVE** | Logons outside 08:00–18:00 window |
| `after_hours_ratio` | float64 | Daily Behavioral | None | **ACTIVE** | Ratio of after-hours to total logons |
| `http_activity_count` | float64 | Daily Behavioral | None | **ACTIVE** | Daily web request volume |
| `total_emails` | float64 | Daily Behavioral | None | **ACTIVE** | Daily sent/received emails |
| `avg_sentiment` | float64 | Daily Behavioral | None | **ACTIVE** | Daily mean email sentiment score |
| `file_activity_count` | float64 | Daily Behavioral | None | **ACTIVE** | Daily file access operations |
| `usb_activity_count` | float64 | Daily Behavioral | None | **ACTIVE** | Daily removable USB drive insertions |
| `sentiment_negative_flag`| int64 | Daily Behavioral | None | **ACTIVE** | Binary flag: avg_sentiment < 0.0 |
| `sentiment_strong_negative_flag`| int64 | Daily Behavioral | None | **ACTIVE** | Binary flag: avg_sentiment < -0.5 |
| `weekday` | int32 | Calendar Temporal | None | **ACTIVE** | Day of week index (0=Monday to 6=Sunday) |
| `is_weekend` | int64 | Calendar Temporal | None | **ACTIVE** | Binary flag: Saturday or Sunday |
| `login_hour_mean` | float64 | Daily Temporal | None | **ACTIVE** | Mean hour of first logon |
| `login_hour_std` | float64 | Daily Temporal | None | **ACTIVE** | Standard deviation of daily login hours |
| `login_hour_range_p90_p10`| float64 | Daily Temporal | None | **ACTIVE** | 90th minus 10th percentile login hour span |

**Conclusion:** The exclusion of the 8 leakage features in `src/data_loader.py` via `EXCLUDED_FEATURES` is scientifically mandatory. It reduces the 23 candidate numerical features to exactly 15 valid, causal features.

---

## 3. Chronological Split Audit

`src/data_loader.py: chronological_split()` splits the data by unique dates using `train_fraction = 0.70`:
- Total unique calendar days: **501 dates**.
- Split index: $\lfloor 501 \times 0.70 \rfloor = \mathbf{350 \text{ dates}}$.
- Split cutoff date: **2010-12-18 00:00:00**.
  - **Training Partition ($< 2010-12-18$):** 350 dates, **239,854 user-days** (**72.58%** of total instances).
  - **Testing Partition ($\ge 2010-12-18$):** 151 dates, **90,598 user-days** (**27.42%** of total instances).
- **Overlap check:** `train['date'].max() = 2010-12-17`, `test['date'].min() = 2010-12-18`. Overlap is zero.

> **Manuscript Clarification:** Prior text referred to a "70/30 split". While exactly 70% of unique calendar dates are assigned to training, variations in daily activity density result in 72.58% of rows falling in the training partition. The manuscript should state: *"70% of chronological dates (239,854 rows / 72.58%) for training and 30% of dates (90,598 rows / 27.42%) for testing."*

---

## 4. Ground-Truth Extraction & Answer Key Audit

### Multi-Release Contamination Audit in `data/reference/answers/insiders.csv`
- The file `insiders.csv` contains 191 records spanning multiple CERT releases ($r2, r3.1, r3.2, r4.1, r4.2, r5.1, r5.2, r6.1, r6.2$).
- Filtering strictly by `dataset == 4.2` extracts exactly **70 scripted insider scenarios** belonging to Release 4.2.

### Scenario Logs Audit (`data/reference/answers/r4.2-1/`, `r4.2-2/`, `r4.2-3/`)
- Directory `r4.2-1/`: 30 CSV files (Scenario 1 insiders).
- Directory `r4.2-2/`: 30 CSV files (Scenario 2 insiders).
- Directory `r4.2-3/`: 10 CSV files (Scenario 3 insiders).
- Total scenario files: **70 CSV files**.

### User-Day Label Aggregation Verification
Parsing timestamps from all 70 answer CSV files in `src/ground_truth.py` produces:
- Total unique malicious user-days: **966 malicious user-days**.
- Total unique malicious users: **70 users**.
- Breakdown by scenario:
  - **Scenario 1:** 85 malicious user-days across 30 users.
  - **Scenario 2:** 861 malicious user-days across 30 users.
  - **Scenario 3:** 20 malicious user-days across 10 users.
  - **Total:** $85 + 861 + 20 = \mathbf{966 \text{ malicious user-days}}$.

### Train / Test Label Distribution Across the Chronological Split
- **Training Period ($< 2010-12-18$):**
  - Malicious user-days: **700**.
  - Unique insider users active: **54**.
  - Strictly withheld from unsupervised model training and threshold calibration.
- **Testing Period ($\ge 2010-12-18$):**
  - Malicious user-days: **266**.
  - Unique insider users active: **20**.
  - Base positive rate: $\frac{266}{90,598} = \mathbf{0.2936\%}$ (~1 positive per 340 normal instances).
- **User Overlap:** $54 + 20 - 70 = \mathbf{4 \text{ users}}$ have attack activity spanning both train and test partitions.

---

## 5. Leakage and Contamination Safeguards Assessment

| Hazard | Audit Method | Status | Finding |
|:---|:---|:---|:---|
| **Target Leakage** | Code inspection of `models.py`, `calibration.py`, `drift.py` | **ZERO LEAKAGE** | No label columns or answer keys are ingested by detectors, calibrators, or drift triggers. Labels are attached exclusively post-hoc in `evaluation.py`. |
| **Lookahead Feature Leakage** | Feature column inspection in `data_loader.py` | **ZERO LEAKAGE** | All 8 global z-score and arbitrary rolling features are filtered via `EXCLUDED_FEATURES`. |
| **Chronological Train/Test Contamination** | Date range verification | **ZERO LEAKAGE** | Unique date partition enforces $\max(D_{\text{train}}) < \min(D_{\text{test}})$. |
| **Scaler Contamination** | `StandardScaler` fitting audit in `run_cert_ae_if_experiment.py` | **ZERO LEAKAGE** | `StandardScaler` is fitted strictly on `X_train` and transforms `X_test`. |
| **Calibration Contamination** | `PercentileCalibrator` fitting audit | **ZERO LEAKAGE** | Reference percentiles are established strictly on training anomaly scores. |
| **Adaptive Buffer Contamination** | `DriftAwareRecalibrator` sequential timing audit | **ZERO LEAKAGE** | Each test batch is scored and evaluated using the threshold established *prior* to observing that batch. |
