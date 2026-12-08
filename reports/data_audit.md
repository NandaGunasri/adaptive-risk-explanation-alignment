# Data Integrity and Provenance Audit Report

**Target Dataset:** Carnegie Mellon University (CMU) SEI CERT Insider Threat Dataset Release R4.2  
**Feature Matrix:** `data/processed/feature_matrix_v1.parquet`  
**Date of Audit:** October 30, 2026  
**Auditor:** Senior Research Engineer & Cybersecurity Reviewer  

---

## 1. Provenance Verification & Traceability

### 1.1 Processed Feature Matrix Attributes
- **File Path:** `data/processed/feature_matrix_v1.parquet`
- **File Format:** Apache Parquet (Snappy compression, 12,242,106 bytes)
- **Record Unit:** Per-user, per-day (User-Day aggregation window)
- **Total Rows:** **330,452 user-day instances**
- **Unique Users:** **1,000 users** (matching CERT R4.2 dense enterprise population)
- **Date Range:** `2010-01-02` to `2011-05-17` (501 unique calendar days)
- **Duplicate Keys:** **0** duplicates on `(user_id, date)` compound key
- **Date Validity:** **0** NaT or malformed date values

### 1.2 Raw Log Provenance Boundary Disclosure
- The raw unaggregated 4.5 GB event logs (`logon.csv`, `http.csv`, `file.csv`, `email.csv`, `device.csv`) are documented in `data/raw/README.txt` as external source logs published by CMU SEI.
- Because the raw event archives are not stored in local version control, the feature extraction script (`src/feature_extraction.py`) cannot be rerun from raw logs on disk.
- However, the generated Parquet matrix was independently audited for internal consistency, schema integrity, and exact alignment with CERT R4.2 answer keys.

---

## 2. Feature Schema & Leakage Audit

### 2.1 Complete Column Classification (33 Total Columns)
1. **Primary Identifiers (2):** `user` (normalized to `user_id`), `day` (normalized to `date`).
2. **Categorical Metadata (3):** `role`, `department`, `functional_unit`.
3. **Static Psychometrics (5):** `O`, `C`, `E`, `A`, `N` (OCEAN Big-Five personality traits).
4. **Behavioral Features (23):** 15 causally valid features + 8 temporal leakage features.

### 2.2 Leakage Features Excluded from Modeling (8 Features)
The following 8 features were audited and verified as **leakage-prone**:
- `total_logon_activity_z_user`: User z-score computed over entire dataset.
- `http_activity_count_z_user`: User z-score computed over entire dataset.
- `total_emails_z_user`: User z-score computed over entire dataset.
- `file_activity_count_z_user`: User z-score computed over entire dataset.
- `usb_activity_count_z_user`: User z-score computed over entire dataset.
- `sentiment_z_user`: User z-score computed over entire dataset.
- `logon_7d_mean`: 7-day rolling mean lacking backward-only boundaries at period origin.
- `sentiment_30d_std`: 30-day rolling standard deviation spanning arbitrary horizons.

**Audit Finding:** All 8 features are strictly filtered out by `src/data_loader.py` via `EXCLUDED_FEATURES`.

### 2.3 Active Causal Features (15 Features)
The remaining 15 features depend strictly on event telemetry generated within that specific user-day:
- Counts: `total_logon_activity`, `after_hours_activity`, `http_activity_count`, `total_emails`, `file_activity_count`, `usb_activity_count`.
- Ratios & Timings: `after_hours_ratio`, `login_hour_mean`, `login_hour_std`, `login_hour_range_p90_p10`.
- NLP Sentiment & Flags: `avg_sentiment`, `sentiment_negative_flag`, `sentiment_strong_negative_flag`.
- Calendar: `weekday`, `is_weekend`.

---

## 3. Ground-Truth Mapping and Answer Key Audit

### 3.1 Multi-Release Answer File Audit
- `data/reference/answers/insiders.csv` contains 191 records spanning $r2.0$ to $r6.2$.
- In our pipeline, `src/ground_truth.py` filters strictly for dataset $4.2$, corresponding to the 70 scripted insider actors.
- Furthermore, event-level timestamp parsing across `data/reference/answers/r4.2-1/`, `r4.2-2/`, and `r4.2-3/` extracts **966 exact ground-truth malicious user-days**:
  - Training Period ($< 2010-12-18$): 700 malicious user-days across 54 users (strictly withheld during unsupervised training).
  - Testing Period ($\ge 2010-12-18$): 266 malicious user-days across 20 active users.

### 3.2 Label Separation Protocol
- Labels are attached **exclusively post-hoc** via `src/evaluation.py`.
- No ground truth labels are passed to the unsupervised detectors, feature scalers, calibration references, or drift triggers.
- Target leakage is **zero**.
