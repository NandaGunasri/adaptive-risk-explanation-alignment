# Dataset Manifest: CERT Insider Threat Test Dataset R4.2 & Processed Artifacts

**Project:** Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening  
**Benchmark Target:** CERT Insider Threat Test Dataset, Release R4.2  
**Host Organization:** Carnegie Mellon University, Software Engineering Institute (SEI)  
**KiltHub URI:** https://doi.org/10.1184/R1/12841247.v1  
**Dataset Release:** R4.2 (Dense 1,000-user synthetic enterprise population)  
**Date of Manifest Compilation:** October 29, 2026  

---

## 1. Overview and Provenance

The primary dataset utilized in this research is derived from the Carnegie Mellon University Software Engineering Institute (CMU SEI) Insider Threat Test Dataset, Release R4.2. 

- **Target Population:** 1,000 simulated enterprise users.
- **Time Span:** January 2, 2010 through May 17, 2011 (501 calendar days).
- **Temporal Granularity:** Per-user, per-day (User-Day behavioral aggregation window).
- **Total User-Day Observations:** 330,452 rows.
- **Unique Users:** 1,000 users.
- **Ground-Truth Scenarios:** Scenarios 1, 2, and 3 represented across 70 known insider threat actors.

---

## 2. File Inventory and Verification

| File Path | Format | Size | Rows | Columns | Type / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/processed/feature_matrix_v1.parquet` | Parquet | ~12.2 MB | 330,452 | 33 | Processed CERT R4.2 Daily Feature Matrix (Primary) |
| `data/processed/master_behavioral_matrix.parquet` | Parquet | ~7.8 MB | 330,452 | 17 | Baseline count matrix (Legacy reference) |
| `data/processed/synthetic_user_day_features.csv` | CSV | ~75 KB | 1,500 | 7 | Synthetic smoke-test fixture only (25 users, 2025 dates) |
| `data/reference/answers/insiders.csv` | CSV | ~12 KB | 191 | 6 | Multi-release answer key index ($r2.0$ to $r6.2$) |
| `data/reference/answers/r4.2-1/` | CSV Dir | ~25 files | Varies | 6 | Raw scenario 1 malicious event logs for R4.2 |
| `data/reference/answers/r4.2-2/` | CSV Dir | ~35 files | Varies | 6 | Raw scenario 2 malicious event logs for R4.2 |
| `data/reference/answers/r4.2-3/` | CSV Dir | ~10 files | Varies | 6 | Raw scenario 3 malicious event logs for R4.2 |

---

## 3. Feature Dictionary & Exclusion Rationale

### 3.1 Active Model Features (15 Features)
The following 15 numeric features are extracted per user-day and strictly reflect information available at prediction time, preventing future-data leakage:

| Feature Name | Type | Description | Source Channels |
| :--- | :--- | :--- | :--- |
| `total_logon_activity` | Integer Count | Total logon and logoff events recorded on day $d$ | `logon.csv` |
| `after_hours_activity` | Integer Count | Total events occurring outside standard work hours (before 08:00 or after 18:00) | `logon.csv`, `device.csv` |
| `after_hours_ratio` | Continuous $[0, 1]$ | Ratio of after-hours events to total daily events | Derived ratio |
| `http_activity_count` | Integer Count | Total HTTP requests and web browsing events | `http.csv` |
| `total_emails` | Integer Count | Total emails sent or received by user on day $d$ | `email.csv` |
| `avg_sentiment` | Continuous $[-1, 1]$ | Mean sentiment polarity of daily email communications | `email.csv` NLP sentiment |
| `file_activity_count` | Integer Count | Total file access, copy, or transfer events | `file.csv` |
| `usb_activity_count` | Integer Count | Total removable media (USB) connect/disconnect events | `device.csv` |
| `sentiment_negative_flag` | Binary $\{0, 1\}$ | Flag indicating whether daily average sentiment $< 0$ | Derived flag |
| `sentiment_strong_negative_flag`| Binary $\{0, 1\}$| Flag indicating whether daily average sentiment $< -0.5$ | Derived flag |
| `weekday` | Integer $[0, 6]$ | Day of week ($0 = \text{Monday}, 6 = \text{Sunday}$) | Calendar date |
| `is_weekend` | Binary $\{0, 1\}$ | Indicator if day $d$ falls on Saturday or Sunday | Calendar date |
| `login_hour_mean` | Continuous $[0, 24]$ | Mean hour of day for logon events | `logon.csv` timestamps |
| `login_hour_std` | Continuous | Standard deviation of daily logon hours | `logon.csv` timestamps |
| `login_hour_range_p90_p10` | Continuous | Spread between 90th and 10th percentile logon hours | `logon.csv` timestamps |

### 3.2 Excluded Features (8 Features — Temporal Leakage Safeguard)
The following 8 features present in `feature_matrix_v1.parquet` are explicitly excluded from unsupervised model training:

| Feature Name | Exclusion Reason |
| :--- | :--- |
| `total_logon_activity_z_user` | User z-score computed over entire dataset (leaks future distribution) |
| `http_activity_count_z_user` | User z-score computed over entire dataset (temporal leakage) |
| `total_emails_z_user` | User z-score computed over entire dataset (temporal leakage) |
| `file_activity_count_z_user` | User z-score computed over entire dataset (temporal leakage) |
| `usb_activity_count_z_user` | User z-score computed over entire dataset (temporal leakage) |
| `sentiment_z_user` | User z-score computed over entire dataset (temporal leakage) |
| `logon_7d_mean` | Historical rolling mean lacking strict causal boundaries at start of window |
| `sentiment_30d_std` | Long rolling window lacking causal boundaries at start of record |

### 3.3 Metadata and Excluded Demographics (10 Columns)
- Identifiers: `user` (`user_id`), `day` (`date`)
- Demographics / Categoricals: `role`, `department`, `functional_unit`
- Psychometric Traits: `O` (Openness), `C` (Conscientiousness), `E` (Extraversion), `A` (Agreeableness), `N` (Neuroticism) — excluded from primary behavioral models to prevent demographic/personality bias in screening.

---

## 4. Ground-Truth Mapping for CERT R4.2

### 4.1 Answer-Key Compilation
In CERT R4.2, ground-truth insider attacks are scripted across three operational scenarios:
- **Scenario 1:** User who did not previously use removable media begins using USB drives and uploads confidential data after hours.
- **Scenario 2:** User begins browsing job hunting sites, downloads proprietary information, and attempts exfiltration prior to departure.
- **Scenario 3:** System administrator abuses elevated credentials to install unauthorized software or exfiltrate sensitive files.

### 4.2 User-Day Label Derivation
- Exactly **70 malicious users** exist in CERT R4.2.
- The 70 detailed answer CSV files located in `data/reference/answers/r4.2-1/`, `data/reference/answers/r4.2-2/`, and `data/reference/answers/r4.2-3/` contain event-level timestamped records of all scripted malicious activity.
- Parsing these event timestamps generates **966 distinct malicious user-days**:
  - **Training period** ($2010-01-02$ to $2010-12-17$, 239,854 total user-days): Contains 700 malicious user-days across 54 users (labels strictly withheld from unsupervised training and calibration).
  - **Testing period** ($2010-12-18$ to $2011-05-17$, 90,598 total user-days): Contains 266 malicious user-days across 20 users (used strictly for post-hoc validation).

---

## 5. Missing Data and Quality Assurance

- **Duplicate Check:** Verified 0 duplicate `(user_id, date)` combinations in `feature_matrix_v1.parquet`.
- **Missing Value Policy:** Missing activity counts correspond to days where no events occurred in that channel; they are cleanly imputed with $0.0$, consistent with standard sparse telemetry processing.
- **Date Verification:** All timestamps parse cleanly without NaT values across all 330,452 records.
