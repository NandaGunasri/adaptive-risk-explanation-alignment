# Research Audit Deliverable 09: Streamlit Dashboard Audit

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Dashboard Architecture and Technology Stack

- **Source File:** `dashboard/app.py` (28,930 bytes, 714 lines of code).
- **Framework:** Streamlit 1.66.1 with custom CSS injection mimicking a dark-theme Security Operations Center (SOC) UEBA Management Console.
- **Color Palette & Styling:** Deep slate `#0d1117` background, elevated `#161b22` cards, high-contrast borders `#30363d`, KPI badges, and GitHub-style status indicators.
- **Data Caching:** Employs `@st.cache_data` decorators across data loading functions to ensure smooth interactive performance without disk re-reads.

---

## 2. Page-by-Page Technical Verification

The implementation consolidates the research architecture into **7 operational pages** (accessible via the left sidebar radio group):

### Page 1: Overview & System Status (Lines 292–404)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `ae_if_fair_anomaly_scores.csv` and `cert_r42_ground_truth_user_days.csv`.
- **KPI Metrics Displayed:**
  - Evaluated User-Days: $90,598$ (calculated dynamically from test set rows).
  - Monitored Users: $1,000$ (calculated dynamically via `user_id.nunique()`).
  - Screening Alerts: $1,540$ (calculated dynamically via `combined_alert.sum()`).
  - Post-Hoc Ground Truth: $966$ malicious days (calculated from answer cache).
- **Visualizations:** Daily alert volume trend line chart across the test period (`date` vs `combined_alert.sum()`).
- **Research Alignment:** Displays SOC disclaimer and methodology flow.
- **Audit Defect Identified:** Line 399 table row lists: `Kernel SHAP (Background=100 train samples)`. As verified in Deliverable 08, the actual experiment script used $N=20$. This label should be updated to 20 to match reality.

### Page 2: Behavioral Risk Monitoring (Lines 408–480)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `ae_if_fair_anomaly_scores.csv`.
- **Interactive Controls:**
  - Date window picker (`st.date_input`) bounded by min/max test dates.
  - Scoring perspective selector: `Combined Late Fusion`, `Isolation Forest`, `Autoencoder`.
  - Alert filter checkbox: `"Show Flagged Alerts Only (Top 2%)"`.
- **Visualizations:**
  - 40-bin score distribution histogram (`st.bar_chart`).
  - Dynamic severity breakdown: Critical ($\ge 0.99$), High ($[0.98, 0.99)$), Elevated ($< 0.98$).
  - Interactive triage table: Displays top 150 flagged user-days with multi-model scores.
- **Verification:** All data values, sorting, and score columns are calculated dynamically from data.

### Page 3: Drift & Adaptive Calibration (Lines 484–555)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `drift_triggered_batch_log.csv` and `drift_triggered_comparison.csv`.
- **KPI Metrics Displayed:** Evaluated batches ($22$), Drift triggers ($10$), Reference buffer size ($5,000$).
- **Visualizations:**
  - Standardized feature drift score timeline across 22 batches (`batch_start` vs `drift_score`).
  - Adaptive threshold trajectory (`threshold_before` vs `threshold_after`).
  - Policy comparison dataframe: Fixed vs Continuous vs Drift-Triggered.
  - Full sequential adaptation batch audit log.
- **Verification:** Fully functional and dynamically driven by experiment outputs.

### Page 4: Explainable AI (SHAP) (Lines 559–611)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `shap_explanations.csv` and `shap_feature_importance.csv`.
- **Interactive Controls:** User-day sample dropdown selector (`st.selectbox` over 50 sample indices).
- **Visualizations:**
  - Global feature importance horizontal/bar chart across all 15 features.
  - Local sample drill-down: displays User ID, Date, Anomaly Score.
  - Local feature attribution bar chart with positive/negative attribution bars.
  - Detailed table showing scaled feature values, SHAP values, and absolute values.
- **Verification:** Correctly maps local attributions to specific user-days.

### Page 5: Risk–Explanation Alignment (REA) (Lines 615–656)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `rea_row_scores.csv`, `rea_risk_level_summary.csv`, `rea_sensitivity.csv`, `rea_control_comparison.csv`.
- **Visualizations:**
  - Attribution control comparison table (Genuine SHAP $0.9928$ vs Shuffled $0.6014$).
  - REA across risk tiers table (Low, Medium, High).
  - REA parameter sensitivity grid across $k \in \{1, 3, 5\}$ and $\tau \in \{0.5, 1.0, 1.5, 2.0\}$.
  - Top 100 instance-level continuous REA and directional alignment scores.
- **Verification:** Completely driven by verified experimental artifacts.

### Page 6: Evaluation & Benchmarks (Lines 660–696)
- **Implemented:** Yes.
- **Data Ingestion:** Loads `cert_r42_model_evaluation.csv`, `scenario_window_summary.csv`, `scenario_window_evaluation.csv`.
- **Visualizations:**
  - Complete daily screening evaluation table (IF vs AE vs Fusion).
  - Scenario coverage summary table (Total, Eligible, Detected scenarios, Coverage %).
  - Incident window details dataframe for eligible test insider scenarios.
- **Verification:** Displays authentic numbers without hardcoded manipulation.

### Page 7: Provenance & Feature Schema (Lines 700–714)
- **Implemented:** Yes.
- **Data Ingestion:** Ingests and renders `reports/DATASET_MANIFEST.md` directly.
- **Content:** Displays dataset provenance, 33-column classification, 8 excluded leakage features, 15 retained features, and leakage prevention protocol.
- **Verification:** Fully operational and informative.

---

## 3. Discrepancy Analysis: 7 Implemented Pages vs. 9 Conceptual Modules

The project prompt outlined 9 conceptual dashboard pages:
1. Overview
2. Dataset and Data Quality
3. Risk Monitoring
4. Model Comparison
5. Drift Detection and Recalibration
6. Explainable AI / SHAP
7. Risk-Explanation Alignment
8. Evaluation and Metrics
9. Experiment Logs and Provenance

In the implementation (`dashboard/app.py`):
- Concept 2 (Dataset Quality) and Concept 9 (Provenance) are combined into **Page 7: Provenance & Feature Schema**.
- Concept 4 (Model Comparison) and Concept 8 (Evaluation Metrics) are combined into **Page 6: Evaluation & Benchmarks** and **Page 2: Behavioral Risk Monitoring**.
- This consolidation is ergonomically sound for a cybersecurity SOC interface and does not omit any required information.

---

## 4. Dashboard Verification Summary

| Verification Aspect | Result | Notes |
|:---|:---|:---|
| **Syntax & Compilation** | PASS | Passes `py_compile` without warnings |
| **All Required Artifacts Exist** | PASS | 15 of 15 dependent files confirmed present |
| **No Hardcoded Key Metrics** | PASS | KPIs calculated from dataframes |
| **Interactive Filtering** | PASS | Date picker, model view, and sample drill-down functional |
| **SOC Styling & UX** | EXCELLENT | Professional slate/navy theme suitable for presentations |
| **Minor Label Patch Needed** | ACTION | Change "Background=100" to "Background=20" on Page 1 |
