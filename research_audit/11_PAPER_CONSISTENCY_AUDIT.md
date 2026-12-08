# Research Audit Deliverable 11: Research Paper to Code Consistency Audit

**Document Audited:** `reports/RESEARCH_PAPER.md` (17,490 bytes)  
**Project Title:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Paper-to-Code Consistency Matrix

| Manuscript Section / Claim | Manuscript Reported Value | Actual Code / Artifact Value | Consistent? | Required Correction / Harmonization Action |
|:---|:---|:---|:---:|:---|
| **Title & Authors** | Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening (Mohan Babu Univ.) | Matches `README.md` and repository headers | **YES** | None |
| **Target Dataset** | CMU SEI CERT Insider Threat Dataset Release R4.2 | Matches `feature_matrix_v1.parquet` and answer keys | **YES** | None |
| **Total Volume** | 330,452 user-day records, 1,000 users | 330,452 rows, 1,000 unique users | **YES** | None |
| **Calendar Span** | 2010-01-02 to 2011-05-17 (501 unique days) | Verified: min `2010-01-02`, max `2011-05-17` | **YES** | None |
| **Split Description** | "70/30 chronological split on December 17, 2010" | 70% unique dates (350 dates / 151 dates). Rows: 239,854 (72.58%) / 90,598 (27.42%) | **PARTIALLY** | Clarify that 70% refers to unique calendar dates, resulting in 72.58% of instances |
| **Feature Set** | 15 causal daily behavioral features | Exactly 15 active features in `src/data_loader.py` | **YES** | None |
| **Excluded Features** | 8 temporal leakage features excluded via `EXCLUDED_FEATURES` | Verified in `src/data_loader.py` | **YES** | None |
| **Isolation Forest Config** | 200 trees, seed 42, negated score | Verified in `src/models.py` | **YES** | None |
| **Autoencoder Config** | 4-layer symmetrical dense autoencoder, Adam, MSE loss, seed 42 | Verified in `src/models.py` | **YES** | None |
| **Calibration Formula** | Empirical Percentile CDF in $[0, 1]$ | Verified in `src/calibration.py` | **YES** | None |
| **Fusion Formula** | Equal-weighted mean: $z = 0.5 \cdot c(\text{IF}) + 0.5 \cdot c(\text{AE})$ | Verified in `src/calibration.py: late_fusion` | **YES** | None |
| **Alert Threshold Quantile** | 98th percentile ($q=0.98$) from training scores | Verified in `src/run_cert_ae_if_experiment.py` | **YES** | None |
| **Test Set Rows & Positives** | 90,598 rows, 266 malicious user-days | Verified from `cert_r42_ground_truth_user_days.csv` | **YES** | None |
| **IF Screening Performance** | Alerts: 1,576; TP: 1; Prec: 0.000635; Rec: 0.003759; F1: 0.001086; ROC-AUC: 0.681382; PR-AUC: 0.004558 | Exact match in `cert_r42_model_evaluation.csv` | **YES** | None |
| **AE Screening Performance** | Alerts: 1,645; TP: 0; Prec: 0.000000; Rec: 0.000000; F1: 0.000000; ROC-AUC: 0.783811; PR-AUC: 0.007158 | Exact match in `cert_r42_model_evaluation.csv` | **YES** | None |
| **Fusion Performance** | Alerts: 1,540; TP: 2; Prec: 0.001299; Rec: 0.007519; F1: 0.002215; ROC-AUC: 0.758549; PR-AUC: 0.005916 | Exact match in `cert_r42_model_evaluation.csv` | **YES** | None |
| **Scenario Coverage** | 20 eligible test scenarios; IF: 3 (15%), AE: 1 (5%), Fusion: 2 (10%) | Exact match in `scenario_window_summary.csv` | **YES** | None |
| **Drift Methodology** | 56-day reference window, 7-day batches, cutoff 0.023748, 10 drift events in 22 batches | Verified in `drift_triggered_batch_log.csv` | **YES** | None |
| **Adaptive Alert Volumes** | Fixed: 1,576; Continuous: 2,056; Drift-triggered: 1,795 | Exact match in `drift_triggered_comparison.csv` | **YES** | None |
| **SHAP Background Sample Size** | Claims 100 samples in some text sections / dashboard | Actual code used 20 samples (`MAX_BACKGROUND = 20`) | **NO (MISMATCH)** | Update paper text to state 20 background samples |
| **SHAP Model Scope** | Manuscript implies comprehensive explanation of UEBA framework | SHAP is computed strictly on Isolation Forest | **PARTIALLY** | Explicitly state SHAP is applied to Isolation Forest; Autoencoder uses reconstruction error |
| **Score Buffer vs Window** | Text implies 56-day buffer throughout | Score buffer is capped at 5,000 samples (~7 days); feature drift uses 56 days (~37k rows) | **PARTIALLY** | Clarify the distinct roles of the 56-day drift window vs 5,000 score buffer |
| **REA Metric Formulation** | Continuous REA with exponential extremity and directional concordance | Verified in `src/rea.py: rea_row_scores()` | **YES** | None |
| **REA Empirical Values** | Genuine SHAP: 0.9928 $\pm$ 0.0060; Shuffled control: 0.6014 $\pm$ 0.0294 (drop of 39.14 pp) | Exact match in `rea_control_comparison.csv` | **YES** | None |
| **Chance-Corrected REA** | Reported as 0.9872 | Exact match in `results/rea_metrics.csv` | **YES** | None |
| **Feature Deletion Fidelity** | Top-3 masking induces 56.8% score collapse | Exact match in `feature_deletion_fidelity.csv` | **YES** | Include Table/Figure in Section 5 of manuscript |

---

## 2. Detailed Audit of Potential Unsupported Claims

### Claim 1: "The unsupervised ensemble outperforms standalone models"
- **Scientific Reality:** In terms of detection rate at the fixed 98th percentile threshold, the ensemble flags 1,540 alerts with 2 True Positives, whereas Isolation Forest flags 1,576 alerts with 1 True Positive, and Autoencoder flags 1,645 alerts with 0 True Positives. Thus, the ensemble doubles true positive yield while cutting false alarms. However, Autoencoder achieves higher continuous ROC-AUC (0.7838 vs 0.7585) and PR-AUC (0.00716 vs 0.00592).
- **Reviewer Recommendation:** Ensure the paper states that Late Fusion optimizes the operational alert operating point (highest TNR 98.30% and F1), while Autoencoder provides superior continuous ranking across the entire score tail.

### Claim 2: "Drift-aware recalibration enhances detection accuracy"
- **Scientific Reality:** On the CERT R4.2 test set, Fixed baseline achieves 1 TP (Precision 0.000635), Continuous adaptive achieves 2 TP (Precision 0.000973), and Drift-triggered achieves 1 TP (Precision 0.000557). Drift-triggered recalibration does not dramatically increase raw True Positives on this specific scripted benchmark. Instead, its primary achievement is **stabilizing alert volume** (1,795 alerts vs 2,056 for continuous) and adapting to real distribution shifts.
- **Reviewer Recommendation:** Frame drift-triggered adaptation as an operational alert budget governor and non-stationary distribution stabilizer, rather than claiming attack detection superiority.

### Claim 3: "REA proves explanation faithfulness"
- **Scientific Reality:** REA evaluates whether model-attributed features correspond to extreme values in observed feature space. It verifies that the model is responding to real behavioral surges rather than random noise (as demonstrated by the 39.15 pp drop on shuffled controls). However, it does not prove that those behavioral surges were malicious or that the explainer captured the attacker's true intent.
- **Reviewer Recommendation:** Use precise terminology: *"behavioral extremity concordance"* and *"explanation consistency audit"*, avoiding claims of *"causal intent faithfulness"*.

---

## 3. Literature and Reference Verification

The 16 citations in `reports/RESEARCH_PAPER.md` are genuine, peer-reviewed publications:
- **Ref [2]:** N. Baghalizadeh Moghadam, F. Cuppens, and N. Boulahia-Cuppens, *"Explainable multi-modal unsupervised learning for insider threat detection in enterprise environments,"* Journal of Information Security and Applications, vol. 102, p. 104581, 2026. (Valid foundational paper).
- **Ref [8]:** F. T. Liu, K. M. Ting, and Z.-H. Zhou, *"Isolation forest,"* in IEEE ICDM 2008. (Foundational IF paper).
- **Ref [15]:** S. M. Lundberg and S.-I. Lee, *"A unified approach to interpreting model predictions,"* in NeurIPS 2017. (Foundational SHAP paper).
- **Ref [16]:** B. Lindauer, *"Insider threat test dataset,"* CMU SEI, KiltHub Dataset, 2020. doi: 10.1184/R1/12841247.v1. (Official CERT benchmark citation).

All references are standard, verifiable citations with valid authors and publication venues. No fabricated citations or hallucinated DOIs exist in the manuscript.
