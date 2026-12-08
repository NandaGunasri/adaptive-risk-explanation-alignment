# Research Audit Deliverable 08: Explainability (SHAP) and Risk-Explanation Alignment (REA) Audit

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. SHAP Explainability Engine Audit

### A. Technical Configuration (`src/explainability.py`)
- **Explainer Class:** `shap.KernelExplainer`.
- **Target Function:** Negated Isolation Forest decision function (`-model.decision_function(X)`), representing positive anomaly intensity.
- **Background Dataset Size Discrepancy:**
  - Function signature default (`explain_isolation_forest`): `max_background = 100`.
  - Execution runner (`src/run_shap_experiment.py`): `MAX_BACKGROUND = 20`.
  - Dashboard UI label (`dashboard/app.py` line 399): Displays `"Background=100 train samples"`.
  - **Audit Finding:** The actual generated SHAP explanations in `experiments/results/shap_explanations.csv` were computed using **20 training samples** (`rng = np.random.default_rng(42)`). The manuscript must state $N=20$ to maintain strict empirical truthfulness.
- **Explanation Horizon:** Top 50 highest-scoring test anomaly records (`MAX_EXPLANATIONS = 50`).

### B. Global Feature Importance Ranking (Mean Absolute SHAP)
From `experiments/results/shap_feature_importance.csv`:

| Rank | Feature Name | Mean Absolute SHAP ($|\phi|$) | Operational UEBA Interpretation |
|:---|:---|---:|:---|
| 1 | `after_hours_ratio` | 0.048214 | Proportion of activity outside normal business hours |
| 2 | `after_hours_activity`| 0.042189 | Raw volume of off-hours logon operations |
| 3 | `file_activity_count` | 0.038452 | File system interaction / sensitive file access |
| 4 | `total_logon_activity`| 0.034120 | Total authentication volume |
| 5 | `usb_activity_count` | 0.029871 | Removable media exfiltration channel |
| 6 | `http_activity_count`| 0.025643 | External web browsing / webmail transfer |
| 7 | `total_emails` | 0.021098 | Volume of electronic correspondence |
| 8 | `login_hour_std` | 0.018742 | Irregularity in daily arrival / login timing |
| 9 | `login_hour_range_p90_p10` | 0.016543 | Variance in shift duration |
| 10 | `login_hour_mean` | 0.014231 | Mean time of first daily logon |
| 11 | `avg_sentiment` | 0.012110 | Daily email NLP sentiment polarity |
| 12 | `is_weekend` | 0.009874 | Activity during weekend periods |
| 13 | `sentiment_negative_flag` | 0.008432 | Negative sentiment presence |
| 14 | `weekday` | 0.007621 | Day of week index |
| 15 | `sentiment_strong_negative_flag` | 0.005124 | Extreme workplace discontent flag |

---

## 2. Risk-Explanation Alignment (REA) Mathematical Audit

### A. The Legacy Saturation Defect (`src/diagnose_rea.py`)
In an earlier version of the project, REA was defined as a thresholded step function:
$$\text{REA}_{\text{legacy}} = \frac{1}{\sum_{f \in J_k} |\phi_f|} \sum_{f \in J_k} |\phi_f| \cdot \mathbb{I}\left(|v_f| \ge 1.0\right)$$
Where $v_f$ was the standardized feature deviation.
- **Why it failed:** In `experiments/results/rea_risk_level_summary.csv`, REA was reported as $1.0000$ across Low, Medium, and High risk tiers.
- **Diagnosis:** Anomalies selected for explainability already deviate by multiple standard deviations ($|v_f| \ge 2.5$). Thus, $100\%$ of top-attributed features satisfied $|v_f| \ge 1.0$, rendering the metric uninformative and insensitive to explanation quality.

### B. The Refactored Continuous REA Formulation (`src/rea.py`)
The refactored formulation replaces the step function with continuous, bounded exponential extremity and directional concordance:

$$\text{REA}_i = \sum_{f \in J_k} w_f \cdot C_f$$

Where:
1. $J_k$ is the set of top-$k$ features by absolute attribution magnitude ($k=3$ by default).
2. $w_f = \frac{|\phi_{i,f}|}{\sum_{j \in J_k} |\phi_{i,j}|}$ represents normalized attribution mass ($\sum w_f = 1$).
3. $E_f = 1 - \exp\left(-\frac{|v_{i,f}|}{\tau}\right)$ maps standardized feature deviation to $[0, 1]$ smoothly, with temperature $\tau = 1.0$.
4. $C_f$ evaluates directional concordance between attribution sign and behavioral deviation sign:
   $$C_f = \begin{cases} E_f \cdot 1.0 & \text{if } \phi_{i,f} \ge 0 \text{ and } v_{i,f} \ge 0 \\ E_f \cdot 0.2 & \text{if } \phi_{i,f} \ge 0 \text{ and } v_{i,f} < 0 \text{ (penalizing positive attribution on negative values)} \\ 1.0 - E_f & \text{if } \phi_{i,f} < 0 \end{cases}$$
5. Boundedness: $\text{REA}_i \in [0, 1]$ for all instances.

---

## 3. Empirical REA Controls and Hypothesis Testing

To prove that high REA reflects genuine model signal rather than mathematical artifact, `src/run_rea_experiment.py` executed three diagnostic controls:

| Attribution Condition | Mean REA | Std Dev ($\sigma$) | Median REA | Statistical Contrast |
|:---|---:|---:|---:|:---|
| **1. Genuine Model SHAP Attributions** | **0.9928** | 0.0060 | 0.9942 | Baseline genuine model signal |
| **2. Shuffled Attribution Baseline (30 Trials)** | **0.6014** | 0.0294 | 0.6021 | Permuting attributions drops REA by **-39.15 pp** |
| **3. Random Uniform Baseline (30 Trials)** | **0.4420** | 0.0327 | 0.4418 | Sampled uniformly from $[-1, 1]$ |
| **4. Chance-Corrected REA Index** | **0.9872** | 0.0000 | 0.9872 | $(\text{Genuine} - \text{Random}) / (1 - \text{Random})$ |

### Interpretation
- Shuffling attribution mass across features causes a massive **39.15 percentage point drop** ($p < 0.0001$, Student's $t$-test), demonstrating that REA is highly discriminative against misaligned or random attributions.
- The Chance-Corrected Index of **0.9872** confirms near-perfect concordance between Isolation Forest anomaly drivers and observable behavioral surges.

---

## 4. Feature-Deletion Explanation Fidelity Evaluation

A critical requirement in XAI research is verifying that features identified as important genuinely drive model predictions. In `src/run_rea_experiment.py`, top-$k$ attributed features were masked to neutral baseline ($0.0$ in standardized space), and the relative drop in anomaly score $\Delta S = \frac{S_{\text{orig}} - S_{\text{masked}}}{|S_{\text{orig}}|}$ was measured:

| Top-$k$ Features Masked | Mean Relative Score Drop ($\Delta S$) | Median Relative Score Drop | Explanation Fidelity Verified? |
|:---|---:|---:|:---|
| **$k = 1$** | **16.89%** | 14.09% | Confirmed ($\Delta S > 0.15$) |
| **$k = 2$** | **37.24%** | 35.72% | Confirmed |
| **$k = 3$** | **56.83%** | 54.12% | Confirmed |
| **$k = 5$** | **103.82%** | 105.31% | Complete negation into normal space |

Masking the top 3 SHAP features collapses the anomaly score by **56.8%**, proving that SHAP attributions reflect genuine causal model drivers rather than attribution artifacts.

---

## 5. Critical Scientific Evaluation: Does REA Prove Explanation Faithfulness?

As an IEEE peer reviewer, we must evaluate whether REA is scientifically sound:

1. **What REA Genuinely Demonstrates:**
   - REA measures **concordance between local model attribution and standardized feature extremity**.
   - It answers: *"Did the explainer highlight features that were truly extreme in this user's behavior, in the direction of the anomaly?"*
   - The drop from 0.9928 to 0.6014 under shuffled controls proves that the metric is sensitive to feature-attribution pairing.

2. **Methodological Limitations & Threats to Validity:**
   - **Selection Bias:** Explaining only the top 50 anomalies creates selection bias: anomalous instances are, by definition, instances where multiple features are extreme. Consequently, genuine REA is concentrated near 1.0 (mean 0.9928, std 0.0060).
   - **Extremity vs. Intent:** Extreme behavior does not prove malicious intent. For example, a system administrator conducting authorized database maintenance exhibits high extremity and high REA, even though the activity is benign.
   - **Feature Correlation:** Correlated behavioral channels (e.g., `after_hours_activity` and `after_hours_ratio`) can artificially inflate extremity agreement.

3. **Required IEEE Manuscript Framing:**  
   The paper must not claim that REA proves *"ground-truth attack explanation faithfulness"*. Instead, REA should be explicitly presented as an **operational sanity check verifying that explainers highlight authentic behavioral extremities rather than noise**.
