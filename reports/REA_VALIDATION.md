# Research Validation: Risk–Explanation Alignment (REA)

**Metric Construct:** Risk–Explanation Alignment (REA)  
**Authors:** Final-Year Research Team (Mohan Babu University, Batch A8-16)  
**Target Model:** Unsupervised Anomaly Screening Ensemble (Isolation Forest + Autoencoder + Kernel SHAP)  
**Date of Validation:** October 29, 2026  

---

## 1. Research Motivation & Construct Definition

In explainable cybersecurity anomaly screening, attributing anomaly scores to input features (e.g., via SHAP or reconstruction error) is increasingly treated as an operational requirement. However, existing literature (including Moghadam et al., 2026) evaluates explanations primarily through qualitative, manual inspection of selected top-ranked alerts.

We propose **Risk–Explanation Alignment (REA)** as an objective, quantitative diagnostic to evaluate:
> *To what degree do the features identified as primary drivers of an anomaly score reflect genuine, risk-consistent behavioral extremities in the observed instance?*

### Critical Research Boundaries:
1. **REA is a diagnostic consistency metric**, not a proof of malicious intent.
2. A high REA score indicates that the explainability method reliably attributes elevated risk to extreme behavioral deviations rather than baseline noise.
3. REA does **not** evaluate detector precision or whether an anomaly was genuinely malicious.

---

## 2. Mathematical Formulation

### 2.1 Failure of the Legacy Step-Function Formulation
In earlier project drafts, REA was defined as:
$$\text{REA}_{\text{legacy}} = \frac{\sum_{f \in \text{Top-k}} |\phi_f| \cdot \mathbf{1}_{\{|z_f| \ge 1.0\}}}{\sum_{f \in \text{Top-k}} |\phi_f|}$$
**Why it failed (Saturation at 1.0000):**
For any user-day flagged as an anomaly by the unsupervised screening detector, virtually all top-attributed features already exhibited standardized deviations $|z_f| \ge 1.0$. Consequently, $\mathbf{1}_{\{|z_f| \ge 1.0\}} = 1$ for all top-k features across Low, Medium, and High risk tiers, causing the metric to saturate uninformatively at $1.0000$.

---

### 2.2 Reformulated Continuous Bounded Formulation
To eliminate artificial step-saturation, we formulate REA as a continuous, bounded function in $[0, 1]$:

Let $\mathbf{\phi} \in \mathbb{R}^p$ denote feature attributions (e.g., signed SHAP values).  
Let $\mathbf{v} \in \mathbb{R}^p$ denote standardized feature deviations ($z$-scores).  
Let $J_k \subset \{1, \dots, p\}$ be the index set of the top-$k$ features ranked by absolute attribution magnitude $|\phi_f|$.

The normalized attribution weight for feature $f \in J_k$ is:
$$w_f = \frac{|\phi_f|}{\sum_{j \in J_k} |\phi_j|}$$

We define the **continuous feature extremity** $E_f \in [0, 1]$ using exponential saturation parameterized by temperature $\tau > 0$:
$$E_f = 1 - \exp\left(-\frac{|v_f|}{\tau}\right)$$

We define the **directional concordance factor** $C_f$ between attribution sign and deviation sign:
$$C_f = \begin{cases} 
E_f \cdot \left[1.0 \cdot \mathbf{1}_{\{v_f \ge 0\}} + 0.2 \cdot \mathbf{1}_{\{v_f < 0\}}\right] & \text{if } \phi_f \ge 0 \\
(1.0 - E_f) & \text{if } \phi_f < 0
\end{cases}$$

The instance-level Risk–Explanation Alignment score is:
$$\text{REA}_i = \sum_{f \in J_k} w_f \cdot C_f$$

### Mathematical Properties:
1. **Bounded Range:** $\text{REA}_i \in [0, 1]$ strictly.
2. **Directional Sensitivity:** Positive attribution on an elevated behavioral surge ($v_f \gg 0$) yields high alignment. Positive attribution on a sub-baseline feature ($v_f < 0$) is heavily penalized ($0.2 \times$).
3. **Smooth Extremity:** Moderate deviations ($v_f \approx 0.5$) produce intermediate alignment rather than binary step jumps.

---

## 3. Empirical Diagnostic Validation & Control Experiments

### 3.1 Genuine vs. Shuffled Attribution Control Baseline
To verify that REA measures true attribution alignment rather than an artifact of feature scaling, we performed a Monte Carlo attribution permutation test across 30 random shuffles:

$$\text{Attribution Condition} \longrightarrow \text{Mean REA} \pm \text{Std REA}$$
- **Genuine Model SHAP Attributions:** **0.9928** $\pm$ 0.0060 (Median: 0.9949)
- **Shuffled Attribution Baseline:** **0.6014** $\pm$ 0.0294 (Median: 0.5982)

**Empirical Finding:**
When attributions are randomly decoupled from their corresponding features, the alignment score drops by **39.14 percentage points** ($p < 0.001$). This confirms that REA captures authentic correspondence between model explanations and behavioral extremity.

---

### 3.2 Risk-Tier Dispersion (Top-k = 5)
Unlike the legacy metric which reported 1.0 across all tiers, the continuous formulation exhibits dispersion across risk tiers:

| Risk Tier | Sample Count | Mean REA | Min REA | Max REA | Std REA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **High Risk Tier** | 17 | **0.9887** | 0.9758 | 0.9979 | 0.0066 |
| **Medium Risk Tier** | 17 | **0.9887** | 0.9637 | 0.9976 | 0.0083 |
| **Low Risk Tier** | 16 | **0.9739** | **0.8744** | 0.9943 | 0.0286 |

In the low-risk tier, individual instances exhibit REA values as low as $0.8744$, demonstrating that instances with sub-extreme feature profiles are penalized as expected.

---

### 3.3 Sensitivity Analysis ($\text{Top-k} \times \text{Temperature } \tau$)

| Top-k | Temperature $\tau$ | Mean REA | Median REA | Min REA | Max REA |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5 | 0.9996 | 0.9999 | 0.9984 | 1.0000 |
| 1 | 1.0 | 0.9943 | 0.9906 | 0.9906 | 0.9999 |
| 1 | 1.5 | 0.9855 | 0.9804 | 0.9804 | 0.9998 |
| 1 | 2.0 | 0.9749 | 0.9698 | 0.9698 | 0.9996 |
| 3 | 0.5 | 0.9991 | 0.9996 | 0.9926 | 1.0000 |
| 3 | 1.0 | 0.9928 | 0.9949 | 0.9749 | 0.9995 |
| 3 | 1.5 | 0.9818 | 0.9840 | 0.9525 | 0.9984 |
| 3 | 2.0 | 0.9687 | 0.9712 | 0.9272 | 0.9967 |
| 5 | 0.5 | 0.9975 | 0.9989 | 0.9576 | 0.9999 |
| 5 | 1.0 | 0.9838 | 0.9897 | 0.8744 | 0.9979 |
| 5 | 1.5 | 0.9641 | 0.9748 | 0.8037 | 0.9934 |
| 5 | 2.0 | 0.9429 | 0.9567 | 0.7441 | 0.9870 |

---

## 4. Limitations & Open Research Questions

1. **Monotonicity Assumption:** REA assumes that for anomaly screening, risk-relevant explanations should predominantly associate positive attributions with positive deviations. For features where low values indicate threat (e.g., lack of authentication events during business hours), inverted scoring must be specified.
2. **Attribution Corroboration vs. Truth:** A high REA score verifies that SHAP and the model agree with the feature deviations; it does **not** verify that the model's prediction is correct with respect to real-world threat ground truth.
