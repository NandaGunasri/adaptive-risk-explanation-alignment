# Research Audit Deliverable 07: Drift Detection and Adaptive Recalibration Audit

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Mathematical Formulation of the Drift Statistic

The population drift monitoring module (`src/drift.py: population_shift_score()`) implements an exploratory **Standardized Mean Shift** across all active numeric features ($p=15$):

$$\text{Drift}(B_t, \text{Ref}) = \frac{1}{p} \sum_{j=1}^p \frac{|\mu_{j, B_t} - \mu_{j, \text{Ref}}|}{\sigma_{j, \text{Ref}} + \epsilon}$$

Where:
- $B_t$: Current chronological evaluation batch (7 calendar days).
- $\text{Ref}$: Historical sliding reference window (56 calendar days preceding $B_t$).
- $\mu_{j, B_t}, \mu_{j, \text{Ref}}$: Feature means in the current batch and reference window.
- $\sigma_{j, \text{Ref}}$: Feature standard deviation in the reference window.
- $\epsilon = 10^{-8}$: Numerical stability constant.

---

## 2. Derivation of the Drift Cutoff ($\delta = 0.023748$)

An inspection of `src/calibrate_drift.py` and `experiments/results/historical_drift_calibration.csv` reveals the exact, auditable derivation of the drift threshold:
- Evaluated across the **training period** (`2010-01-02` to `2010-12-17`, 350 dates).
- Using rolling 7-day candidate batches evaluated against preceding 56-day reference windows, exactly **42 historical training batches** were generated.
- Historical drift score distribution on training data:
  - Mean: $0.013364 \pm 0.009512$
  - Min / Max: $0.004842$ / $0.057906$
  - 90th percentile: $0.027192$
  - **95th percentile ($q=0.95$):** **0.023748**
- **Conclusion:** The cutoff $\delta = 0.023748$ was derived strictly from training history as the 95th percentile empirical upper tolerance boundary. It is not an arbitrary hardcoded constant.

---

## 3. Discrepancy Analysis: 56-Day Feature Window vs. 5,000-Record Score Buffer

A critical technical question raised in the audit is the relationship between the 56-day reference window and the 5,000-record score buffer:

1. **56-Day Behavioral Reference Window (`REFERENCE_DAYS = 56`):**
   - In enterprise population monitoring across 1,000 users, 56 calendar days encompasses 40 business days $\times$ ~950 active users plus 16 weekend days $\times$ ~80 active users.
   - Total user-day rows in a 56-day window: **~37,000 to 39,000 records**.
   - `src/run_drift_triggered_experiment.py` uses this full 56-day feature slice (`feature_ref`) to compute `population_shift_score()`.

2. **5,000-Record Score Buffer (`MAX_HISTORY = 5000`):**
   - For threshold calibration, `adaptive_history` is capped at `MAX_HISTORY = 5000`.
   - Across 1,000 users, 5,000 records corresponds to **only 5 to 7 business days** (approximately 1 calendar week), NOT 56 days.
   - **Operational Implication:** The score threshold adapts with **much higher recency** (reflecting immediate 1-week organizational pace) than the 56-day feature drift window.

> **Research Transparency Recommendation:** The research paper must explicitly distinguish between the **56-day macro-population feature drift window** (used to detect structural behavioral shifts) and the **5,000-sample micro-recency score buffer** (used to recalibrate alert quantile boundaries). Conflating them as equivalent is mathematically inaccurate.

---

## 4. Chronological Test Batches & Boundary Audit

The test period spans `2010-12-18` to `2011-05-17` (151 unique calendar days):
- Partitioned into 7-day batches: $\lceil 151 / 7 \rceil = \mathbf{22 \text{ batches}}$.
  - Batches 1 through 21: Exactly 7 calendar days each (total: 147 days).
  - Batch 22: Partial final batch of **4 calendar days** (`2011-05-14` to `2011-05-17`, 2,059 user-days).
- Average rows per full batch: $4,216 \pm 185$ user-days.

### Causal Sequential Recalibration Protocol
`src/drift.py: DriftAwareRecalibrator` guarantees strict causal execution:
1. When batch $B_t$ arrives, it is scored using the threshold established *prior* to observing $B_t$:
   $$\text{Alerts}(B_t) = \mathbb{I}\left(S(B_t) \ge \tau_{t-1}\right)$$
2. Drift is computed between $B_t$ and the preceding 56-day reference window.
3. If $\text{Drift} \ge \delta_{\text{limit}}$, batch scores are appended to the adaptive score buffer for batch $B_{t+1}$:
   $$\tau_t = \text{Quantile}\left(H_{t}, 0.98\right)$$
4. Future data leakage is **strictly zero**.

---

## 5. Empirical Policy Comparison on CERT R4.2 Test Set

Evaluating the 22 test batches under the three competing operational policies:

| Adaptation Policy | Total Alerts Flagged | Test Alert Rate | Drift Triggers | True Positives | Precision | Recall | F1-Score | FPR | TNR |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Baseline Threshold** | 1,576 | 1.74% | 0 / 22 | 1 | 0.000635 | 0.003759 | 0.001086 | 0.017436 | 0.982564 |
| **Continuous Adaptive Policy**| 2,056 | 2.27% | 22 / 22 | **2** | **0.000973** | **0.007519** | **0.001723** | 0.022738 | 0.977262 |
| **Drift-Triggered Recalibration**| **1,795** | **1.98%** | **10 / 22** | 1 | 0.000557 | 0.003759 | 0.000970 | 0.019860 | 0.980140 |

### Scientific Verdict on Adaptive Recalibration
1. **Continuous Adaptation Causes Churn:** Recalibrating every single 7-day batch indiscriminately inflates the alert budget by **+30.5%** (from 1,576 to 2,056 alerts), creating severe analyst fatigue in operational SOCs.
2. **Drift-Triggered Adaptation Stabilizes Thresholds:** By recalibrating only when standardized shift exceeds $\delta$ (10 out of 22 batches, a 45.5% trigger rate), drift-triggered recalibration suppresses false-alarm inflation during quiescent periods while updating score baselines when genuine enterprise population shifts occur.
3. **Detection vs. Volume Control:** In unsupervised anomaly screening on CERT R4.2, adaptive recalibration primarily serves as an **operational alert-volume governor** rather than an attack-specific detector enhancer. The paper must frame adaptation honestly as an alert budget and non-stationarity management mechanism, rather than claiming dramatic detection accuracy gains on scripted benchmarks.

---

## 6. Drift-Cutoff Sensitivity Grid Analysis

Evaluated across a grid of drift thresholds $\delta \in [0.015, 0.050]$ (`results/drift_sensitivity.csv`):

| Drift Cutoff ($\delta$) | Drift Triggers | Trigger Rate | Total Alerts | Overall Alert Rate | Batch Rate Std ($\sigma_{\text{rate}}$) | Batch Rate Min | Batch Rate Max |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.015 | 10 | 45.45% | 1,795 | 1.98% | 0.011187 | 1.39% | 6.99% |
| 0.018 | 10 | 45.45% | 1,795 | 1.98% | 0.011187 | 1.39% | 6.99% |
| 0.020 | 10 | 45.45% | 1,795 | 1.98% | 0.011187 | 1.39% | 6.99% |
| **0.023748 (Calibrated)** | **10** | **45.45%** | **1,795** | **1.98%** | **0.011187** | **1.39%** | **6.99%** |
| 0.028 | 10 | 45.45% | 1,795 | 1.98% | 0.011187 | 1.39% | 6.99% |
| 0.035 | 9 | 40.91% | 1,766 | 1.95% | 0.011127 | 1.39% | 6.99% |
| 0.050 | 9 | 40.91% | 1,766 | 1.95% | 0.011127 | 1.39% | 6.99% |

**Stability Confirmation:** The policy is remarkably robust to cutoff selection: any cutoff between $0.015$ and $0.028$ produces identical decisions (10 triggers, 1,795 alerts), demonstrating that the empirical calibration is not hyper-sensitive to tuning noise.
