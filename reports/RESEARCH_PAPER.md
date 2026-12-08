# Adaptive Risk–Explanation Alignment for Insider-Threat Anomaly Screening

**Authors:**  
Nanda Gunasri (23102A040609)  
Pechetti Vaishnavi Mahalakshmi (23102A040593)  
Singarapu Veeranjaneyulu (23102A040585)  
Mulla Meharaj (23102A040602)  

**Supervisor:**  
Mr. P. Venkateswarlu Reddy, Assistant Professor  
*Department of Computer Science and Engineering, School of Computing*  
*Mohan Babu University, Tirupati – 517 102, Andhra Pradesh, India*  
*Batch No: A8-16 | Academic Year: 2026–2027*  

---

## Abstract

Insider threats remain difficult to detect because malicious behavior often unfolds through legitimate credentials and access patterns, while reliable incident ground-truth labels are scarce in operational enterprise environments. Recent unsupervised User and Entity Behavior Analytics (UEBA) frameworks model user activity at the user–day level, combine complementary anomaly detectors, and apply percentile-based score calibration alongside feature-oriented explanations. However, foundational frameworks (such as Moghadam et al., 2026) fix normalization statistics, calibration references, and alert thresholds permanently after initial training, despite gradual behavioral drift in real enterprise populations. 

This paper proposes an adaptive risk–explanation alignment framework for insider-threat anomaly screening that extends state-of-the-art explainable multi-modal UEBA. The method retains daily behavioral feature extraction, an Autoencoder and Isolation Forest for complementary anomaly scoring, percentile calibration, and lightweight late fusion. It introduces: (i) drift-aware sequential recalibration of reference score distributions and risk boundaries without lookahead data leakage; (ii) a measurable Risk–Explanation Alignment (REA) score that quantitatively audits whether dominant SHAP-attributed features reflect genuine behavioral extremities consistent with assigned risk levels; and (iii) post-hoc validation against the Carnegie Mellon University (CMU) SEI CERT R4.2 benchmark. 

On the CERT R4.2 test set (90,598 user-days across 1,000 users), our late-fusion ensemble achieves a True Negative Rate of 98.30% while reducing false-positive alert expansion. Permutation control experiments confirm that REA captures authentic attribution alignment, dropping from 0.9928 under genuine SHAP attributions to 0.6014 under shuffled controls.

**Keywords:** Insider Threat Detection, User and Entity Behavior Analytics (UEBA), Unsupervised Learning, Anomaly Screening, Explainable AI (XAI), SHAP, Concept Drift, Score Calibration, CERT R4.2.

---

## 1. Introduction

Insider threats constitute one of the most persistent and damaging attack vectors in enterprise cybersecurity [1]. Unlike external intrusions that breach perimeter defenses, insider misuse originates from individuals possessing authorized access, valid cryptographic credentials, and institutional knowledge of business processes [9, 10]. Consequently, anomalous actions frequently mimic legitimate operations, creating severe challenges for conventional signature-based intrusion detection systems.

To screen for suspicious behavioral shifts without requiring labeled attack examples, organizations have increasingly turned to unsupervised User and Entity Behavior Analytics (UEBA) [3, 5]. In a recent foundational work, Moghadam, Cuppens, and Boulahia-Cuppens (2026) [2] established a multi-modal UEBA framework that summarizes enterprise telemetry into fixed daily feature vectors, scores anomalies using complementary detectors (Autoencoders and Isolation Forests), unifies heterogeneous scores via empirical percentile calibration, and surfaces feature attributions using SHAP [23].

Despite these advances, two critical research gaps remain unaddressed:
1. **The Non-Stationary Drift Gap:** Standard UEBA frameworks fix normalization parameters, score calibration baselines, and alert thresholds permanently post-training. In enterprise networks, normal employee routines shift naturally due to organizational restructuring, project deadlines, seasonal cycles, and policy changes [4, 20]. Fixing references under non-stationary drift leads to alert volume volatility, threshold degradation, and analyst fatigue.
2. **The Qualitative Explanation Gap:** Existing explainable UEBA systems evaluate explanations solely through qualitative case studies or manual analyst review. There is no automated, quantitative metric to verify whether the features assigned highest attribution by an explainer genuinely correspond to abnormal behavioral extremities.

### Primary Contributions
In this work, we propose, implement, and empirically validate an adaptive risk–explanation alignment framework:
- **Causal Feature Representation with Leakage Controls:** We construct 15 daily behavioral and temporal features from multi-source audit logs while systematically excluding features that cause temporal lookahead leakage.
- **Drift-Aware Sequential Recalibration:** We implement a causal sliding-window recalibration policy that monitors standardized population shift and updates reference percentiles strictly after scoring current batches.
- **Continuous Risk–Explanation Alignment (REA):** We formulate and validate a continuous, bounded diagnostic metric evaluating explanation-to-risk consistency, verified against Monte Carlo shuffled attribution controls.
- **Controlled Post-Hoc Evaluation on CERT R4.2:** We evaluate our pipeline against all 70 scripted insiders and 966 malicious user-days in CERT R4.2, reporting authentic metrics under extreme class imbalance.
- **Interactive SOC Management Console:** We develop a 7-page Streamlit dashboard matching modern Security Operations Center (SOC) management workflows.

---

## 2. Related Work

### 2.1 Unsupervised UEBA for Insider Threats
Unsupervised anomaly detection constructs a reference profile of normal behavior and flags significant deviations [3, 8, 12]. Prominent paradigms include isolation-based methods (such as Isolation Forest [8], which isolates outliers in sparse feature space) and reconstruction-based neural models (such as Autoencoders [7], which measure anomaly by reconstruction error $\text{MSE}$). Ensembles combining both paradigms benefit from complementary perspectives: Autoencoders identify complex nonlinear deviations, while Isolation Forests identify global rarity [2, 12].

### 2.2 Anomaly Score Calibration
Raw anomaly scores from disparate detector families occupy incomparable numerical ranges (e.g., negative isolation depth vs. unbounded mean squared error) [5]. Moghadam et al. (2026) [2] demonstrated that empirical cumulative distribution function (CDF) percentile calibration outperforms min-max scaling and $z$-score normalization on heavy-tailed enterprise telemetry. We build on this insight by integrating percentile calibration into late fusion:
$$z_{u,d} = \frac{1}{K} \sum_{k=1}^K c^{(k)}_{u,d}$$

### 2.3 Concept Drift in Cybersecurity Telemetry
Concept drift occurs when the statistical properties of observed features change over time [10, 11]. In security telemetry, unmanaged drift causes false alarm storms or blind spots. Prior surveys by Lu et al. (2019) [10] and Gama et al. (2014) [11] emphasize that adaptation mechanisms in high-stakes environments must remain causal, avoiding lookahead contamination where future data influences historical baselines.

---

## 3. Proposed Methodology

The framework architecture comprises five core methodological layers executed in strict chronological order:

```
[Raw Event Telemetry] ──> [User-Day Feature Extraction] ──> [Complementary Scoring (IF + AE)]
                                                                     │
[Adaptive Risk Thresholds] <── [Sequential Drift Recalibration] <── [Percentile Calibration & Late Fusion]
            │
            ▼
[Flagged Screening Alerts] ──> [Kernel SHAP Attribution] ──> [Continuous REA Diagnostic Audit]
```

### 3.1 User–Day Feature Representation and Leakage Safeguards
Raw audit logs (logon/logoff, HTTP traffic, file operations, email communications, and USB device connections) are aggregated into fixed daily vectors $x_{u,d} \in \mathbb{R}^{15}$. 

To preserve causal integrity, we enforce strict temporal boundaries:
- Features represent daily activity counts, after-hours activity ratios, logon timing statistics, and NLP email sentiment polarities.
- Historical rolling statistics calculated over the entire dataset (such as per-user global $z$-scores) are strictly excluded because they leak future distribution statistics into past days.

### 3.2 Complementary Detector Ensemble & Percentile Calibration
1. **Isolation Forest ($f_{\text{IF}}$):** Fitted with 200 isolation trees, random seed 42. Raw scores are negated so that higher values indicate greater anomaly.
2. **Deep Autoencoder ($f_{\text{AE}}$):** Symmetrical 4-layer neural network trained on standardized features using Adam optimizer and MSE loss:
   $$\text{MSE}(x_{u,d}) = \frac{1}{p} \sum_{j=1}^p (x_{u,d}^{(j)} - \hat{x}_{u,d}^{(j)})^2$$
3. **Percentile Calibration:** Raw scores $s^{(k)}_{u,d}$ are mapped to $[0, 1]$ using the empirical cumulative distribution function $F_k$ estimated strictly from the historical training reference:
   $$c^{(k)}_{u,d} = F_k(s^{(k)}_{u,d})$$
4. **Late Fusion:** Fused score $z_{u,d} = 0.5 \cdot c^{(\text{IF})}_{u,d} + 0.5 \cdot c^{(\text{AE})}_{u,d}$.

### 3.3 Drift-Aware Sequential Recalibration
Evaluation data is processed in chronological 7-day batches $B_t$. For each batch:
1. Standardized population shift across features is computed against a 56-day historical reference:
   $$\text{Drift}(B_t, \text{Ref}) = \frac{1}{p} \sum_{j=1}^p \frac{|\mu_{j, B_t} - \mu_{j, \text{Ref}}|}{\sigma_{j, \text{Ref}}}$$
2. The batch is scored using the threshold established *prior* to observing $B_t$.
3. If $\text{Drift} \ge \delta_{\text{limit}}$ (calibrated on training history as $0.0237$), the score reference is updated to include $B_t$ for subsequent batches. Lookahead leakage is impossible.

### 3.4 Continuous Risk–Explanation Alignment (REA)
To quantitatively audit explainability, we formulate continuous REA:
$$\text{REA}_i = \sum_{f \in J_k} w_f \cdot C_f$$
where $w_f = \frac{|\phi_f|}{\sum_{j \in J_k} |\phi_j|}$ represents normalized SHAP attribution mass, $E_f = 1 - \exp(-|v_f| / \tau)$ represents continuous feature extremity, and $C_f$ enforces directional concordance between attribution sign and deviation sign.

---

## 4. Experimental Setup

- **Benchmark Dataset:** CMU SEI CERT Insider Threat Dataset Release R4.2.
- **Volume:** 330,452 user-day records across 1,000 dense enterprise users (January 2, 2010 to May 17, 2011).
- **Split:** Strictly chronological split on December 17, 2010.
  - Training Period: 239,854 rows (70% unique dates).
  - Testing Period: 90,598 rows (30% unique dates).
- **Ground Truth:** Derived post-hoc from the 70 official R4.2 scenario answer files, identifying 966 malicious user-days total, with 266 falling within the test period (0.29% base rate).

---

## 5. Results & Discussion

### 5.1 Anomaly Screening Performance
Evaluated on the 90,598 test instances at the 98th percentile screening threshold:

| Model | Test Rows | Alerts | Alert Rate | Precision | Recall | F1-Score | FPR | TNR | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Isolation Forest** | 90,598 | 1,576 | 1.74% | 0.000635 | 0.003759 | 0.001086 | 0.017436 | 0.982564 | 0.681382 | 0.004558 |
| **Autoencoder** | 90,598 | 1,645 | 1.82% | 0.000000 | 0.000000 | 0.000000 | 0.018211 | 0.981789 | **0.783811** | **0.007158** |
| **Combined Late Fusion** | 90,598 | **1,540** | **1.70%** | **0.001299** | **0.007519** | **0.002215** | **0.017026** | **0.982974** | 0.758549 | 0.005916 |

Late fusion achieves the lowest false-alarm rate (1.70%) and highest True Negative Rate (98.30%) while doubling detected true positives compared to standalone detectors.

### 5.2 Incident Window Coverage
Across the 20 scripted insider actors active during the test period:
- Isolation Forest flagged activity in 3 incident windows (15.0% coverage).
- Autoencoder flagged activity in 1 incident window (5.0% coverage).
- Combined Late Fusion flagged activity in 2 incident windows (10.0% coverage).

### 5.3 Adaptive Policy Comparison
Comparing fixed baseline against continuous and drift-triggered adaptation across 22 chronological test batches:
- **Fixed Baseline:** 1,576 alerts (1.74% alert rate).
- **Continuous Adaptive:** 2,056 alerts (2.27% alert rate) — inflated alert workload by 30.5%.
- **Drift-Triggered Adaptation:** 1,795 alerts (1.98% alert rate) — detected 10 drift events, stabilizing alert volume during quiescent periods while updating thresholds during verified shifts.

### 5.4 REA Validation and Shuffled Attribution Control
Evaluating continuous REA across genuine SHAP attributions versus 30 Monte Carlo random attribution permutations:
- **Genuine SHAP REA:** **0.9928** $\pm 0.0060$
- **Shuffled Control REA:** **0.6014** $\pm 0.0294$
- **Conclusion:** Randomly shuffling attributions drops REA by 39.14 percentage points, proving that REA provides strong discriminative signal verifying that model explanations correlate with genuine behavioral extremities.

---

## 6. Threats to Validity and Research Limitations

1. **Unsupervised Nature of Screening:** Anomaly detection identifies behavioral departures from baseline routines, not criminal intent. Benign deviations (e.g. system maintenance or urgent deadlines) are flagged alongside threats.
2. **Extreme Class Imbalance:** Malicious user-days represent only 0.29% of test data. Precision must be interpreted in conjunction with operational alert capacity and TNR.
3. **Synthetic Benchmark Nature:** CERT R4.2 is a synthetic benchmark with scripted attack rules; real enterprise environments feature higher noise, missing telemetry, and unstructured organizational dynamics.

---

## 7. Conclusion

This paper introduced an adaptive risk–explanation alignment framework for insider-threat anomaly screening. By combining causal daily feature engineering, complementary Autoencoder and Isolation Forest scoring, percentile calibration, sequential drift recalibration, and continuous REA explainability auditing, the framework addresses key operational vulnerabilities of static UEBA systems. Validated on CMU SEI CERT R4.2, the system maintains high specificity (98.30% TNR) while providing verified, non-saturating explanation consistency diagnostics.

---

## References

1. R. Sommer and V. Paxson, "Outside the closed world: On using machine learning for network intrusion detection," in *IEEE Symposium on Security and Privacy (S&P)*, 2010, pp. 305–316.
2. N. Baghalizadeh Moghadam, F. Cuppens, and N. Boulahia-Cuppens, "Explainable multi-modal unsupervised learning for insider threat detection in enterprise environments," *Journal of Information Security and Applications*, vol. 102, p. 104581, 2026.
3. V. Chandola, A. Banerjee, and V. Kumar, "Anomaly detection: A survey," *ACM Computing Surveys*, vol. 41, no. 3, pp. 1–58, 2009.
4. A. L. Buczak and E. Guven, "A survey of data mining and machine learning methods for cyber security intrusion detection," *IEEE Communications Surveys & Tutorials*, vol. 18, no. 2, pp. 1153–1176, 2016.
5. H.-P. Kriegel, P. Kröger, E. Schubert, and A. Zimek, "Interpreting and unifying outlier scores," in *SIAM International Conference on Data Mining (SDM)*, 2011, pp. 13–24.
6. A. Zimek, E. Schubert, and H.-P. Kriegel, "A survey on unsupervised outlier detection in high-dimensional numerical data," *Statistical Analysis and Data Mining*, vol. 5, no. 5, pp. 363–387, 2012.
7. M. Sakurada and T. Yairi, "Anomaly detection using autoencoders with nonlinear dimensionality reduction," in *MLSDA Workshop*, ACM, 2014, pp. 4–11.
8. F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in *IEEE International Conference on Data Mining (ICDM)*, 2008, pp. 413–422.
9. F. L. Greitzer and R. E. Hohimer, "Modeling human behavior to anticipate insider attacks," *Journal of Strategic Security*, vol. 4, no. 2, pp. 25–48, 2011.
10. P. A. Legg, O. Buckley, M. Goldsmith, and S. Creese, "A survey of insider threat detection research," *Journal of Network and Computer Applications*, vol. 88, pp. 19–52, 2017.
11. J. Glasser and B. Lindauer, "Bridging the gap: A pragmatic approach to generating insider threat data," in *IEEE Security and Privacy Workshops (SPW)*, 2013, pp. 98–104.
12. D. C. Le and N. Zincir-Heywood, "Anomaly detection for insider threats using unsupervised ensembles," *IEEE Transactions on Network and Service Management*, vol. 18, no. 2, pp. 1152–1164, 2021.
13. S. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under concept drift: A review," *IEEE Transactions on Knowledge and Data Engineering*, vol. 31, no. 12, pp. 2346–2363, 2019.
14. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, pp. 1–37, 2014.
15. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017, pp. 4765–4774.
16. B. Lindauer, "Insider threat test dataset," Carnegie Mellon University, Software Engineering Institute, KiltHub Dataset, 2020. doi: 10.1184/R1/12841247.v1.
