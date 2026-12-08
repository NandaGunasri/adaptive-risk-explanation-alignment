# Research Audit Deliverable 12: Missing Work and Prioritized Engineering Roadmap

**Project:** Adaptive Risk-Explanation Alignment for Insider-Threat Anomaly Screening  
**Audit Date:** October 31, 2026  
**Auditor:** Senior Research Engineer, Machine Learning Research Scientist, Cybersecurity Specialist, and IEEE Reviewer  

---

## 1. Roadmap Organization

The roadmap is organized into four hierarchical priority tiers:
- **P0: Research Validity (Mandatory for scientific integrity)**
- **P1: Core Research Contributions (Mandatory for paper claims)**
- **P2: Experimental Strength (Strengthens conference peer review defense)**
- **P3: Product, Usability, & Presentation (Final-year demo and publication packaging)**

---

## 2. P0: Research Validity (Immediate Scientific Fixes)

### Task P0-1: Repair Broken Legacy Imports in `src/run_experiment.py`
- **Priority:** P0 (Code Quality & Packaging)
- **Current Status:** FAILED (`ImportError: cannot import name 'evaluate_labels' from 'src.evaluation'`).
- **Scientific Impact:** Automated code auditors and reviewers running Python files in `src/` will encounter execution crashes.
- **File to Modify:** `src/run_experiment.py`
- **Functions to Modify:** Imports and evaluation calls (Lines 12, 105–115).
- **Proposed Change:**
  - Update imports from `src.evaluation` to import `evaluate_detection_performance` and `ranking_stability_jaccard`.
  - Refactor line calls to pass `y_true`, `anomaly_scores`, and `alert_threshold`.
- **Validation Test:** Run `python src/run_experiment.py --synthetic`.
- **Expected Artifact:** Clean completion without traceback; generates synthetic smoke results.
- **Estimated Complexity:** Low (15 minutes).
- **Dependencies:** None.

### Task P0-2: Modernize or Archive Legacy Test Script `src/test_rea_metric.py`
- **Priority:** P0 (Testing Suite Integrity)
- **Current Status:** FAILED (`ImportError: cannot import name 'candidate_rea_score' from 'src.rea'`).
- **Scientific Impact:** Causes `unittest discover -s src` to fail.
- **File to Modify:** `src/test_rea_metric.py`
- **Proposed Change:** Update script to test `rea_row_scores` and `compute_directional_alignment`, or relocate/archive it into a `legacy/` subfolder since formal unit testing is already handled by `tests/test_rea.py`.
- **Validation Test:** Run `python src/test_rea_metric.py`.
- **Expected Artifact:** All assertions pass without import error.
- **Estimated Complexity:** Low (10 minutes).
- **Dependencies:** None.

### Task P0-3: Harmonize Manuscript Split & Volume Descriptions
- **Priority:** P0 (Empirical Accuracy)
- **Current Status:** Partially inconsistent (Paper states "70/30 split", which strictly applies to calendar dates, while row partition is 72.58% / 27.42%).
- **Scientific Impact:** Reviewers will detect discrepancies between reported percentages and calculated row proportions.
- **File to Modify:** `reports/RESEARCH_PAPER.md` (Abstract, Section 4).
- **Proposed Change:** Explicitly state: *"70% of chronological dates (239,854 rows / 72.58%) for training and 30% of dates (90,598 rows / 27.42%) for testing."*
- **Validation Test:** Textual cross-verification against `results/experiment_config.json`.
- **Estimated Complexity:** Low (15 minutes).
- **Dependencies:** None.

---

## 3. P1: Core Research Contributions (Methodological Refinements)

### Task P1-1: Harmonize SHAP Background Sample Size Documentation
- **Priority:** P1 (Reproducibility Transparency)
- **Current Status:** Inconsistent across artifacts (Dashboard says 100, `explainability.py` defaults to 100, but `run_shap_experiment.py` uses $N=20$).
- **Scientific Impact:** Inability to reproduce exact SHAP attribution numbers if background size is ambiguously reported.
- **Files to Modify:**
  1. `dashboard/app.py` (Line 399: update text to `Background=20 train samples`).
  2. `reports/RESEARCH_PAPER.md` (Section 3.2: declare $N=20$ deterministic training background samples).
- **Validation Test:** Inspect Streamlit UI Page 1 and paper text.
- **Expected Artifact:** Consistent reporting across code, UI, and paper.
- **Estimated Complexity:** Low (10 minutes).
- **Dependencies:** None.

### Task P1-2: Clarify Feature Drift Window (56 Days) vs. Score Recalibration Buffer (5,000 Samples)
- **Priority:** P1 (Scientific Defensibility)
- **Current Status:** Implemented in code but conflated in manuscript text.
- **Scientific Impact:** An IEEE reviewer will note that 5,000 user-days does not equal 56 days for a 1,000-user enterprise.
- **File to Modify:** `reports/RESEARCH_PAPER.md` (Section 3.3).
- **Proposed Change:** Detail the dual-scale adaptation architecture:
  - Macro-scale feature drift monitoring uses a 56-day sliding window (~37,000 user-days) to detect structural population shifts.
  - Micro-scale score recalibration maintains a 5,000-sample high-recency buffer (~7 business days) to update alert quantiles dynamically.
- **Validation Test:** Manuscript reading and conceptual alignment review.
- **Estimated Complexity:** Low (20 minutes).
- **Dependencies:** None.

### Task P1-3: Integrate Feature-Deletion Fidelity Table and Plot in Manuscript
- **Priority:** P1 (Explainability Rigor)
- **Current Status:** Experiment executed and saved in `results/feature_deletion_fidelity.csv` and `results/figures/fig5_feature_deletion_fidelity.pdf`, but omitted from the text of `reports/RESEARCH_PAPER.md`.
- **Scientific Impact:** IEEE reviewers frequently demand proof of explanation fidelity (e.g., that deleting top features actually degrades model confidence).
- **File to Modify:** `reports/RESEARCH_PAPER.md` (Section 5.4).
- **Proposed Change:** Insert Table 5 and discussion detailing the 16.9%, 37.2%, 56.8%, and 103.8% score drops observed when masking top 1, 2, 3, and 5 features.
- **Validation Test:** Verify figure reference and numerical alignment.
- **Estimated Complexity:** Medium (30 minutes).
- **Dependencies:** None.

---

## 4. P2: Experimental Strength (Strengthening Peer Review Readiness)

### Task P2-1: Integrated SHAP for Combined Late Fusion (Future Work / Extension)
- **Priority:** P2 (Methodological Completeness)
- **Current Status:** PARTIALLY IMPLEMENTED (SHAP explains Isolation Forest only; Autoencoder uses feature reconstruction error).
- **Scientific Impact:** Presenting Late Fusion as the primary model while explaining only Isolation Forest leaves a minor gap.
- **Files to Modify:** `src/explainability.py`, `src/run_shap_experiment.py`.
- **Proposed Change:** Construct an ensemble wrapper function $f_{\text{ensemble}}(x) = 0.5 \cdot F_{\text{IF}}(f_{\text{IF}}(x)) + 0.5 \cdot F_{\text{AE}}(f_{\text{AE}}(x))$ and pass this composite callable into `shap.KernelExplainer`.
- **Validation Test:** Run SHAP on top 10 samples with the composite callable.
- **Expected Artifact:** `experiments/results/ensemble_shap_explanations.csv`.
- **Estimated Complexity:** High (2–3 hours).
- **Dependencies:** P1-1.

### Task P2-2: Add Statistical Significance Test for REA Controls
- **Priority:** P2 (Reviewer Defense)
- **Current Status:** Means and standard deviations reported (0.9928 $\pm$ 0.0060 vs 0.6014 $\pm$ 0.0294).
- **Scientific Impact:** Formal statistical hypothesis test confirms that the attribution drop is statistically significant.
- **File to Modify:** `src/run_rea_experiment.py`.
- **Proposed Change:** Compute paired Student's $t$-test and Wilcoxon signed-rank test comparing genuine vs shuffled trials; log $p$-value and Cohen's $d$ effect size.
- **Validation Test:** Run `python src/run_rea_experiment.py`.
- **Expected Artifact:** `results/rea_statistical_tests.json`.
- **Estimated Complexity:** Low (30 minutes).
- **Dependencies:** None.

---

## 5. P3: Product, Usability, & Presentation

### Task P3-1: Clean Repository Root of Temporary Files
- **Priority:** P3 (Repository Hygiene)
- **Current Status:** `project_audit_report.txt` (145 KB raw terminal dump) sits in root.
- **Action:** Archive into `reports/legacy_logs/` or delete, keeping root clean.
- **Complexity:** Trivial (2 minutes).

### Task P3-2: Streamlit Dashboard UI Refinement
- **Priority:** P3 (Demo Readiness)
- **Current Status:** Operational with 7 pages.
- **Action:** Update Page 1 system attribute card to show exact 72.58% / 27.42% split rows and background sample size $N=20$.
- **Complexity:** Low (15 minutes).

---

## 6. Execution Dependency Graph

```
[P0-1: Fix run_experiment.py] ──> Clean Repository State
[P0-2: Fix test_rea_metric.py] ──> Unittest Suite Cleanliness
[P0-3: Clarify Date Split]    ──┐
[P1-1: Harmonize SHAP N=20]   ──┼──> [P1-3: Insert Fidelity Table] ──> [Final IEEE Paper Submission]
[P1-2: Clarify Buffer/Window] ──┘
[P2-2: Add Significance Test] ──> [Strengthen Reviewer Defense]
[P3-1: Clean Temporary Dumps] ──> [Polished Release ZIP]
```
