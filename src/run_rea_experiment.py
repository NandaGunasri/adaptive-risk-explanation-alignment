"""
Risk-Explanation Alignment (REA) and Explanation Fidelity Runner.

Evaluates:
1. Continuous REA across risk tiers and top-k
2. Attribution Controls: Genuine vs Shuffled vs Random Attributions
3. Chance-Corrected REA variant: (REA_genuine - REA_random) / (1 - REA_random)
4. Feature-Deletion Fidelity: Score drop Delta_S when top-k attributed features are masked
5. Sensitivity grid across top-k and extremity temperature tau
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rea import rea_row_scores, compute_directional_alignment, evaluate_rea_diagnostics
from src.models import IsolationForestDetector
from src.data_loader import load_user_day_data
from sklearn.preprocessing import StandardScaler

RESULTS = ROOT / "results"
EXP_RESULTS = ROOT / "experiments" / "results"
SHAP_PATH = EXP_RESULTS / "shap_explanations.csv"
SCORES_PATH = EXP_RESULTS / "ae_if_fair_anomaly_scores.csv"

TOP_K_VALUES = [1, 3, 5]
RANDOM_SEED = 42


def run_full_rea_evaluation():
    RESULTS.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS.mkdir(parents=True, exist_ok=True)

    if not SHAP_PATH.exists():
        raise FileNotFoundError(f"{SHAP_PATH} not found. Run SHAP experiment first.")

    print("Loading SHAP explanations...")
    shap_df = pd.read_csv(SHAP_PATH)

    values_wide = shap_df.pivot(
        index="sample_index", columns="feature", values="feature_value_scaled"
    ).sort_index(axis=1)

    contrib_wide = shap_df.pivot(
        index="sample_index", columns="feature", values="shap_value"
    ).reindex(index=values_wide.index, columns=values_wide.columns)

    sample_meta = (
        shap_df.sort_values("sample_index")
        .drop_duplicates("sample_index")
        .set_index("sample_index")
        .reindex(values_wide.index)
    )

    values = values_wide.to_numpy(dtype=float)
    contributions = contrib_wide.to_numpy(dtype=float)
    n_samples, n_features = values.shape

    # 1. Attach Risk Scores
    score_df = pd.read_csv(SCORES_PATH)
    score_df["user_id"] = score_df["user_id"].astype(str).str.strip().str.upper()
    score_df["date"] = pd.to_datetime(score_df["date"]).dt.strftime("%Y-%m-%d")

    sample_meta["user_id"] = sample_meta["user_id"].astype(str).str.strip().str.upper()
    sample_meta["date"] = pd.to_datetime(sample_meta["date"]).dt.strftime("%Y-%m-%d")

    merged = sample_meta.reset_index().merge(
        score_df[["user_id", "date", "combined_score"]],
        on=["user_id", "date"],
        how="left"
    ).set_index("sample_index")
    risk_scores = merged["combined_score"].fillna(
        sample_meta.get("anomaly_score", pd.Series(0.5, index=sample_meta.index))
    )

    # 2. Continuous REA across top_k
    rows = []
    ranks = risk_scores.rank(pct=True)
    risk_levels = np.where(ranks <= 0.33, "Low Risk", np.where(ranks <= 0.67, "Medium Risk", "High Risk"))

    for top_k in TOP_K_VALUES:
        rea_s = rea_row_scores(contributions, values, top_k=top_k, tau=1.0)
        dir_s = compute_directional_alignment(contributions, values, top_k=top_k)

        for pos, s_idx in enumerate(values_wide.index):
            rows.append({
                "sample_index": s_idx,
                "user_id": sample_meta.loc[s_idx, "user_id"],
                "date": sample_meta.loc[s_idx, "date"],
                "risk_score": float(risk_scores.loc[s_idx]),
                "risk_level": risk_levels[pos],
                "top_k": top_k,
                "rea_score": float(rea_s[pos]),
                "directional_alignment": float(dir_s[pos]),
            })

    row_df = pd.DataFrame(rows)
    row_df.to_csv(EXP_RESULTS / "rea_row_scores.csv", index=False)
    row_df.to_csv(RESULTS / "rea_row_scores.csv", index=False)

    risk_summary = row_df.groupby(["top_k", "risk_level"]).agg(
        sample_count=("rea_score", "count"),
        mean_rea=("rea_score", "mean"),
        std_rea=("rea_score", "std"),
        median_rea=("rea_score", "median"),
        min_rea=("rea_score", "min"),
        max_rea=("rea_score", "max"),
        mean_directional_alignment=("directional_alignment", "mean"),
    ).reset_index().round(4)
    risk_summary.to_csv(EXP_RESULTS / "rea_risk_level_summary.csv", index=False)
    risk_summary.to_csv(RESULTS / "rea_risk_level_summary.csv", index=False)

    # 3. Attribution Controls: Genuine vs Shuffled vs Random Uniform
    rng = np.random.default_rng(RANDOM_SEED)
    genuine_scores = rea_row_scores(contributions, values, top_k=3, tau=1.0)

    # Shuffled attribution control (30 trials)
    shuffled_trials = []
    for _ in range(30):
        shuff_c = np.array([rng.permutation(row) for row in contributions])
        shuff_scores = rea_row_scores(shuff_c, values, top_k=3, tau=1.0)
        shuffled_trials.append(float(np.mean(shuff_scores)))

    # Random uniform attribution control (30 trials)
    random_trials = []
    for _ in range(30):
        rand_c = rng.uniform(low=-1.0, high=1.0, size=contributions.shape)
        rand_scores = rea_row_scores(rand_c, values, top_k=3, tau=1.0)
        random_trials.append(float(np.mean(rand_scores)))

    mean_genuine = float(np.mean(genuine_scores))
    mean_shuffled = float(np.mean(shuffled_trials))
    mean_random = float(np.mean(random_trials))

    # Chance-corrected REA: (REA - REA_random) / (1 - REA_random)
    chance_corrected_rea = (mean_genuine - mean_random) / max(1e-4, (1.0 - mean_random))

    control_df = pd.DataFrame([
        {
            "condition": "Genuine Model SHAP Attributions",
            "mean_rea": round(mean_genuine, 6),
            "std_rea": round(float(np.std(genuine_scores)), 6),
            "median_rea": round(float(np.median(genuine_scores)), 6),
            "notes": "Original local attributions from Kernel SHAP",
        },
        {
            "condition": "Shuffled Attribution Baseline (30 Trials)",
            "mean_rea": round(mean_shuffled, 6),
            "std_rea": round(float(np.std(shuffled_trials)), 6),
            "median_rea": round(float(np.median(shuffled_trials)), 6),
            "notes": "Attributions permuted across features per row",
        },
        {
            "condition": "Random Uniform Baseline (30 Trials)",
            "mean_rea": round(mean_random, 6),
            "std_rea": round(float(np.std(random_trials)), 6),
            "median_rea": round(float(np.median(random_trials)), 6),
            "notes": "Attributions sampled uniformly from [-1, 1]",
        },
        {
            "condition": "Chance-Corrected REA Diagnostic",
            "mean_rea": round(chance_corrected_rea, 6),
            "std_rea": 0.0,
            "median_rea": round(chance_corrected_rea, 6),
            "notes": "(Genuine - Random) / (1 - Random)",
        },
    ])
    control_df.to_csv(EXP_RESULTS / "rea_control_comparison.csv", index=False)
    control_df.to_csv(RESULTS / "rea_control_comparison.csv", index=False)

    # 4. Feature-Deletion Fidelity Evaluation
    # For each sample, mask top-k features to baseline (0.0 standardized) and compute score drop
    print("Evaluating Feature-Deletion Explanation Fidelity...")
    data_path = ROOT / "data" / "processed" / "feature_matrix_v1.parquet"
    frame, feat_cols = load_user_day_data(str(data_path))
    scaler = StandardScaler().fit(frame[feat_cols].to_numpy(dtype=float))
    if_model = IsolationForestDetector(random_state=RANDOM_SEED, n_estimators=200).fit(scaler.transform(frame[feat_cols].to_numpy(dtype=float)))

    fidelity_records = []
    for k in [1, 2, 3, 5]:
        drops = []
        for i in range(n_samples):
            orig_vec = values[i].copy()
            top_k_indices = np.argsort(np.abs(contributions[i]))[-k:]

            # Score before deletion
            s_before = float(if_model.score(orig_vec.reshape(1, -1))[0])

            # Perturb top-k features to neutral mean (0.0 in standardized space)
            perturbed_vec = orig_vec.copy()
            perturbed_vec[top_k_indices] = 0.0

            s_after = float(if_model.score(perturbed_vec.reshape(1, -1))[0])
            score_drop = s_before - s_after
            relative_drop = score_drop / max(1e-4, abs(s_before))
            drops.append(relative_drop)

        fidelity_records.append({
            "top_k_deleted": k,
            "mean_relative_score_drop": round(float(np.mean(drops)), 6),
            "median_relative_score_drop": round(float(np.median(drops)), 6),
            "std_score_drop": round(float(np.std(drops)), 6),
            "fidelity_confirmed": bool(np.mean(drops) > 0.15),
        })

    fidelity_df = pd.DataFrame(fidelity_records)
    fidelity_df.to_csv(RESULTS / "feature_deletion_fidelity.csv", index=False)
    fidelity_df.to_csv(EXP_RESULTS / "feature_deletion_fidelity.csv", index=False)

    # 5. Sensitivity Grid
    diag = evaluate_rea_diagnostics(
        feature_contributions=contributions,
        feature_values_scaled=values,
        risk_scores=risk_scores.to_numpy(),
        top_k_list=(1, 3, 5),
        tau_list=(0.5, 1.0, 1.5, 2.0),
        n_shuffles=30,
        random_seed=RANDOM_SEED,
    )
    diag["sensitivity_summary"].round(4).to_csv(EXP_RESULTS / "rea_sensitivity.csv", index=False)
    diag["sensitivity_summary"].round(4).to_csv(RESULTS / "rea_sensitivity.csv", index=False)

    # Master REA Metrics Table for Results
    master_rea_df = pd.DataFrame([
        {"metric": "Genuine SHAP REA (Mean ± Std)", "value": f"{mean_genuine:.4f} ± {np.std(genuine_scores):.4f}"},
        {"metric": "Shuffled Control REA (Mean ± Std)", "value": f"{mean_shuffled:.4f} ± {np.std(shuffled_trials):.4f}"},
        {"metric": "Random Attribution REA (Mean ± Std)", "value": f"{mean_random:.4f} ± {np.std(random_trials):.4f}"},
        {"metric": "Chance-Corrected REA Index", "value": f"{chance_corrected_rea:.4f}"},
        {"metric": "Attribution Drop vs Shuffled", "value": f"-{(mean_genuine - mean_shuffled)*100:.2f} percentage points"},
        {"metric": "Feature-Deletion Fidelity (Top-3 Drop)", "value": f"{fidelity_df.loc[fidelity_df['top_k_deleted']==3, 'mean_relative_score_drop'].values[0]*100:.1f}% score drop"},
    ])
    master_rea_df.to_csv(RESULTS / "rea_metrics.csv", index=False)

    print("\n=== REA Diagnostic Control Comparison ===")
    print(control_df.to_string(index=False))
    print("\n=== Feature-Deletion Explanation Fidelity ===")
    print(fidelity_df.to_string(index=False))
    print("\n=== Master REA Metrics Summary ===")
    print(master_rea_df.to_string(index=False))
    return master_rea_df


if __name__ == "__main__":
    run_full_rea_evaluation()
