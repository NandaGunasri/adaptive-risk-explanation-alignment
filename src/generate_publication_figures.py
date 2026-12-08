"""
Publication Figures Generator for Conference Paper.

Generates high-resolution publication-quality plots:
1. Fig 1: ROC and PR curves for Isolation Forest, Autoencoder, and Combined Late Fusion
2. Fig 2: Standardized population shift timeline and adaptive threshold trajectory
3. Fig 3: REA attribution control distributions (Genuine vs Shuffled vs Random)
4. Fig 4: Drift-threshold sensitivity curve
5. Fig 5: Feature-deletion explanation fidelity curve
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXP_RESULTS = ROOT / "experiments" / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set publication style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
})


def generate_all_figures():
    print("Generating Publication Figures in results/figures/...")

    # -------------------------------------------------------------
    # Fig 1: ROC and PR Curves on CERT R4.2 Test Set
    # -------------------------------------------------------------
    scores_path = EXP_RESULTS / "ae_if_fair_anomaly_scores.csv"
    gt_path = ROOT / "data" / "processed" / "cert_r42_ground_truth_user_days.csv"

    if scores_path.exists() and gt_path.exists():
        df_scores = pd.read_csv(scores_path)
        df_gt = pd.read_csv(gt_path)

        df_scores["lookup"] = df_scores["user_id"].astype(str).str.strip().str.upper() + "_" + pd.to_datetime(df_scores["date"]).dt.strftime("%Y-%m-%d")
        gt_keys = set(df_gt["user_id"].astype(str).str.strip().str.upper() + "_" + pd.to_datetime(df_gt["date"]).dt.strftime("%Y-%m-%d"))
        y_true = df_scores["lookup"].isin(gt_keys).astype(int).to_numpy()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)

        # Models to plot
        models = [
            ("Isolation Forest", df_scores["if_calibrated"], "#2b5c8f", "--"),
            ("Autoencoder", df_scores["ae_calibrated"], "#d95f02", "-."),
            ("Combined Late Fusion", df_scores["combined_score"], "#1b9e77", "-"),
        ]

        for label, score_s, color, ls in models:
            fpr, tpr, _ = roc_curve(y_true, score_s)
            prec, rec, _ = precision_recall_curve(y_true, score_s)
            ax1.plot(fpr, tpr, label=label, color=color, linestyle=ls, linewidth=1.8)
            ax2.plot(rec, prec, label=label, color=color, linestyle=ls, linewidth=1.8)

        ax1.plot([0, 1], [0, 1], "k:", label="Random Chance", linewidth=1.0)
        ax1.set_xlabel("False Positive Rate (FPR)")
        ax1.set_ylabel("True Positive Rate (TPR)")
        ax1.set_title("(a) Receiver Operating Characteristic (ROC)")
        ax1.set_xlim([-0.02, 1.02])
        ax1.set_ylim([-0.02, 1.02])
        ax1.legend(loc="lower right", frameon=True)

        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title("(b) Precision-Recall (PR) Curve")
        ax2.set_xlim([-0.02, 1.02])
        ax2.set_ylim([-0.002, 0.05])  # Imbalance zoom
        ax2.legend(loc="upper right", frameon=True)

        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig1_roc_pr_curves.png")
        fig.savefig(FIG_DIR / "fig1_roc_pr_curves.pdf")
        plt.close(fig)
        print(" Saved Fig 1: ROC and PR curves")

    # -------------------------------------------------------------
    # Fig 2: Drift Timeline and Adaptive Threshold Trajectory
    # -------------------------------------------------------------
    log_path = EXP_RESULTS / "drift_triggered_batch_log.csv"
    if log_path.exists():
        df_log = pd.read_csv(log_path)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=300, sharex=True)

        x_batches = np.arange(1, len(df_log) + 1)

        # Plot Drift Score
        ax1.plot(x_batches, df_log["drift_score"], marker="o", color="#2b5c8f", linewidth=1.8, label="Population Shift Score")
        ax1.axhline(0.023748, color="#d95f02", linestyle="--", linewidth=1.5, label="Calibrated Drift Cutoff (0.0237)")
        ax1.set_ylabel("Standardized Drift")
        ax1.set_title("(a) Batch-Level Feature Population Shift Timeline")
        ax1.legend(loc="upper left", frameon=True)

        # Plot Thresholds
        ax2.plot(x_batches, df_log["fixed_threshold"], color="#666666", linestyle=":", linewidth=1.5, label="Fixed Baseline Threshold")
        ax2.plot(x_batches, df_log["continuous_threshold"], color="#7570b3", linestyle="--", linewidth=1.5, label="Continuous Adaptive Threshold")
        ax2.plot(x_batches, df_log["triggered_threshold"], color="#1b9e77", marker="s", markersize=4, linewidth=1.8, label="Drift-Triggered Threshold")
        ax2.set_xlabel("7-Day Test Batch Number")
        ax2.set_ylabel("Screening Threshold")
        ax2.set_title("(b) Screening Threshold Trajectory under Concept Drift")
        ax2.set_xticks(x_batches[::2])
        ax2.legend(loc="lower right", frameon=True)

        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig2_drift_and_threshold_trajectory.png")
        fig.savefig(FIG_DIR / "fig2_drift_and_threshold_trajectory.pdf")
        plt.close(fig)
        print(" Saved Fig 2: Drift timeline and threshold trajectory")

    # -------------------------------------------------------------
    # Fig 3: REA Diagnostic Control Comparison
    # -------------------------------------------------------------
    rea_ctrl_path = RESULTS / "rea_control_comparison.csv"
    if rea_ctrl_path.exists():
        df_ctrl = pd.read_csv(rea_ctrl_path)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=300)

        conditions = ["Genuine SHAP", "Shuffled Baseline", "Random Baseline", "Chance-Corrected"]
        means = df_ctrl["mean_rea"].values
        stds = df_ctrl["std_rea"].values
        colors = ["#1b9e77", "#d95f02", "#7570b3", "#2b5c8f"]

        bars = ax.bar(conditions, means, yerr=stds, capsize=5, color=colors, alpha=0.85, width=0.55, edgecolor="black")
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.3f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_ylabel("Risk–Explanation Alignment (REA)")
        ax.set_title("REA Attribution Control Comparison (30 Monte Carlo Trials)")
        ax.set_ylim([0, 1.15])
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig3_rea_control_distributions.png")
        fig.savefig(FIG_DIR / "fig3_rea_control_distributions.pdf")
        plt.close(fig)
        print(" Saved Fig 3: REA control distributions")

    # -------------------------------------------------------------
    # Fig 4: Drift-Threshold Sensitivity
    # -------------------------------------------------------------
    sens_path = RESULTS / "drift_sensitivity.csv"
    if sens_path.exists():
        df_sens = pd.read_csv(sens_path)
        fig, ax1 = plt.subplots(figsize=(7.5, 3.8), dpi=300)

        ax2 = ax1.twinx()
        l1 = ax1.plot(df_sens["drift_limit"], df_sens["drift_triggers"], "o-", color="#2b5c8f", linewidth=1.8, label="Drift Triggers (Batches)")
        l2 = ax2.plot(df_sens["drift_limit"], df_sens["overall_alert_rate"] * 100, "s--", color="#d95f02", linewidth=1.8, label="Overall Alert Rate (%)")

        ax1.set_xlabel("Drift Threshold Cutoff (delta_limit)")
        ax1.set_ylabel("Drift Trigger Count", color="#2b5c8f")
        ax2.set_ylabel("Screening Alert Rate (%)", color="#d95f02")
        ax1.set_title("Sensitivity of Drift Triggers and Alert Volume to delta_limit")

        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="center right", frameon=True)

        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig4_drift_sensitivity_curve.png")
        fig.savefig(FIG_DIR / "fig4_drift_sensitivity_curve.pdf")
        plt.close(fig)
        print(" Saved Fig 4: Drift sensitivity curve")

    # -------------------------------------------------------------
    # Fig 5: Feature-Deletion Explanation Fidelity
    # -------------------------------------------------------------
    fidel_path = RESULTS / "feature_deletion_fidelity.csv"
    if fidel_path.exists():
        df_fidel = pd.read_csv(fidel_path)
        fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=300)

        k_vals = df_fidel["top_k_deleted"].values
        drops = df_fidel["mean_relative_score_drop"].values * 100
        errors = df_fidel["std_score_drop"].values * 100

        ax.plot(k_vals, drops, "o-", color="#1b9e77", linewidth=2.0, markersize=6, label="Mean Relative Anomaly Score Drop")
        ax.fill_between(k_vals, drops - errors, drops + errors, color="#1b9e77", alpha=0.15)
        ax.axhline(50, color="gray", linestyle=":", label="50% Score Reduction Reference")

        for x, y in zip(k_vals, drops):
            ax.annotate(f"{y:.1f}%", xy=(x, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

        ax.set_xlabel("Top-k Influential Features Deleted (Masked to Zero)")
        ax.set_ylabel("Relative Anomaly Score Drop (%)")
        ax.set_title("Explanation Fidelity: Impact of Deleting Top-Attributed Features")
        ax.set_xticks(k_vals)
        ax.set_ylim([0, 130])
        ax.legend(loc="upper left", frameon=True)

        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig5_feature_deletion_fidelity.png")
        fig.savefig(FIG_DIR / "fig5_feature_deletion_fidelity.pdf")
        plt.close(fig)
        print(" Saved Fig 5: Feature-deletion fidelity curve")

    print("All 5 publication figures successfully generated in results/figures/!")


if __name__ == "__main__":
    generate_all_figures()
