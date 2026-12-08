
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
SHAP_PATH = RESULTS / "shap_explanations.csv"

def main():
    if not SHAP_PATH.exists():
        raise FileNotFoundError(f"Missing file: {SHAP_PATH}")

    df = pd.read_csv(SHAP_PATH)

    required = {
        "sample_index", "shap_value", "anomaly_score"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["shap_value"] = pd.to_numeric(
        df["shap_value"], errors="raise"
    )

    # Calculate direction measures for each explained sample.
    rows = []

    for sample_id, group in df.groupby("sample_index", sort=True):
        shap = group["shap_value"].to_numpy(dtype=float)
        total = np.abs(shap).sum()

        if not np.isfinite(shap).all():
            raise ValueError(f"Non-finite SHAP values for {sample_id}")

        if total > 1e-12:
            positive_mass = np.abs(shap[shap > 0]).sum() / total
            negative_mass = np.abs(shap[shap < 0]).sum() / total
            net_direction = shap.sum() / total
        else:
            positive_mass = np.nan
            negative_mass = np.nan
            net_direction = np.nan

        first = group.iloc[0]
        rows.append({
            "sample_index": sample_id,
            "user_id": first.get("user_id", ""),
            "date": first.get("date", ""),
            "anomaly_score": first["anomaly_score"],
            "positive_shap_mass_fraction": positive_mass,
            "negative_shap_mass_fraction": negative_mass,
            "net_directional_alignment": net_direction,
        })

    result = pd.DataFrame(rows)

    # Relative risk groups within this explained sample.
    ranks = result["anomaly_score"].rank(
        method="first", pct=True
    )
    result["risk_level"] = np.where(
        ranks <= 1 / 3,
        "low",
        np.where(ranks <= 2 / 3, "medium", "high"),
    )

    row_path = RESULTS / "shap_directional_alignment_rows.csv"
    result.to_csv(row_path, index=False)

    summary = (
        result.groupby("risk_level", observed=True)
        .agg(
            sample_count=("sample_index", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
            mean_positive_mass=(
                "positive_shap_mass_fraction", "mean"
            ),
            mean_negative_mass=(
                "negative_shap_mass_fraction", "mean"
            ),
            mean_net_direction=(
                "net_directional_alignment", "mean"
            ),
        )
        .reindex(["low", "medium", "high"])
        .reset_index()
    )

    summary_path = RESULTS / "shap_directional_alignment_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nSHAP directional analysis:")
    print(summary.round(4).to_string(index=False))
    print("\nSaved:", row_path)
    print("Saved:", summary_path)
    print(
        "\nInterpretation: positive SHAP values increase the "
        "explained model output; negative values decrease it. "
        "These are attribution-direction measures, not measures "
        "of explanation correctness or detection accuracy."
    )


if __name__ == "__main__":
    main()
