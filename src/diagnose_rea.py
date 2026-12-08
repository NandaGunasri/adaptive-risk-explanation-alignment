
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "experiments" / "results" / "shap_explanations.csv"

TOP_K_VALUES = [1, 3, 5]
CUTOFFS = [0.5, 1.0, 1.5, 2.0]


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"SHAP file not found: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {
        "sample_index",
        "feature",
        "feature_value_scaled",
        "shap_value",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[["feature_value_scaled", "shap_value"]].isna().any().any():
        raise ValueError("Missing values found in SHAP data.")

    print("Explained samples:", df["sample_index"].nunique())
    print("Features per sample:")
    print(df.groupby("sample_index").size().value_counts().to_string())

    print("\nAbsolute scaled feature-value distribution:")
    print(
        df["feature_value_scaled"]
        .abs()
        .describe(percentiles=[0.5, 0.75, 0.9, 0.95])
        .round(4)
        .to_string()
    )

    results = []

    for sample_id, group in df.groupby("sample_index"):
        group = group.copy()
        group["importance"] = group["shap_value"].abs()
        group = group.sort_values("importance", ascending=False)

        for k in TOP_K_VALUES:
            top = group.head(min(k, len(group)))
            mass = top["importance"].sum()

            for cutoff in CUTOFFS:
                if mass <= 1e-8:
                    score = 0.0
                else:
                    unusual = top["feature_value_scaled"].abs() >= cutoff
                    score = (
                        top.loc[unusual, "importance"].sum() / mass
                    )

                results.append({
                    "sample_index": sample_id,
                    "top_k": k,
                    "cutoff": cutoff,
                    "rea_score": score,
                })

    detail = pd.DataFrame(results)

    summary = (
        detail.groupby(["top_k", "cutoff"])["rea_score"]
        .agg(["mean", "median", "min", "max"])
        .reset_index()
        .round(4)
    )

    output = ROOT / "experiments" / "results" / "rea_sensitivity.csv"
    detail.to_csv(
        ROOT / "experiments" / "results" / "rea_sensitivity_rows.csv",
        index=False,
    )
    summary.to_csv(output, index=False)

    print("\nREA sensitivity analysis:")
    print(summary.to_string(index=False))
    print("\nSaved summary:", output)
    print(
        "\nInterpretation: this is a sensitivity analysis of a provisional "
        "metric, not proof that the explanations are correct."
    )


if __name__ == "__main__":
    main()
