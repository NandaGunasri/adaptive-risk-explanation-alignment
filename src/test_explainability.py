
import numpy as np

from src.data_loader import load_user_day_data
from src.models import IsolationForestDetector
from src.explainability import explain_isolation_forest


DATA_PATH = "data/processed/feature_matrix_v1.parquet"


def main():
    print("Loading dataset...")

    frame, feature_cols = load_user_day_data(DATA_PATH)

    # Use a small sample to test the pipeline.
    X = frame[feature_cols].to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    indices = rng.choice(
        len(X),
        size=min(500, len(X)),
        replace=False,
    )

    X_small = X[indices]

    # Fit a small test model on the sample.
    # This is a functionality test, not the final experiment.
    model = IsolationForestDetector(
        random_state=42,
        n_estimators=50,
    ).fit(X_small)

    # Explain only five records.
    background = X_small[:100]
    samples = X_small[100:105]

    if len(samples) == 0:
        raise ValueError("Not enough records for the SHAP test.")

    print("Features:", len(feature_cols))
    print("Background rows:", len(background))
    print("Rows to explain:", len(samples))
    print("Computing SHAP values...")

    explanations = explain_isolation_forest(
        model=model,
        background_data=background,
        samples_to_explain=samples,
        feature_names=feature_cols,
        max_background=20,
    )

    print("\nSHAP test completed.")
    print(explanations.head(10).to_string(index=False))

    print("\nTop features by mean absolute SHAP value:")
    importance = (
        explanations.groupby("feature")["absolute_shap_value"]
        .mean()
        .sort_values(ascending=False)
    )

    print(importance.head(10).to_string())

    print("\nThis is a small functionality test only.")


if __name__ == "__main__":
    main()
