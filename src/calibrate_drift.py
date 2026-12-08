
import numpy as np
import pandas as pd

from src.data_loader import load_user_day_data
from src.drift import population_shift_score

DATA = "data/processed/feature_matrix_v1.parquet"

BATCH_DAYS = 7
REFERENCE_DAYS = 56

df, features = load_user_day_data(DATA)
df = df.sort_values(["date", "user_id"]).reset_index(drop=True)

unique_dates = pd.Series(df["date"].drop_duplicates().sort_values())
cut = int(len(unique_dates) * 0.70)
train_end = unique_dates.iloc[cut - 1]

train = df[df["date"] <= train_end].copy()

print("Training start:", train["date"].min())
print("Training end:", train["date"].max())
print("Training rows:", len(train))
print("Training dates:", train["date"].nunique())

# Standardize numeric features using training data only.
X = train[features].to_numpy(dtype=float)
mean = np.nanmean(X, axis=0)
std = np.nanstd(X, axis=0)
std[~np.isfinite(std) | (std < 1e-8)] = 1.0
X = (X - mean) / std

train_scaled = train[["date", "user_id"]].copy()
train_scaled[features] = X

dates = pd.Series(train_scaled["date"].drop_duplicates().sort_values())
drift_scores = []

# Simulate historical monitoring:
# each candidate batch is compared only with preceding training dates.
for i in range(REFERENCE_DAYS, len(dates) - BATCH_DAYS + 1, BATCH_DAYS):
    ref_dates = set(dates.iloc[i - REFERENCE_DAYS:i])
    batch_dates = set(dates.iloc[i:i + BATCH_DAYS])

    ref = train_scaled[train_scaled["date"].isin(ref_dates)][features]
    current = train_scaled[train_scaled["date"].isin(batch_dates)][features]

    score = population_shift_score(ref, current)

    drift_scores.append({
        "batch_start": min(batch_dates),
        "batch_end": max(batch_dates),
        "drift_score": score,
    })

result = pd.DataFrame(drift_scores)

if result.empty:
    raise RuntimeError("Not enough historical dates to calibrate drift.")

print("\nHistorical drift-score distribution:")
print(result["drift_score"].describe(percentiles=[.90, .95, .99]))

print("\nCandidate thresholds from training history:")
for q in [0.90, 0.95, 0.99]:
    print(f"q={q:.2f}: {result['drift_score'].quantile(q):.6f}")

out = "experiments/results/historical_drift_calibration.csv"
result.to_csv(out, index=False)
print("\nSaved:", out)
