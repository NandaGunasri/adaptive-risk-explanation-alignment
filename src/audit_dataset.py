
from pathlib import Path
import pandas as pd

folder = Path("data/processed")

files = [
    "feature_matrix_v1.parquet",
    "master_behavioral_matrix.parquet",
]

datasets = {}

for filename in files:
    df = pd.read_parquet(folder / filename)
    df["day"] = pd.to_datetime(df["day"], errors="coerce")
    datasets[filename] = df

    print("\n" + "=" * 60)
    print("DATASET:", filename)
    print("Rows:", len(df))
    print("Unique users:", df["user"].nunique())
    print("Date range:", df["day"].min(), "to", df["day"].max())
    print("Invalid dates:", df["day"].isna().sum())
    print("Duplicate user-day records:",
          df.duplicated(["user", "day"]).sum())
    print("Label-like columns:",
          [c for c in df.columns
           if any(word in c.lower() for word in
                  ["label", "ground_truth", "malicious",
                   "insider", "scenario", "truth"])])

a, b = datasets.values()

print("\n" + "=" * 60)
print("COMPARISON")
print("Same row count:", len(a) == len(b))
print("Same user-day keys:",
      set(zip(a["user"], a["day"])) ==
      set(zip(b["user"], b["day"])))

common = [
    c for c in b.columns
    if c in a.columns and c not in ["user", "day"]
]

print("\nCommon feature columns:", len(common))
print("Common columns with differing values:")
for col in common:
    x = a.set_index(["user", "day"])[col].sort_index()
    y = b.set_index(["user", "day"])[col].sort_index()
    if x.index.equals(y.index) and not x.equals(y):
        print(" -", col)
