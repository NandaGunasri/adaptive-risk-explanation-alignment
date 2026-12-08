
from pathlib import Path
import pandas as pd

data_dir = Path("data/processed")

files = [
    "feature_matrix_v1.parquet",
    "master_behavioral_matrix.parquet",
]

for filename in files:
    path = data_dir / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)

    try:
        df = pd.read_parquet(path)

        print("Rows:", len(df))
        print("Columns:", len(df.columns))
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes.to_string())

        print("\nFirst 3 rows:")
        print(df.head(3).to_string(max_cols=10))

        print("\nMissing values:")
        print(df.isnull().sum().sort_values(
            ascending=False
        ).head(10).to_string())

    except Exception as error:
        print("ERROR:", error)
