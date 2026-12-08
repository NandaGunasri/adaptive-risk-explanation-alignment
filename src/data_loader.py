
from pathlib import Path
import pandas as pd

METADATA_COLUMNS = {
    "user", "user_id",
    "day", "date",
    "label", "is_insider", "scenario",
    "ground_truth", "malicious", "insider",
}

# Exclude static personality scores from the primary behavioral model.
# They can be evaluated separately in a later ablation experiment.
EXCLUDED_FEATURES = {
    "O", "C", "E", "A", "N",
    "total_logon_activity_z_user",
    "http_activity_count_z_user",
    "total_emails_z_user",
    "file_activity_count_z_user",
    "usb_activity_count_z_user",
"sentiment_z_user",
"logon_7d_mean",
"sentiment_30d_std",
}


def load_user_day_data(path: str):
    """Load CSV or Parquet user-day data and return frame + numeric features."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Supported formats are CSV and Parquet.")

    # Normalize dataset-specific column names.
    rename = {}
    if "user" in frame.columns and "user_id" not in frame.columns:
        rename["user"] = "user_id"
    if "day" in frame.columns and "date" not in frame.columns:
        rename["day"] = "date"

    frame = frame.rename(columns=rename)

    required = {"user_id", "date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {frame.columns.tolist()}"
        )

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Invalid dates found in the dataset.")

    frame = frame.sort_values(
        ["date", "user_id"]
    ).reset_index(drop=True)

    # Never use known label fields as model inputs.
    label_names = {
        c for c in frame.columns
        if any(term in c.lower() for term in [
            "label", "ground_truth", "is_insider",
            "malicious", "insider", "scenario"
        ])
    }

    excluded = METADATA_COLUMNS | label_names | EXCLUDED_FEATURES

    feature_cols = [
        c for c in frame.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(frame[c])
    ]

    if not feature_cols:
        raise ValueError("No numeric behavioral features were found.")

    # Handle non-finite and missing numeric feature values.
    frame[feature_cols] = (
        frame[feature_cols]
        .replace([float("inf"), float("-inf")], float("nan"))
        .fillna(0)
    )

    print(f"Loaded dataset: {path.name}")
    print(f"Rows: {len(frame):,}")
    print(f"Users: {frame['user_id'].nunique():,}")
    print(f"Date range: {frame['date'].min()} to {frame['date'].max()}")
    print(f"Numeric model features: {len(feature_cols)}")
    print(f"Excluded label columns: {sorted(label_names)}")

    return frame, feature_cols


def load_user_day_csv(path: str):
    """Backward-compatible wrapper for existing CSV experiments."""
    if Path(path).suffix.lower() != ".csv":
        raise ValueError("load_user_day_csv expects a CSV file.")
    return load_user_day_data(path)


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.7,
):
    """Split by unique dates, never by randomly shuffled rows."""
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be >= 0.5 and < 1.0.")

    dates = sorted(frame["date"].dropna().unique())

    if len(dates) < 3:
        raise ValueError("At least three unique dates are required.")

    cut = max(
        1,
        min(len(dates) - 1, int(len(dates) * train_fraction)),
    )

    train_dates = set(dates[:cut])

    train = frame[frame["date"].isin(train_dates)].copy()
    test = frame[~frame["date"].isin(train_dates)].copy()

    assert train["date"].max() < test["date"].min()

    return train, test
