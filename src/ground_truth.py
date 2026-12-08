"""
Ground truth label pipeline for CERT Insider Threat Dataset Release R4.2.

This module provides auditable, leakage-free mapping of CERT R4.2
malicious user-day instances from the official answer keys.
Ground-truth labels are for POST-HOC EVALUATION ONLY.
They must NEVER be used for model training, threshold calibration,
or feature selection.
"""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANSWERS_DIR = ROOT / "data" / "reference" / "answers"
OUTPUT_CACHE = ROOT / "data" / "processed" / "cert_r42_ground_truth_user_days.csv"


def get_cert_r42_malicious_user_days(use_cache: bool = True) -> pd.DataFrame:
    """
    Extract exact malicious user-days from the 70 CERT R4.2 insider answer files.

    Returns
    -------
    pd.DataFrame with columns ['user_id', 'date', 'scenario']
    """
    if use_cache and OUTPUT_CACHE.exists():
        df = pd.read_csv(OUTPUT_CACHE)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["user_id"] = df["user_id"].astype(str).str.strip().str.upper()
        return df

    if not ANSWERS_DIR.exists():
        raise FileNotFoundError(f"Answers directory not found: {ANSWERS_DIR}")

    malicious_user_days = set()
    r42_dirs = sorted(list(ANSWERS_DIR.glob("r4.2-*")))

    for r42_dir in r42_dirs:
        for filepath in sorted(list(r42_dir.glob("*.csv"))):
            filename = filepath.stem  # e.g., r4.2-1-AAM0658
            parts = filename.split("-")
            if len(parts) >= 3:
                scenario = int(parts[-2])
                user = parts[-1].strip().upper()
            else:
                continue

            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Match date pattern MM/DD/YYYY
                    m = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", line)
                    if m:
                        d_str = m.group(1)
                        try:
                            dt = pd.to_datetime(d_str).strftime("%Y-%m-%d")
                            malicious_user_days.add((user, dt, scenario))
                        except Exception:
                            pass

    df = pd.DataFrame(
        list(malicious_user_days),
        columns=["user_id", "date", "scenario"],
    )
    df = df.sort_values(["date", "user_id"]).reset_index(drop=True)

    # Cache for fast reproducible re-use
    OUTPUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CACHE, index=False)
    return df


def get_cert_r42_scenario_windows() -> pd.DataFrame:
    """
    Extract the 70 scenario incident windows for CERT R4.2 insiders.
    """
    insiders_file = ANSWERS_DIR / "insiders.csv"
    if not insiders_file.exists():
        raise FileNotFoundError(f"insiders.csv not found: {insiders_file}")

    df = pd.read_csv(insiders_file)
    # Filter strictly for dataset 4.2
    df["dataset_str"] = df["dataset"].astype(str)
    r42 = df[df["dataset_str"].isin(["4.2", "4.20"])].copy()
    r42["user_id"] = r42["user"].astype(str).str.strip().str.upper()
    r42["start"] = pd.to_datetime(r42["start"])
    r42["end"] = pd.to_datetime(r42["end"])
    r42["scenario"] = r42["scenario"].astype(int)
    return r42[["user_id", "scenario", "start", "end", "details"]].reset_index(drop=True)


def attach_ground_truth_labels(
    df: pd.DataFrame,
    user_col: str = "user_id",
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Attach 'is_malicious' binary flag and 'scenario' id to a user-day dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with user and date columns.
    user_col : str
        Column name for user identifier.
    date_col : str
        Column name for date.

    Returns
    -------
    pd.DataFrame
        Copy of input DataFrame with 'is_malicious' (int 0 or 1) and 'scenario' (int, 0 for normal).
    """
    out = df.copy()
    user_keys = out[user_col].astype(str).str.strip().str.upper()
    date_keys = pd.to_datetime(out[date_col]).dt.strftime("%Y-%m-%d")

    gt = get_cert_r42_malicious_user_days()
    gt["lookup_key"] = gt["user_id"] + "_" + gt["date"]
    gt_map = dict(zip(gt["lookup_key"], gt["scenario"]))

    current_keys = user_keys + "_" + date_keys
    scenario_series = current_keys.map(gt_map).fillna(0).astype(int)

    out["scenario"] = scenario_series
    out["is_malicious"] = (scenario_series > 0).astype(int)
    return out


if __name__ == "__main__":
    gt = get_cert_r42_malicious_user_days(use_cache=False)
    print(f"Extracted {len(gt)} malicious user-days across {gt['user_id'].nunique()} unique users.")
    print("Scenarios:", gt["scenario"].value_counts().to_dict())
    windows = get_cert_r42_scenario_windows()
    print(f"Extracted {len(windows)} scenario windows for R4.2.")
