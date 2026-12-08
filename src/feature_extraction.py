"""Generic event-log aggregation template.

Adapt column names and event-category mappings to the CERT R4.2 files you actually have.
Do not assume every CERT table has the same schema.
"""
import pandas as pd

def aggregate_events_to_user_day(
    events: pd.DataFrame,
    user_col: str,
    timestamp_col: str,
    event_name: str | None = None,
    entity_col: str | None = None,
) -> pd.DataFrame:
    """Aggregate a single event table to one row per user-day.

    Returns user_id, date, event_count, optional event-type counts and unique-entity count.
    """
    required = [user_col, timestamp_col]
    missing = [c for c in required if c not in events.columns]
    if missing:
        raise ValueError(f"Missing required event columns: {missing}")
    work = events.copy()
    work["date"] = pd.to_datetime(work[timestamp_col], errors="coerce").dt.floor("D")
    work = work.dropna(subset=[user_col, "date"])
    work = work.rename(columns={user_col: "user_id"})
    grouped = work.groupby(["user_id", "date"], dropna=False)
    out = grouped.size().rename("event_count").reset_index()
    if event_name and event_name in work.columns:
        counts = pd.crosstab(
            [work["user_id"], work["date"]], work[event_name]
        ).add_prefix("event_").reset_index()
        out = out.merge(counts, on=["user_id", "date"], how="left")
    if entity_col and entity_col in work.columns:
        unique = grouped[entity_col].nunique().rename("unique_entity_count").reset_index()
        out = out.merge(unique, on=["user_id", "date"], how="left")
    return out.fillna(0)


def merge_user_day_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Outer-join per-channel user-day tables; missing channel activity becomes zero."""
    if not tables:
        raise ValueError("Pass at least one aggregated table.")
    result = tables[0].copy()
    for table in tables[1:]:
        result = result.merge(table, on=["user_id", "date"], how="outer")
    feature_cols = [c for c in result.columns if c not in {"user_id", "date"}]
    result[feature_cols] = result[feature_cols].fillna(0)
    return result.sort_values(["date", "user_id"]).reset_index(drop=True)
