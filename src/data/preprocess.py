"""Data cleaning, integrity auditing, standardization, and binary label encoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import K_DRAWN, N_NUMBERS, load_config, resolve_path
from src.data.fetch import load_raw_jsonl


def validate_record(record: dict[str, Any]) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Validate and normalize a single raw JSONL record for Mega 6/45.

    Checks:
    - No JSON parse error
    - Valid draw id (integer > 0)
    - Valid ISO date string
    - Exactly 6 distinct integers in [1, 45]
    """
    if "_parse_error" in record:
        return False, f"json_parse_error: {record['_parse_error']}", None

    raw_id = record.get("id")
    raw_date = record.get("date")
    raw_result = record.get("result")

    if raw_id is None or str(raw_id).strip() == "":
        return False, "missing_draw_id", None
    try:
        draw_num = int(str(raw_id).strip().lstrip("#"))
        if draw_num <= 0:
            return False, "non_positive_draw_id", None
    except ValueError:
        return False, f"invalid_draw_id: {raw_id}", None

    if raw_date is None:
        return False, "missing_date", None
    parsed_date = pd.to_datetime(raw_date, errors="coerce")
    if pd.isna(parsed_date):
        return False, f"invalid_date: {raw_date}", None

    if not isinstance(raw_result, list) or len(raw_result) != K_DRAWN:
        return False, f"invalid_result_length: {raw_result}", None

    nums: list[int] = []
    for val in raw_result:
        if isinstance(val, bool):
            return False, f"boolean_in_result: {raw_result}", None
        try:
            iv = int(val)
        except (TypeError, ValueError):
            return False, f"non_integer_ball: {raw_result}", None
        if not (1 <= iv <= N_NUMBERS):
            return False, f"ball_out_of_range: {iv}", None
        nums.append(iv)

    if len(set(nums)) != K_DRAWN:
        return False, f"duplicate_balls_in_draw: {nums}", None

    nums_sorted = sorted(nums)
    normalized = {
        "draw_id": f"{draw_num:05d}",
        "draw_num": draw_num,
        "date": parsed_date.strftime("%Y-%m-%d"),
        "process_time": str(record.get("process_time", "")),
        "n1": nums_sorted[0],
        "n2": nums_sorted[1],
        "n3": nums_sorted[2],
        "n4": nums_sorted[3],
        "n5": nums_sorted[4],
        "n6": nums_sorted[5],
    }
    return True, None, normalized


def encode_binary_labels(df: pd.DataFrame) -> np.ndarray:
    """Convert cleaned draw DataFrame into T x 45 binary label matrix.

    Column j (0-indexed) corresponds to ball number (j + 1) in [1, 45].
    """
    ball_cols = ["n1", "n2", "n3", "n4", "n5", "n6"]
    balls = df[ball_cols].to_numpy(dtype=np.int64)
    n_draws = len(df)
    labels = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    row_idx = np.arange(n_draws)[:, None]
    labels[row_idx, balls - 1] = 1

    # Strict invariants
    assert labels.shape == (n_draws, N_NUMBERS), f"Unexpected shape: {labels.shape}"
    row_sums = labels.sum(axis=1)
    assert np.all(row_sums == K_DRAWN), f"Found rows whose label sum != {K_DRAWN}"
    return labels


def clean_and_audit(
    records: list[dict[str, Any]],
    low_max_number: int = 22,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Clean, deduplicate, audit temporal continuity, and encode Mega 6/45 records."""
    valid_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []

    for rec in records:
        ok, reason, norm = validate_record(rec)
        if ok and norm is not None:
            valid_rows.append(norm)
        else:
            invalid_rows.append({"line_no": rec.get("_line_no"), "reason": reason})

    if not valid_rows:
        raise ValueError("No valid Mega 6/45 records found in raw input.")

    df = pd.DataFrame(valid_rows)
    n_valid_before_dedup = len(df)

    # Sort deterministically by draw_num, date, process_time so keeping last retains latest scrape
    df = df.sort_values(["draw_num", "date", "process_time"], ascending=[True, True, True])
    dup_id_mask = df.duplicated(subset=["draw_num"], keep="last")
    n_dup_ids = int(dup_id_mask.sum())
    df = df.loc[~dup_id_mask].copy()

    dup_date_mask = df.duplicated(subset=["date"], keep="last")
    n_dup_dates = int(dup_date_mask.sum())
    df = df.loc[~dup_date_mask].copy()

    # Final strict chronological sort
    df = df.sort_values(["draw_num", "date"], ascending=[True, True]).reset_index(drop=True)

    # Temporal continuity & integrity checks
    draw_nums = df["draw_num"].to_numpy()
    dates_dt = pd.to_datetime(df["date"])
    min_id, max_id = int(draw_nums.min()), int(draw_nums.max())
    expected_ids = set(range(min_id, max_id + 1))
    present_ids = set(draw_nums.tolist())
    missing_ids_in_range = sorted(expected_ids - present_ids)

    date_diffs = dates_dt.diff().dt.days
    is_date_strictly_increasing = bool((date_diffs.iloc[1:] > 0).all())
    is_id_strictly_increasing = bool((np.diff(draw_nums) > 0).all())

    # Identify significant schedule pauses (> 7 days between consecutive draws, e.g., Tet / COVID-19)
    large_gaps_df = df.loc[date_diffs > 7, ["draw_id", "date"]].copy()
    large_gaps_df["days_since_prev"] = date_diffs.loc[date_diffs > 7].astype(int).values
    large_gaps = large_gaps_df.to_dict(orient="records")

    # Derived descriptive properties of each draw (for EDA; shifted t-1 in Phase 3 features!)
    ball_cols = ["n1", "n2", "n3", "n4", "n5", "n6"]
    ball_arr = df[ball_cols].to_numpy(dtype=np.int64)
    df["day_of_week"] = dates_dt.dt.day_name()
    df["days_since_prev_draw"] = date_diffs.fillna(0).astype(int)
    df["sum_6"] = ball_arr.sum(axis=1)
    df["even_count"] = (ball_arr % 2 == 0).sum(axis=1)
    df["odd_count"] = K_DRAWN - df["even_count"]
    df["even_ratio"] = df["even_count"] / float(K_DRAWN)
    df["low_count"] = (ball_arr <= low_max_number).sum(axis=1)
    df["high_count"] = K_DRAWN - df["low_count"]
    df["low_ratio"] = df["low_count"] / float(K_DRAWN)

    # Drop scrape metadata column from clean CSV
    clean_cols = [
        "draw_id",
        "draw_num",
        "date",
        "day_of_week",
        "days_since_prev_draw",
        "n1",
        "n2",
        "n3",
        "n4",
        "n5",
        "n6",
        "sum_6",
        "even_count",
        "odd_count",
        "even_ratio",
        "low_count",
        "high_count",
        "low_ratio",
    ]
    df_clean = df[clean_cols].copy()

    # Encode binary T x 45 label matrix
    labels = encode_binary_labels(df_clean)

    audit = {
        "raw_record_count": len(records),
        "invalid_record_count": len(invalid_rows),
        "invalid_examples": invalid_rows[:10],
        "valid_before_dedup": n_valid_before_dedup,
        "duplicate_draw_ids_removed": n_dup_ids,
        "duplicate_dates_removed": n_dup_dates,
        "clean_draw_count": len(df_clean),
        "label_matrix_shape": list(labels.shape),
        "first_draw_id": df_clean["draw_id"].iloc[0],
        "first_draw_date": df_clean["date"].iloc[0],
        "last_draw_id": df_clean["draw_id"].iloc[-1],
        "last_draw_date": df_clean["date"].iloc[-1],
        "historical_draws_prior_to_archive": min_id - 1,
        "missing_draw_ids_within_span": missing_ids_in_range,
        "missing_count_within_span": len(missing_ids_in_range),
        "is_draw_id_strictly_increasing": is_id_strictly_increasing,
        "is_date_strictly_increasing": is_date_strictly_increasing,
        "all_rows_have_6_distinct_balls_in_1_45": True,
        "schedule_pauses_over_7_days_count": len(large_gaps),
        "schedule_pauses_over_7_days": large_gaps,
        "day_of_week_counts": df_clean["day_of_week"].value_counts().to_dict(),
    }
    return df_clean, labels, audit


def run_preprocessing(
    raw_path: str | Path | None = None,
    clean_csv_path: str | Path | None = None,
    labels_npz_path: str | Path | None = None,
    audit_report_path: str | Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load raw JSONL, clean & validate, and persist clean CSV, NPZ labels, and audit JSON."""
    cfg = load_config()
    records = load_raw_jsonl(raw_path or cfg["data"]["raw_path"])
    df_clean, labels, audit = clean_and_audit(
        records, low_max_number=int(cfg["features"]["low_max_number"])
    )

    if extra_metadata:
        audit.update(extra_metadata)

    csv_out = resolve_path(clean_csv_path or cfg["data"]["clean_csv_path"])
    npz_out = resolve_path(labels_npz_path or cfg["data"]["labels_npz_path"])
    audit_out = resolve_path(audit_report_path or cfg["data"]["audit_report_path"])

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    npz_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.parent.mkdir(parents=True, exist_ok=True)

    df_clean.to_csv(csv_out, index=False, encoding="utf-8")
    np.savez_compressed(
        npz_out,
        labels=labels,
        draw_ids=df_clean["draw_id"].to_numpy(dtype="<U8"),
        draw_nums=df_clean["draw_num"].to_numpy(dtype=np.int64),
        dates=df_clean["date"].to_numpy(dtype="<U10"),
    )
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return df_clean, labels, audit


def load_processed_dataset(
    clean_csv_path: str | Path | None = None,
    labels_npz_path: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load processed Mega 6/45 CSV and T x 45 binary label matrix."""
    cfg = load_config()
    csv_path = resolve_path(clean_csv_path or cfg["data"]["clean_csv_path"])
    npz_path = resolve_path(labels_npz_path or cfg["data"]["labels_npz_path"])

    df = pd.read_csv(csv_path, dtype={"draw_id": str})
    npz = np.load(npz_path)
    labels = npz["labels"].astype(np.int8)
    assert len(df) == labels.shape[0], "Mismatch between CSV rows and label matrix rows."
    assert labels.shape[1] == N_NUMBERS, f"Expected {N_NUMBERS} label columns."
    return df, labels
