"""Kịch bản chạy Giai đoạn 1: Tải dữ liệu từ vietlott-data, làm sạch và kiểm định."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetch import fetch_github_jsonl
from src.data.preprocess import run_preprocessing


def main() -> None:
    """Thực thi toàn bộ luồng xử lý dữ liệu Giai đoạn 1."""
    print("=" * 72)
    print("PHASE 1: Mega 6/45 Data Acquisition, Validation & Cleaning")
    print("=" * 72)

    print("\n[1/2] Downloading raw dataset from vietvudanh/vietlott-data (GitHub)...")
    fetch_metadata = fetch_github_jsonl()
    print(
        f"  -> Saved {fetch_metadata['raw_line_count']} lines "
        f"({fetch_metadata['file_size_bytes']:,} bytes) to {fetch_metadata['dest_path']}"
    )
    print(f"  -> SHA-256: {fetch_metadata['sha256']}")

    print("\n[2/2] Cleaning, auditing temporal continuity, and encoding T x 45 binary labels...")

    clean_draws_df, label_matrix, audit_report = run_preprocessing(
        extra_metadata={
            "fetch_metadata": fetch_metadata,
        }
    )

    print("\n--- Data Audit Summary ---")
    print(f"  Raw records:                {audit_report['raw_record_count']}")
    print(f"  Invalid records removed:    {audit_report['invalid_record_count']}")
    print(f"  Duplicate IDs removed:      {audit_report['duplicate_draw_ids_removed']}")
    print(f"  Duplicate dates removed:    {audit_report['duplicate_dates_removed']}")
    print(f"  Clean draws retained:       {audit_report['clean_draw_count']}")
    print(f"  Label matrix shape:         {tuple(audit_report['label_matrix_shape'])}")
    print(
        f"  Draw span:                  #{audit_report['first_draw_id']} "
        f"({audit_report['first_draw_date']}) -> #{audit_report['last_draw_id']} "
        f"({audit_report['last_draw_date']})"
    )
    print(
        f"  Prior draws not in archive: {audit_report['historical_draws_prior_to_archive']} "
        f"(#00001-#00197)"
    )
    print(f"  Missing IDs inside span:    {audit_report['missing_count_within_span']}")
    print(f"  IDs strictly increasing:    {audit_report['is_draw_id_strictly_increasing']}")
    print(f"  Dates strictly increasing:  {audit_report['is_date_strictly_increasing']}")
    print(f"  Schedule pauses (>7 days):  {audit_report['schedule_pauses_over_7_days_count']}")

    print("\nPhase 1 data pipeline completed successfully.")
    print(json.dumps({"clean_draws": len(clean_draws_df), "label_shape": list(label_matrix.shape)}))


if __name__ == "__main__":
    main()
