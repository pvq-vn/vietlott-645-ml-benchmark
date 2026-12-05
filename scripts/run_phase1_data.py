"""Phase 1 entrypoint: Fetch, cross-check, clean, audit, and persist Mega 6/45 dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetch import cross_check_vietlott_official, fetch_github_jsonl
from src.data.preprocess import run_preprocessing


def main() -> None:
    print("=" * 72)
    print("PHASE 1: Mega 6/45 Data Acquisition, Validation & Cleaning")
    print("=" * 72)

    print("\n[1/3] Downloading raw dataset from vietvudanh/vietlott-data (GitHub)...")
    fetch_meta = fetch_github_jsonl()
    print(
        f"  -> Saved {fetch_meta['raw_line_count']} lines "
        f"({fetch_meta['file_size_bytes']:,} bytes) to {fetch_meta['dest_path']}"
    )
    print(f"  -> SHA-256: {fetch_meta['sha256']}")

    print("\n[2/3] Running read-only official Vietlott page cross-check...")
    official_check = cross_check_vietlott_official()
    print(f"  -> Checked: {official_check['checked']} | Status: {official_check['status_code']}")
    print(f"  -> Note: {official_check['note']}")
    if official_check.get("latest_draws"):
        print(f"  -> Official latest parsed draw: {official_check['latest_draws'][0]}")

    print("\n[3/3] Cleaning, auditing temporal continuity, and encoding T x 45 binary labels...")
    df_clean, labels, audit = run_preprocessing(
        extra_metadata={
            "fetch_metadata": fetch_meta,
            "official_cross_check": official_check,
        }
    )

    print("\n--- Data Audit Summary ---")
    print(f"  Raw records:                {audit['raw_record_count']}")
    print(f"  Invalid records removed:    {audit['invalid_record_count']}")
    print(f"  Duplicate IDs removed:      {audit['duplicate_draw_ids_removed']}")
    print(f"  Duplicate dates removed:    {audit['duplicate_dates_removed']}")
    print(f"  Clean draws retained:       {audit['clean_draw_count']}")
    print(f"  Label matrix shape:         {tuple(audit['label_matrix_shape'])}")
    print(f"  Draw span:                  #{audit['first_draw_id']} ({audit['first_draw_date']}) "
          f"-> #{audit['last_draw_id']} ({audit['last_draw_date']})")
    print(f"  Prior draws not in archive: {audit['historical_draws_prior_to_archive']} (#00001-#00197)")
    print(f"  Missing IDs inside span:    {audit['missing_count_within_span']}")
    print(f"  IDs strictly increasing:    {audit['is_draw_id_strictly_increasing']}")
    print(f"  Dates strictly increasing:  {audit['is_date_strictly_increasing']}")
    print(f"  Schedule pauses (>7 days):  {audit['schedule_pauses_over_7_days_count']}")

    if official_check.get("latest_draws"):
        off_latest = official_check["latest_draws"][0]
        match_row = df_clean.loc[df_clean["draw_id"] == off_latest["id"]]
        if not match_row.empty:
            row = match_row.iloc[0]
            local_balls = [int(row[f"n{i}"]) for i in range(1, 7)]
            matches = (local_balls == off_latest["result"]) and (row["date"] == off_latest["date"])
            print(f"  Official cross-check match: {matches} (local={local_balls}, official={off_latest['result']})")
        else:
            print(
                f"  Notice: Official latest draw #{off_latest['id']} ({off_latest['date']}) "
                f"is newer than GitHub archive #{audit['last_draw_id']} ({audit['last_draw_date']})."
            )

    print("\nPhase 1 data pipeline completed successfully.")
    print(json.dumps({"clean_draws": len(df_clean), "label_shape": list(labels.shape)}))


if __name__ == "__main__":
    main()
