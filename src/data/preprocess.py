"""Làm sạch dữ liệu, kiểm định tính toàn vẹn thời gian và mã hóa nhãn nhị phân T x 45."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import K_DRAWN, N_NUMBERS, load_config, resolve_path
from src.data.fetch import load_raw_jsonl

BALL_COLUMNS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def validate_record(record: dict[str, Any]) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Kiểm tra tính hợp lệ và chuẩn hóa một bản ghi JSONL thô của Mega 6/45.

    Các điều kiện kiểm tra:
    - Không bị lỗi phân tích cú pháp JSON.
    - Mã kỳ quay (draw id) là số nguyên dương.
    - Ngày quay hợp lệ.
    - Kết quả gồm đúng 6 số nguyên phân biệt trong đoạn [1, 45].
    """
    if "_parse_error" in record:
        return False, f"json_parse_error: {record['_parse_error']}", None

    raw_draw_id = record.get("id")
    raw_date = record.get("date")
    raw_result = record.get("result")

    if raw_draw_id is None or str(raw_draw_id).strip() == "":
        return False, "missing_draw_id", None

    try:
        cleaned_id_text = str(raw_draw_id).strip().lstrip("#")
        draw_number = int(cleaned_id_text)
        if draw_number <= 0:
            return False, "non_positive_draw_id", None
    except ValueError:
        return False, f"invalid_draw_id: {raw_draw_id}", None

    if raw_date is None:
        return False, "missing_date", None

    parsed_date = pd.to_datetime(raw_date, errors="coerce")
    if pd.isna(parsed_date):
        return False, f"invalid_date: {raw_date}", None

    if not isinstance(raw_result, list) or len(raw_result) != K_DRAWN:
        return False, f"invalid_result_length: {raw_result}", None

    ball_numbers: list[int] = []
    for raw_ball in raw_result:
        # Lưu ý: trong Python, kiểu bool là lớp con của int nên phải chặn rõ ràng
        if isinstance(raw_ball, bool):
            return False, f"boolean_in_result: {raw_result}", None
        try:
            ball_number = int(raw_ball)
        except (TypeError, ValueError):
            return False, f"non_integer_ball: {raw_result}", None

        if ball_number < 1 or ball_number > N_NUMBERS:
            return False, f"ball_out_of_range: {ball_number}", None
        ball_numbers.append(ball_number)

    if len(set(ball_numbers)) != K_DRAWN:
        return False, f"duplicate_balls_in_draw: {ball_numbers}", None

    sorted_balls = sorted(ball_numbers)
    normalized_record = {
        "draw_id": f"{draw_number:05d}",
        "draw_num": draw_number,
        "date": parsed_date.strftime("%Y-%m-%d"),
        "process_time": str(record.get("process_time", "")),
        "n1": sorted_balls[0],
        "n2": sorted_balls[1],
        "n3": sorted_balls[2],
        "n4": sorted_balls[3],
        "n5": sorted_balls[4],
        "n6": sorted_balls[5],
    }
    return True, None, normalized_record


def encode_binary_labels(draws_df: pd.DataFrame) -> np.ndarray:
    """Chuyển bảng kỳ quay sạch thành ma trận nhãn nhị phân kích thước (T, 45).

    Quy ước chỉ số:
    - Cột j (từ 0 đến 44) tương ứng với quả bóng số (j + 1) trong [1, 45].
    - Giá trị 1 nghĩa là bóng có xuất hiện ở kỳ quay đó, 0 nghĩa là không xuất hiện.
    """
    ball_matrix = draws_df[BALL_COLUMNS].to_numpy(dtype=np.int64)
    total_draws = len(draws_df)
    label_matrix = np.zeros((total_draws, N_NUMBERS), dtype=np.int8)

    for draw_index in range(total_draws):
        for ball_number in ball_matrix[draw_index]:
            column_index = ball_number - 1
            label_matrix[draw_index, column_index] = 1

    # Kiểm tra bất biến: mỗi kỳ quay phải có đúng 6 quả bóng bằng 1
    assert label_matrix.shape == (total_draws, N_NUMBERS), f"Unexpected shape: {label_matrix.shape}"
    row_sums = label_matrix.sum(axis=1)
    assert np.all(row_sums == K_DRAWN), f"Found rows whose label sum != {K_DRAWN}"
    return label_matrix


def clean_and_audit(
    records: list[dict[str, Any]],
    low_max_number: int = 22,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Làm sạch, loại bản ghi trùng, kiểm tra liên tục thời gian và tạo ma trận nhãn T x 45."""
    valid_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []

    for raw_record in records:
        is_valid, error_reason, normalized_record = validate_record(raw_record)
        if is_valid and normalized_record is not None:
            valid_rows.append(normalized_record)
        else:
            invalid_rows.append({"line_no": raw_record.get("_line_no"), "reason": error_reason})

    if not valid_rows:
        raise ValueError("No valid Mega 6/45 records found in raw input.")

    draws_df = pd.DataFrame(valid_rows)
    valid_count_before_dedup = len(draws_df)

    # Sắp xếp tăng dần theo mã kỳ, ngày quay và thời điểm thu thập để khi lọc trùng
    # với keep="last" ta luôn giữ lại bản ghi được cập nhật mới nhất.
    draws_df = draws_df.sort_values(
        ["draw_num", "date", "process_time"], ascending=[True, True, True]
    )

    duplicate_id_mask = draws_df.duplicated(subset=["draw_num"], keep="last")
    duplicate_id_count = int(duplicate_id_mask.sum())
    draws_df = draws_df.loc[~duplicate_id_mask].copy()

    duplicate_date_mask = draws_df.duplicated(subset=["date"], keep="last")
    duplicate_date_count = int(duplicate_date_mask.sum())
    draws_df = draws_df.loc[~duplicate_date_mask].copy()

    # Sắp xếp cuối cùng theo đúng trình tự thời gian tăng dần
    draws_df = draws_df.sort_values(["draw_num", "date"], ascending=[True, True]).reset_index(
        drop=True
    )

    # Kiểm định tính liên tục của mã kỳ quay và ngày quay
    draw_numbers = draws_df["draw_num"].to_numpy()
    draw_dates = pd.to_datetime(draws_df["date"])
    min_draw_num = int(draw_numbers.min())
    max_draw_num = int(draw_numbers.max())

    expected_draw_nums = set(range(min_draw_num, max_draw_num + 1))
    present_draw_nums = set(draw_numbers.tolist())
    missing_ids_in_span = sorted(expected_draw_nums - present_draw_nums)

    day_gaps = draw_dates.diff().dt.days
    is_date_strictly_increasing = bool((day_gaps.iloc[1:] > 0).all())
    is_id_strictly_increasing = bool((np.diff(draw_numbers) > 0).all())

    # Ghi nhận các giai đoạn tạm ngừng quay dài ngày (> 7 ngày, ví dụ nghỉ Tết hoặc giãn cách COVID-19)
    pause_mask = day_gaps > 7
    schedule_pauses_df = draws_df.loc[pause_mask, ["draw_id", "date"]].copy()
    schedule_pauses_df["days_since_prev"] = day_gaps.loc[pause_mask].astype(int).to_numpy()
    schedule_pauses = schedule_pauses_df.to_dict(orient="records")

    # Tính các thuộc tính mô tả từng kỳ (chỉ phục vụ EDA; ở Giai đoạn 3 luôn dịch về t-1 để chống rò rỉ)
    ball_matrix = draws_df[BALL_COLUMNS].to_numpy(dtype=np.int64)
    draws_df["day_of_week"] = draw_dates.dt.day_name()
    draws_df["days_since_prev_draw"] = day_gaps.fillna(0).astype(int)
    draws_df["sum_6"] = ball_matrix.sum(axis=1)
    draws_df["even_count"] = (ball_matrix % 2 == 0).sum(axis=1)
    draws_df["odd_count"] = K_DRAWN - draws_df["even_count"]
    draws_df["even_ratio"] = draws_df["even_count"] / float(K_DRAWN)
    draws_df["low_count"] = (ball_matrix <= low_max_number).sum(axis=1)
    draws_df["high_count"] = K_DRAWN - draws_df["low_count"]
    draws_df["low_ratio"] = draws_df["low_count"] / float(K_DRAWN)

    # Loại bỏ cột kỹ thuật process_time khỏi bảng sạch
    clean_columns = [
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
    clean_draws_df = draws_df[clean_columns].copy()
    label_matrix = encode_binary_labels(clean_draws_df)

    audit_report = {
        "raw_record_count": len(records),
        "invalid_record_count": len(invalid_rows),
        "invalid_examples": invalid_rows[:10],
        "valid_before_dedup": valid_count_before_dedup,
        "duplicate_draw_ids_removed": duplicate_id_count,
        "duplicate_dates_removed": duplicate_date_count,
        "clean_draw_count": len(clean_draws_df),
        "label_matrix_shape": list(label_matrix.shape),
        "first_draw_id": clean_draws_df["draw_id"].iloc[0],
        "first_draw_date": clean_draws_df["date"].iloc[0],
        "last_draw_id": clean_draws_df["draw_id"].iloc[-1],
        "last_draw_date": clean_draws_df["date"].iloc[-1],
        "historical_draws_prior_to_archive": min_draw_num - 1,
        "missing_draw_ids_within_span": missing_ids_in_span,
        "missing_count_within_span": len(missing_ids_in_span),
        "is_draw_id_strictly_increasing": is_id_strictly_increasing,
        "is_date_strictly_increasing": is_date_strictly_increasing,
        "all_rows_have_6_distinct_balls_in_1_45": True,
        "schedule_pauses_over_7_days_count": len(schedule_pauses),
        "schedule_pauses_over_7_days": schedule_pauses,
        "day_of_week_counts": clean_draws_df["day_of_week"].value_counts().to_dict(),
    }
    return clean_draws_df, label_matrix, audit_report


def run_preprocessing(
    raw_path: str | Path | None = None,
    clean_csv_path: str | Path | None = None,
    labels_npz_path: str | Path | None = None,
    audit_report_path: str | Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Chạy trọn gói quy trình đọc JSONL thô, làm sạch và lưu CSV, NPZ, báo cáo JSON."""
    config = load_config()
    selected_raw_path = raw_path if raw_path is not None else config["data"]["raw_path"]
    records = load_raw_jsonl(selected_raw_path)

    low_max_number = int(config["features"]["low_max_number"])
    clean_draws_df, label_matrix, audit_report = clean_and_audit(
        records, low_max_number=low_max_number
    )

    if extra_metadata:
        audit_report.update(extra_metadata)

    csv_output_path = resolve_path(
        clean_csv_path if clean_csv_path is not None else config["data"]["clean_csv_path"]
    )
    npz_output_path = resolve_path(
        labels_npz_path if labels_npz_path is not None else config["data"]["labels_npz_path"]
    )
    audit_output_path = resolve_path(
        audit_report_path if audit_report_path is not None else config["data"]["audit_report_path"]
    )

    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    npz_output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_output_path.parent.mkdir(parents=True, exist_ok=True)

    clean_draws_df.to_csv(csv_output_path, index=False, encoding="utf-8")
    np.savez_compressed(
        npz_output_path,
        labels=label_matrix,
        draw_ids=clean_draws_df["draw_id"].to_numpy(dtype="<U8"),
        draw_nums=clean_draws_df["draw_num"].to_numpy(dtype=np.int64),
        dates=clean_draws_df["date"].to_numpy(dtype="<U10"),
    )
    audit_output_path.write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return clean_draws_df, label_matrix, audit_report


def load_processed_dataset(
    clean_csv_path: str | Path | None = None,
    labels_npz_path: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Nạp lại bảng dữ liệu sạch (CSV) và ma trận nhãn nhị phân T x 45 (NPZ)."""
    config = load_config()
    csv_path = resolve_path(
        clean_csv_path if clean_csv_path is not None else config["data"]["clean_csv_path"]
    )
    npz_path = resolve_path(
        labels_npz_path if labels_npz_path is not None else config["data"]["labels_npz_path"]
    )

    draws_df = pd.read_csv(csv_path, dtype={"draw_id": str})
    label_archive = np.load(npz_path)
    label_matrix = label_archive["labels"].astype(np.int8)

    assert len(draws_df) == label_matrix.shape[0], "Mismatch between CSV rows and label matrix rows."
    assert label_matrix.shape[1] == N_NUMBERS, f"Expected {N_NUMBERS} label columns."
    return draws_df, label_matrix
