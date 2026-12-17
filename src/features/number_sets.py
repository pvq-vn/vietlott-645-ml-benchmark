"""Tính các tập số đặc biệt nhân quả (Hot, Recent, Cold, Gan) từ lịch sử trước kỳ quay t.

Quy ước chung trong toàn module:
- Đầu vào `history_labels` là ma trận nhị phân kích thước `(t, 45)` chỉ chứa dữ liệu
  từ kỳ 0 đến kỳ `t - 1` (tuyệt đối không chứa kỳ `t` hay tương lai -> chống rò rỉ dữ liệu 100%).
- Số quả bóng trả về ở dạng 1-indexed từ `1` đến `45` (khớp với tên quả bóng thật 01..45).
- Mặt nạ nhị phân (`masks`) có kích thước `(45,)`, kiểu `bool`, trong đó phần tử vị trí
  `ball_number - 1` mang giá trị `True` nếu quả bóng `ball_number` thuộc tập đó.
- Phá đồng hạng hoàn toàn tất định (deterministic) để tái lập 100% giữa mọi lần chạy.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.config import N_NUMBERS


def ball_numbers_to_mask(ball_numbers: Sequence[int]) -> np.ndarray:
    """Chuyển danh sách số bóng (1..45) thành mảng mặt nạ boolean kích thước (45,)."""
    mask = np.zeros(N_NUMBERS, dtype=bool)
    for ball_number in ball_numbers:
        if ball_number < 1 or ball_number > N_NUMBERS:
            raise ValueError(f"Ball number must be in [1, {N_NUMBERS}], got {ball_number}")
        mask[ball_number - 1] = True
    return mask


def mask_to_ball_numbers(mask: np.ndarray) -> list[int]:
    """Chuyển mảng mặt nạ boolean kích thước (45,) thành danh sách số bóng (1..45) tăng dần."""
    bool_mask = np.asarray(mask, dtype=bool)
    if bool_mask.shape != (N_NUMBERS,):
        raise ValueError(f"Expected mask shape ({N_NUMBERS},), got {bool_mask.shape}")

    ball_numbers: list[int] = []
    for ball_index in range(N_NUMBERS):
        if bool_mask[ball_index]:
            ball_numbers.append(ball_index + 1)
    return ball_numbers


def format_ball_list(ball_numbers: Sequence[int]) -> str:
    """Định dạng danh sách số bóng thành chuỗi dễ đọc cho tệp CSV, ví dụ '03-12-45'."""
    sorted_balls = sorted(int(number) for number in ball_numbers)
    formatted_items: list[str] = []
    for number in sorted_balls:
        formatted_items.append(f"{number:02d}")
    return "-".join(formatted_items)


def compute_absence_gaps(history_labels: np.ndarray) -> np.ndarray:
    """Tính độ gan (số kỳ liên tiếp chưa xuất hiện tính đến hết kỳ t - 1) cho từng quả bóng.

    Quy ước đồng nhất với `recency_gap` trong `src/features/builder.py`:
    - Nếu bóng xuất hiện ngay ở kỳ liền trước `t - 1` -> độ gan = 0.
    - Nếu bóng xuất hiện gần nhất ở kỳ `t - 2` -> độ gan = 1.
    - Nếu bóng chưa từng xuất hiện trong toàn bộ lịch sử `0..t-1` -> độ gan = `t`.
    """
    label_matrix = np.asarray(history_labels, dtype=np.int8)
    if label_matrix.ndim != 2 or label_matrix.shape[1] != N_NUMBERS:
        raise ValueError(
            f"Expected history_labels shape (t, {N_NUMBERS}), got {label_matrix.shape}"
        )

    history_length = label_matrix.shape[0]
    absence_gaps = np.zeros(N_NUMBERS, dtype=np.int64)

    for ball_index in range(N_NUMBERS):
        gap_count = 0
        # Duyệt ngược từ kỳ gần nhất (t - 1) về quá khứ cho tới khi gặp lần xuất hiện gần nhất
        for draw_index in range(history_length - 1, -1, -1):
            if label_matrix[draw_index, ball_index] > 0:
                break
            gap_count += 1
        absence_gaps[ball_index] = gap_count

    return absence_gaps


def compute_special_number_sets(
    history_labels: np.ndarray,
    hot_window: int = 30,
    hot_top_n: int = 12,
    recent_window: int = 3,
    cold_window: int = 30,
    cold_top_n: int = 12,
    gan_top_n: int = 12,
    gan_threshold: int = 10,
) -> dict[str, Any]:
    """Tính 5 tập số đặc biệt nhân quả từ lịch sử `Y[:t]` (kỳ `0` đến `t - 1`).

    Các tập số được định nghĩa tường minh:
    1. `hot`: Top `hot_top_n` số xuất hiện nhiều nhất trong `hot_window` kỳ liền trước.
       Phá đồng hạng tất định: cùng tần suất -> ưu tiên số xuất hiện gần hơn (độ gan nhỏ hơn)
       -> ưu tiên số bóng nhỏ hơn.
    2. `recent`: Tất cả các số xuất hiện ít nhất 1 lần trong `recent_window` kỳ liền trước.
    3. `cold`: Bottom `cold_top_n` số xuất hiện ít nhất trong `cold_window` kỳ liền trước.
       Phá đồng hạng tất định: cùng tần suất -> ưu tiên số gan lâu hơn (độ gan lớn hơn)
       -> ưu tiên số bóng nhỏ hơn.
    4. `gan`: Top `gan_top_n` số có độ gan (`absence_gap`) lớn nhất tính đến trước kỳ `t`.
       Phá đồng hạng tất định: cùng độ gan -> ưu tiên số bóng nhỏ hơn.
    5. `gan_ge_10`: Tất cả các số có độ gan `>= gan_threshold` (mặc định 10 kỳ liên tiếp chưa về).
    """
    label_matrix = np.asarray(history_labels, dtype=np.int8)
    if label_matrix.ndim != 2 or label_matrix.shape[1] != N_NUMBERS:
        raise ValueError(
            f"Expected history_labels shape (t, {N_NUMBERS}), got {label_matrix.shape}"
        )

    required_history = max(int(hot_window), int(recent_window), int(cold_window))
    if label_matrix.shape[0] < required_history:
        raise ValueError(
            f"Not enough history draws ({label_matrix.shape[0]}) for required window {required_history}"
        )

    # 1. Tính tần suất trên các cửa sổ lịch sử và độ gan đến trước kỳ t
    hot_counts = label_matrix[-int(hot_window) :].sum(axis=0).astype(np.int64)
    recent_counts = label_matrix[-int(recent_window) :].sum(axis=0).astype(np.int64)
    cold_counts = label_matrix[-int(cold_window) :].sum(axis=0).astype(np.int64)
    absence_gaps = compute_absence_gaps(label_matrix)

    # 2. Xác định tập Hot (tần suất cao nhất -> xuất hiện gần hơn -> số bóng nhỏ hơn)
    hot_candidates: list[tuple[int, int, int]] = []
    for ball_index in range(N_NUMBERS):
        ball_number = ball_index + 1
        sort_key = (
            -int(hot_counts[ball_index]),
            int(absence_gaps[ball_index]),
            ball_number,
        )
        hot_candidates.append(sort_key)
    hot_candidates.sort()
    hot_numbers = sorted(item[2] for item in hot_candidates[: int(hot_top_n)])

    # 3. Xác định tập Recent (xuất hiện >= 1 lần trong recent_window kỳ gần nhất)
    recent_numbers: list[int] = []
    for ball_index in range(N_NUMBERS):
        if recent_counts[ball_index] >= 1:
            recent_numbers.append(ball_index + 1)

    # 4. Xác định tập Cold (tần suất thấp nhất -> gan lâu hơn -> số bóng nhỏ hơn)
    cold_candidates: list[tuple[int, int, int]] = []
    for ball_index in range(N_NUMBERS):
        ball_number = ball_index + 1
        sort_key = (
            int(cold_counts[ball_index]),
            -int(absence_gaps[ball_index]),
            ball_number,
        )
        cold_candidates.append(sort_key)
    cold_candidates.sort()
    cold_numbers = sorted(item[2] for item in cold_candidates[: int(cold_top_n)])

    # 5. Xác định tập Gan (độ gan cao nhất -> số bóng nhỏ hơn)
    gan_candidates: list[tuple[int, int]] = []
    for ball_index in range(N_NUMBERS):
        ball_number = ball_index + 1
        sort_key = (-int(absence_gaps[ball_index]), ball_number)
        gan_candidates.append(sort_key)
    gan_candidates.sort()
    gan_numbers = sorted(item[1] for item in gan_candidates[: int(gan_top_n)])

    # 6. Xác định tập Gan >= ngưỡng (mặc định >= 10 kỳ)
    gan_ge_threshold_numbers: list[int] = []
    for ball_index in range(N_NUMBERS):
        if absence_gaps[ball_index] >= int(gan_threshold):
            gan_ge_threshold_numbers.append(ball_index + 1)

    # 7. Xây dựng bộ mặt nạ boolean (45,) để kết hợp nhanh với phiếu bầu Votes
    hot_mask = ball_numbers_to_mask(hot_numbers)
    recent_mask = ball_numbers_to_mask(recent_numbers)
    cold_mask = ball_numbers_to_mask(cold_numbers)
    gan_mask = ball_numbers_to_mask(gan_numbers)
    gan_ge_threshold_mask = ball_numbers_to_mask(gan_ge_threshold_numbers)
    not_cold_mask = ~cold_mask

    return {
        "hot": hot_numbers,
        "recent": recent_numbers,
        "cold": cold_numbers,
        "gan": gan_numbers,
        "gan_ge_10": gan_ge_threshold_numbers,
        "masks": {
            "hot": hot_mask,
            "recent": recent_mask,
            "cold": cold_mask,
            "gan": gan_mask,
            "gan_ge_10": gan_ge_threshold_mask,
            "not_cold": not_cold_mask,
        },
        "hot_counts": hot_counts,
        "cold_counts": cold_counts,
        "absence_gaps": absence_gaps,
    }
