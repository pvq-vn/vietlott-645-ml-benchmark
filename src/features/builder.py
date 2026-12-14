"""Trích xuất 228 đặc trưng lịch sử nhân quả (chỉ dùng dữ liệu kỳ 0..t-1 để dự đoán kỳ t).

Các nhóm đặc trưng được xây dựng theo đúng thiết kế đồ án:
1. Tần suất trượt (Rolling Frequency): tỷ lệ xuất hiện của từng bóng (01..45) trong
   10, 30, 50 và 100 kỳ gần nhất trước kỳ t -> 4 x 45 = 180 đặc trưng.
2. Độ trễ xuất hiện (Recency / Gap): số kỳ liên tiếp tính đến hết kỳ t-1 mà bóng
   chưa xuất hiện trở lại -> 45 đặc trưng.
3. Đặc trưng tổng hợp kỳ liền trước (t - 1): tổng 6 số, tỷ lệ số chẵn, tỷ lệ số nhỏ
   (01..22) của kỳ quay t-1 -> 3 đặc trưng.

Tổng cộng: 228 đặc trưng số, đảm bảo tuyệt đối không rò rỉ dữ liệu tương lai.
Các dòng khởi động có chỉ số t < min_history (mặc định 100) được gán NaN để tránh
dùng nhầm các cửa sổ chưa đủ độ dài lịch sử.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import K_DRAWN, N_NUMBERS
from src.evaluation.split import ChronologicalSplit


@dataclass(frozen=True)
class FeatureDataset:
    """Đối tượng đóng gói ma trận đặc trưng nhân quả kèm tên cột và phân nhóm đặc trưng."""

    X: np.ndarray  # Kích thước (T, 228), các dòng < min_history mang giá trị NaN
    feature_names: list[str]
    feature_groups: dict[str, list[int]]
    rolling_windows: tuple[int, ...]
    min_history: int
    low_max_number: int

    def get_ml_splits(
        self,
        y_all: np.ndarray,
        split: ChronologicalSplit,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Cắt (X, y) thành 3 cặp (Train, Val, Test) đồng bộ và kiểm tra sạch NaN/Inf."""
        if split.min_history < self.min_history:
            raise ValueError(
                f"split.min_history ({split.min_history}) < feature min_history ({self.min_history})"
            )

        X_train = self.X[split.train_ml_slice]
        y_train = y_all[split.train_ml_slice]
        X_val = self.X[split.val_slice]
        y_val = y_all[split.val_slice]
        X_test = self.X[split.test_slice]
        y_test = y_all[split.test_slice]

        named_feature_arrays = [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]
        for split_name, feature_array in named_feature_arrays:
            if np.isnan(feature_array).any() or np.isinf(feature_array).any():
                raise ValueError(f"{split_name} contains NaN or Inf values!")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_causal_features(
    y_all: np.ndarray,
    rolling_windows: Sequence[int] = (10, 30, 50, 100),
    min_history: int | None = None,
    low_max_number: int = 22,
) -> FeatureDataset:
    """Xây dựng ma trận 228 đặc trưng nhân quả, trong đó dòng t chỉ phụ thuộc kỳ [0, t - 1]."""
    label_matrix = np.asarray(y_all, dtype=np.float64)
    if label_matrix.ndim != 2 or label_matrix.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected y_all shape (T, {N_NUMBERS}), got {label_matrix.shape}")

    total_draws = label_matrix.shape[0]
    windows = tuple(int(window_size) for window_size in rolling_windows)
    for window_size in windows:
        if window_size <= 0:
            raise ValueError(f"All rolling windows must be > 0, got {windows}")

    required_history = int(min_history) if min_history is not None else max(windows)
    if required_history < max(windows):
        raise ValueError(
            f"min_history ({required_history}) must be >= max(rolling_windows) ({max(windows)})"
        )
    if total_draws <= required_history:
        raise ValueError(f"Not enough draws ({total_draws}) for min_history={required_history}")

    # Mảng tổng tiền tố (prefix sum):
    # prefix_counts[t] = tổng số lần xuất hiện của từng bóng trong các kỳ 0, 1, ..., t - 1.
    # Do đó prefix_counts[t] - prefix_counts[t - W] là số lần xuất hiện trong đúng W kỳ trước kỳ t.
    prefix_counts = np.zeros((total_draws + 1, N_NUMBERS), dtype=np.float64)
    prefix_counts[1:] = np.cumsum(label_matrix, axis=0)

    feature_blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    feature_groups: dict[str, list[int]] = {}
    column_cursor = 0

    # --- Nhóm 1: Tần suất trượt (Rolling Frequency) trên từng cửa sổ W ---
    valid_draw_indices = np.arange(required_history, total_draws)
    for window_size in windows:
        rolling_block = np.full((total_draws, N_NUMBERS), np.nan, dtype=np.float64)
        counts_in_window = prefix_counts[valid_draw_indices] - prefix_counts[valid_draw_indices - window_size]
        rolling_block[valid_draw_indices] = counts_in_window / float(window_size)
        feature_blocks.append(rolling_block)

        group_name = f"rolling_freq_{window_size}"
        feature_groups[group_name] = list(range(column_cursor, column_cursor + N_NUMBERS))
        for ball_number in range(1, N_NUMBERS + 1):
            feature_names.append(f"roll_freq_w{window_size}_b{ball_number:02d}")
        column_cursor += N_NUMBERS

    # --- Nhóm 2: Độ trễ xuất hiện (Recency / Gap) ---
    # Nguyên tắc chống rò rỉ: ghi nhận khoảng cách vắng mặt TRƯỚC khi xem kết quả kỳ t,
    # rồi sau đó mới cập nhật lại bộ đếm bằng kết quả của kỳ t cho kỳ tiếp theo (t + 1).
    recency_block = np.full((total_draws, N_NUMBERS), np.nan, dtype=np.float64)
    current_absence_gap = np.zeros(N_NUMBERS, dtype=np.float64)

    for draw_index in range(total_draws):
        if draw_index >= required_history:
            recency_block[draw_index] = current_absence_gap

        appeared_in_draw = label_matrix[draw_index] > 0.5
        current_absence_gap = np.where(appeared_in_draw, 0.0, current_absence_gap + 1.0)

    feature_blocks.append(recency_block)
    feature_groups["recency_gap"] = list(range(column_cursor, column_cursor + N_NUMBERS))
    for ball_number in range(1, N_NUMBERS + 1):
        feature_names.append(f"recency_gap_b{ball_number:02d}")
    column_cursor += N_NUMBERS

    # --- Nhóm 3: Đặc trưng tổng hợp của kỳ liền trước (t - 1) ---
    ball_values = np.arange(1, N_NUMBERS + 1, dtype=np.float64)
    even_ball_mask = (ball_values % 2 == 0).astype(np.float64)
    low_ball_mask = (ball_values <= float(low_max_number)).astype(np.float64)

    prev_agg_block = np.full((total_draws, 3), np.nan, dtype=np.float64)
    # Với mỗi kỳ t >= required_history, ta lấy đúng hàng t - 1 làm đặc trưng
    prev_draw_labels = label_matrix[required_history - 1 : total_draws - 1]
    prev_agg_block[required_history:, 0] = prev_draw_labels @ ball_values
    prev_agg_block[required_history:, 1] = (prev_draw_labels @ even_ball_mask) / float(K_DRAWN)
    prev_agg_block[required_history:, 2] = (prev_draw_labels @ low_ball_mask) / float(K_DRAWN)

    feature_blocks.append(prev_agg_block)
    feature_groups["prev_draw_agg"] = [column_cursor, column_cursor + 1, column_cursor + 2]
    feature_names.extend(["prev_sum", "prev_even_ratio", "prev_low_ratio"])
    column_cursor += 3

    feature_matrix = np.hstack(feature_blocks)
    assert feature_matrix.shape == (total_draws, len(feature_names))
    return FeatureDataset(
        X=feature_matrix,
        feature_names=feature_names,
        feature_groups=feature_groups,
        rolling_windows=windows,
        min_history=required_history,
        low_max_number=low_max_number,
    )
