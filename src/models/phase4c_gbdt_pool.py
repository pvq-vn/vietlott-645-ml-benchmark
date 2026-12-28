"""Giai đoạn 4C (Phần 1): Kho 105 mô hình GBDT (XGBoost, LightGBM, CatBoost × 35 cửa sổ trượt).

Hỗ trợ đầy đủ:
- Hai cách hiểu kỹ thuật của "cửa sổ trượt W" cho thí nghiệm thăm dò (Pilot Bước 1):
  1. Cách hiểu A (Feature Lookback Window W): tính đặc trưng nhân quả riêng theo độ dài cửa sổ W,
     huấn luyện trên lịch sử quá khứ trước kỳ t.
  2. Cách hiểu B (Sliding Training Window W): giữ bộ đặc trưng đa quy mô nhân quả, nhưng chỉ huấn luyện
     mô hình trên đúng W kỳ gần nhất trước kỳ t (`Y[t-W : t]`).
- Hai kiến trúc dự đoán 45 bóng cho phép benchmark tốc độ & chất lượng công bằng trên CPU:
  1. `pooled_ball` (1 bộ GBDT nhị phân gộp theo cặp `(kỳ, bóng)` — rất nhanh và ổn định khi W nhỏ).
  2. `ovr45` (45 bộ phân loại nhị phân độc lập One-vs-Rest theo từng quả bóng).
- Hai chế độ điều chuẩn: `"strong"` (chặt giống Phase 3 Tuned) và `"moderate"` (vừa phải, tăng độ
  đa dạng xếp hạng Top-12 giữa các mô hình).

Nguyên tắc bất di bất dịch — Zero Data Leakage:
Mọi hàm trích xuất đặc trưng và huấn luyện cho kỳ quay `t` CHỈ nhận đầu vào `history_labels = Y[:t]`
(tuyệt đối không có quyền truy cập vào `Y[t:]`).
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.evaluation.metrics import select_top_k
from src.features.builder import build_causal_features

GBDT_FAMILIES: tuple[str, ...] = ("XGBoost", "LightGBM", "CatBoost")


def _import_xgboost_classifier():
    """Nạp lớp XGBClassifier (trì hoãn import để tránh lỗi nếu môi trường chỉ test module khác)."""
    from xgboost import XGBClassifier

    return XGBClassifier


def _import_catboost_classifier():
    """Nạp lớp CatBoostClassifier (trì hoãn import để module luôn an toàn khi kiểm tra)."""
    from catboost import CatBoostClassifier

    return CatBoostClassifier


def _compute_absence_gaps_matrix(label_matrix: np.ndarray) -> np.ndarray:
    """Tính độ gan (absence gap) nhân quả tại mỗi kỳ s: số kỳ liên tiếp trước s bóng chưa về.

    Nguyên tắc chống rò rỉ: ghi nhận độ gan TRƯỚC khi nhìn nhãn của kỳ s, sau đó mới cập nhật
    cho kỳ s + 1. Kết quả tại dòng s chỉ phụ thuộc hoàn toàn vào `label_matrix[:s]`.
    """
    total_rows = label_matrix.shape[0]
    gap_matrix = np.zeros((total_rows, N_NUMBERS), dtype=np.float32)
    current_gap = np.zeros(N_NUMBERS, dtype=np.float32)

    for row_index in range(total_rows):
        gap_matrix[row_index] = current_gap
        appeared = label_matrix[row_index] > 0.5
        current_gap = np.where(appeared, 0.0, current_gap + 1.0)

    return gap_matrix


def build_window_ball_features(
    history_labels: np.ndarray,
    window_size: int,
    min_start_index: int | None = None,
    low_max_number: int = 22,
) -> tuple[np.ndarray, int]:
    """Tạo tensor đặc trưng nhân quả cấp quả bóng `(T + 1, 45, 14)` ứng với cửa sổ nhìn lùi `W`.

    Hàm nhận duy nhất `history_labels = Y[:t]` (kích thước `(t, 45)`), tự ghép thêm 1 dòng giả
    toàn 0 ở cuối để sinh hàng đặc trưng cho kỳ mục tiêu `t` mà KHÔNG bao giờ chạm tới `Y[t:]`.
    Mỗi hàng `s >= start_index` chỉ sử dụng thông tin trong đúng quá khứ `[s - W, s - 1]` (và
    độ gan tích lũy đến hết `s - 1` cắt chặn theo `W`).

    Danh sách 14 đặc trưng cho từng cặp `(kỳ s, bóng b)`:
      0. `freq_w`: tỷ lệ xuất hiện của bóng b trong W kỳ gần nhất
      1. `freq_half_w`: tỷ lệ xuất hiện trong W/2 kỳ gần nhất
      2. `freq_quarter_w`: tỷ lệ xuất hiện trong W/4 kỳ gần nhất
      3. `momentum_w`: độ chênh `freq_half_w - freq_w` (đà nóng gần đây so với cả cửa sổ W)
      4. `exp_decay_w`: điểm trọng số suy giảm hàm mũ trong cửa sổ W (ưu tiên kỳ sát s-1)
      5. `gap_clipped_norm`: độ gan tại s-1 bị cắt chặn ở W rồi chia cho W (thuộc [0, 1])
      6. `lag1_appeared`: bóng b có xuất hiện ở kỳ s-1 hay không (0/1)
      7. `lag2_appeared`: bóng b có xuất hiện ở kỳ s-2 hay không (0/1)
      8. `cooc_lift_w`: xác suất chuyển tiếp làm mượt từ 6 bóng kỳ s-1 sang bóng b trong cửa sổ W
      9. `prev_sum_norm`: tổng 6 số kỳ s-1 chia chuẩn 138.0
     10. `prev_even_ratio`: tỷ lệ số chẵn ở kỳ s-1
     11. `prev_low_ratio`: tỷ lệ số nhỏ (1..22) ở kỳ s-1
     12. `ball_id_norm`: chỉ số bóng `b / 45.0`
     13. `ball_parity_and_zone`: chỉ số kết hợp `0.5 * is_even + 0.5 * is_low`
    """
    y_hist = np.asarray(history_labels, dtype=np.float32)
    if y_hist.ndim != 2 or y_hist.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected history_labels shape (T, {N_NUMBERS}), got {y_hist.shape}")

    window = int(window_size)
    if window < 1:
        raise ValueError(f"window_size must be >= 1, got {window}")

    n_hist = y_hist.shape[0]
    start_idx = max(window, 2) if min_start_index is None else max(int(min_start_index), window, 2)
    if n_hist < start_idx:
        raise ValueError(f"history_labels length ({n_hist}) < required start_idx ({start_idx})")

    # Ghép thêm 1 dòng giả toàn 0 ở cuối đại diện cho kỳ mục tiêu t (tuyệt đối không dùng nhãn thật)
    padded = np.vstack([y_hist, np.zeros((1, N_NUMBERS), dtype=np.float32)])
    total_rows = padded.shape[0]  # = n_hist + 1

    # Tổng tiền tố nhân quả: prefix[s] = tổng xuất hiện trên các kỳ [0, s - 1]
    prefix = np.zeros((total_rows + 1, N_NUMBERS), dtype=np.float32)
    prefix[1:] = np.cumsum(padded, axis=0)

    valid_idx = np.arange(start_idx, total_rows)
    half_w = max(1, window // 2)
    quarter_w = max(1, window // 4)

    freq_w = (prefix[valid_idx] - prefix[valid_idx - window]) / float(window)
    freq_half = (prefix[valid_idx] - prefix[valid_idx - half_w]) / float(half_w)
    freq_quarter = (prefix[valid_idx] - prefix[valid_idx - quarter_w]) / float(quarter_w)
    momentum = freq_half - freq_w

    # Điểm suy giảm hàm mũ trên đúng cửa sổ W kỳ liền trước [s - W : s]
    half_life = max(1.0, float(window) / 3.0)
    decay_rate = float(np.exp(-np.log(2.0) / half_life))
    weights_desc = decay_rate ** np.arange(window - 1, -1, -1, dtype=np.float32)
    weights_desc = weights_desc / float(weights_desc.sum())

    n_valid = len(valid_idx)
    exp_decay = np.empty((n_valid, N_NUMBERS), dtype=np.float32)
    for out_pos, draw_s in enumerate(valid_idx):
        window_slice = padded[draw_s - window : draw_s]  # kích thước (W, 45), chỉ từ < draw_s
        exp_decay[out_pos] = weights_desc @ window_slice

    # Độ gan nhân quả cắt chặn theo W
    full_gaps = _compute_absence_gaps_matrix(padded)
    gap_clipped_norm = np.minimum(full_gaps[valid_idx], float(window)) / float(window)

    # Chỉ báo xuất hiện ở kỳ s - 1 và s - 2
    lag1 = padded[valid_idx - 1]
    lag2 = padded[valid_idx - 2]

    # Xác suất chuyển tiếp nhân quả từ 6 bóng kỳ s - 1 sang từng bóng b bên trong cửa sổ W
    # Các cặp chuyển tiếp hợp lệ bên trong [s - W, s - 1] là (tau - 1 -> tau) với tau in [s - W + 1, s - 1]
    cooc_lift = np.full((n_valid, N_NUMBERS), UNIFORM_PROB, dtype=np.float32)
    if window >= 2:
        trans_counts = np.zeros((N_NUMBERS, N_NUMBERS), dtype=np.float32)
        source_counts = np.zeros(N_NUMBERS, dtype=np.float32)

        # Khởi tạo ma trận chuyển tiếp cho dòng hợp lệ đầu tiên s0 = start_idx
        s0 = int(valid_idx[0])
        for tau in range(s0 - window + 1, s0):
            prev_row = padded[tau - 1]
            curr_row = padded[tau]
            trans_counts += np.outer(prev_row, curr_row)
            source_counts += prev_row

        alpha_smooth = 2.0
        for out_pos, draw_s in enumerate(valid_idx):
            if out_pos > 0:
                # Thêm cặp mới (draw_s - 2 -> draw_s - 1) và bỏ cặp cũ nhất rơi khỏi cửa sổ W
                add_tau = int(draw_s) - 1
                trans_counts += np.outer(padded[add_tau - 1], padded[add_tau])
                source_counts += padded[add_tau - 1]

                drop_tau = int(draw_s) - window
                if drop_tau >= 1:
                    trans_counts -= np.outer(padded[drop_tau - 1], padded[drop_tau])
                    source_counts -= padded[drop_tau - 1]

            prev_vec = padded[int(draw_s) - 1]
            active_prev = np.where(prev_vec > 0.5)[0]
            if len(active_prev) > 0:
                denom = source_counts[active_prev, None] + 7.5 * alpha_smooth
                probs_from_prev = (trans_counts[active_prev] + alpha_smooth) / denom
                cooc_lift[out_pos] = probs_from_prev.mean(axis=0)

    # Đặc trưng tổng hợp kỳ liền trước s - 1 (giống Phase 3, nhân bản sang 45 bóng)
    ball_values = np.arange(1, N_NUMBERS + 1, dtype=np.float32)
    even_mask = (ball_values % 2 == 0).astype(np.float32)
    low_mask = (ball_values <= float(low_max_number)).astype(np.float32)

    prev_draws = padded[valid_idx - 1]
    prev_sum_norm = ((prev_draws @ ball_values) / 138.0)[:, None]
    prev_even_ratio = ((prev_draws @ even_mask) / float(K_DRAWN))[:, None]
    prev_low_ratio = ((prev_draws @ low_mask) / float(K_DRAWN))[:, None]

    # Đặc trưng tĩnh của từng quả bóng
    ball_id_norm = (ball_values / float(N_NUMBERS))[None, :]
    ball_parity_zone = (0.5 * even_mask + 0.5 * low_mask)[None, :]

    # Gộp tất cả thành tensor (n_valid, 45, 14)
    feature_tensor = np.empty((n_valid, N_NUMBERS, 14), dtype=np.float32)
    feature_tensor[:, :, 0] = freq_w
    feature_tensor[:, :, 1] = freq_half
    feature_tensor[:, :, 2] = freq_quarter
    feature_tensor[:, :, 3] = momentum
    feature_tensor[:, :, 4] = exp_decay
    feature_tensor[:, :, 5] = gap_clipped_norm
    feature_tensor[:, :, 6] = lag1
    feature_tensor[:, :, 7] = lag2
    feature_tensor[:, :, 8] = cooc_lift
    feature_tensor[:, :, 9] = prev_sum_norm
    feature_tensor[:, :, 10] = prev_even_ratio
    feature_tensor[:, :, 11] = prev_low_ratio
    feature_tensor[:, :, 12] = ball_id_norm
    feature_tensor[:, :, 13] = ball_parity_zone

    return feature_tensor, start_idx


def build_multiscale_ball_features(
    history_labels: np.ndarray,
    rolling_windows: Sequence[int] = (10, 30, 50, 100),
    min_history: int = 100,
    low_max_number: int = 22,
) -> tuple[np.ndarray, int]:
    """Tạo tensor đặc trưng đa quy mô cấp quả bóng `(T + 1 - min_history, 45, 14)` cho Cách hiểu B.

    Dùng cùng các cửa sổ chuẩn `[10, 30, 50, 100]` như Phase 3 nhưng biểu diễn theo từng quả bóng
    để có thể huấn luyện mô hình GBDT gọn nhẹ trên cửa sổ huấn luyện trượt `W` kỳ gần nhất.
    """
    y_hist = np.asarray(history_labels, dtype=np.float32)
    n_hist = y_hist.shape[0]
    windows = tuple(int(w) for w in rolling_windows)
    start_idx = max(int(min_history), max(windows), 2)
    if n_hist < start_idx:
        raise ValueError(f"history_labels length ({n_hist}) < min_history ({start_idx})")

    padded = np.vstack([y_hist, np.zeros((1, N_NUMBERS), dtype=np.float32)])
    total_rows = padded.shape[0]
    prefix = np.zeros((total_rows + 1, N_NUMBERS), dtype=np.float32)
    prefix[1:] = np.cumsum(padded, axis=0)

    valid_idx = np.arange(start_idx, total_rows)
    n_valid = len(valid_idx)

    freq_10 = (prefix[valid_idx] - prefix[valid_idx - windows[0]]) / float(windows[0])
    freq_30 = (prefix[valid_idx] - prefix[valid_idx - windows[1]]) / float(windows[1])
    freq_50 = (prefix[valid_idx] - prefix[valid_idx - windows[2]]) / float(windows[2])
    freq_100 = (prefix[valid_idx] - prefix[valid_idx - windows[3]]) / float(windows[3])

    full_gaps = _compute_absence_gaps_matrix(padded)[valid_idx]
    gap_norm = np.minimum(full_gaps, 30.0) / 30.0
    lag1 = padded[valid_idx - 1]
    lag2 = padded[valid_idx - 2]

    ball_values = np.arange(1, N_NUMBERS + 1, dtype=np.float32)
    even_mask = (ball_values % 2 == 0).astype(np.float32)
    low_mask = (ball_values <= float(low_max_number)).astype(np.float32)

    prev_draws = padded[valid_idx - 1]
    prev_sum_norm = ((prev_draws @ ball_values) / 138.0)[:, None]
    prev_even_ratio = ((prev_draws @ even_mask) / float(K_DRAWN))[:, None]
    prev_low_ratio = ((prev_draws @ low_mask) / float(K_DRAWN))[:, None]

    feature_tensor = np.empty((n_valid, N_NUMBERS, 14), dtype=np.float32)
    feature_tensor[:, :, 0] = freq_10
    feature_tensor[:, :, 1] = freq_30
    feature_tensor[:, :, 2] = freq_50
    feature_tensor[:, :, 3] = freq_100
    feature_tensor[:, :, 4] = freq_10 - freq_50
    feature_tensor[:, :, 5] = freq_30 - freq_100
    feature_tensor[:, :, 6] = gap_norm
    feature_tensor[:, :, 7] = lag1
    feature_tensor[:, :, 8] = lag2
    feature_tensor[:, :, 9] = prev_sum_norm
    feature_tensor[:, :, 10] = prev_even_ratio
    feature_tensor[:, :, 11] = prev_low_ratio
    feature_tensor[:, :, 12] = (ball_values / float(N_NUMBERS))[None, :]
    feature_tensor[:, :, 13] = (0.5 * even_mask + 0.5 * low_mask)[None, :]

    return feature_tensor, start_idx


def build_window_draw_features(
    history_labels: np.ndarray,
    window_size: int,
    min_start_index: int | None = None,
    low_max_number: int = 22,
) -> tuple[np.ndarray, int]:
    """Tạo ma trận đặc trưng cấp kỳ quay `(n_valid, 93)` cho 45-OvR ứng với cửa sổ nhìn lùi `W`.

    Gồm: 45 tần suất trượt theo cửa sổ W + 45 độ gan cắt chặn theo W + 3 đặc trưng tổng hợp kỳ s-1.
    """
    y_hist = np.asarray(history_labels, dtype=np.float32)
    window = int(window_size)
    n_hist = y_hist.shape[0]
    start_idx = max(window, 2) if min_start_index is None else max(int(min_start_index), window, 2)

    padded = np.vstack([y_hist, np.zeros((1, N_NUMBERS), dtype=np.float32)])
    total_rows = padded.shape[0]
    prefix = np.zeros((total_rows + 1, N_NUMBERS), dtype=np.float32)
    prefix[1:] = np.cumsum(padded, axis=0)

    valid_idx = np.arange(start_idx, total_rows)
    freq_w = (prefix[valid_idx] - prefix[valid_idx - window]) / float(window)
    gaps_w = np.minimum(_compute_absence_gaps_matrix(padded)[valid_idx], float(window)) / float(window)

    ball_values = np.arange(1, N_NUMBERS + 1, dtype=np.float32)
    even_mask = (ball_values % 2 == 0).astype(np.float32)
    low_mask = (ball_values <= float(low_max_number)).astype(np.float32)
    prev_draws = padded[valid_idx - 1]
    prev_agg = np.column_stack(
        [
            (prev_draws @ ball_values) / 138.0,
            (prev_draws @ even_mask) / float(K_DRAWN),
            (prev_draws @ low_mask) / float(K_DRAWN),
        ]
    ).astype(np.float32)

    X_draw = np.hstack([freq_w, gaps_w, prev_agg]).astype(np.float32)
    return X_draw, start_idx


def make_gbdt_classifier(
    family: str,
    reg_mode: str = "moderate",
    seed: int = 42,
    n_threads: int = 1,
    n_samples: int = 1000,
) -> Any:
    """Khởi tạo 1 bộ phân loại GBDT thuộc họ `XGBoost`, `LightGBM` hoặc `CatBoost`.

    Hai chế độ điều chuẩn:
    - `"strong"`: cây nông, học chậm, phạt L2 mạnh (`reg_lambda=50`) giống Phase 3 Tuned.
    - `"moderate"`: điều chuẩn vừa phải (`reg_lambda=5`, `lr=0.05`, `depth=4`) giúp cây tạo
      bảng xếp hạng Top-12 đa dạng hơn giữa các cửa sổ trượt thay vì co phẳng sát 6/45.
    """
    if reg_mode == "strong":
        n_estimators = 45
        learning_rate = 0.01
        max_depth = 3
        reg_lambda = 50.0
        min_child = max(5, min(30, n_samples // 10))
    elif reg_mode == "moderate":
        n_estimators = 55
        learning_rate = 0.05
        max_depth = 4
        reg_lambda = 5.0
        min_child = max(4, min(15, n_samples // 12))
    else:
        raise ValueError(f"Unsupported reg_mode: {reg_mode}")

    if family == "LightGBM":
        return LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=min(15, 2**max_depth - 1),
            max_depth=max_depth,
            min_child_samples=min_child,
            reg_lambda=reg_lambda,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=n_threads,
            verbosity=-1,
        )

    if family == "XGBoost":
        XGBClassifier = _import_xgboost_classifier()
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=float(max(1, min_child // 4)),
            reg_lambda=reg_lambda,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=n_threads,
            verbosity=0,
        )

    if family == "CatBoost":
        CatBoostClassifier = _import_catboost_classifier()
        return CatBoostClassifier(
            loss_function="Logloss",
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=max_depth,
            l2_leaf_reg=reg_lambda,
            subsample=0.8,
            rsm=0.8,
            random_seed=seed,
            thread_count=n_threads,
            verbose=0,
            allow_writing_files=False,
        )

    raise ValueError(f"Unsupported GBDT family: {family}")


def fit_predict_pooled_ball_model(
    X_train_tensor: np.ndarray,
    y_train_matrix: np.ndarray,
    X_target_slice: np.ndarray,
    family: str,
    reg_mode: str = "moderate",
    seed: int = 42,
    n_threads: int = 1,
) -> np.ndarray:
    """Huấn luyện 1 bộ GBDT cấp quả bóng trên `(N_train * 45, F)` và dự đoán 45 xác suất kỳ mục tiêu."""
    n_train, n_balls, n_feats = X_train_tensor.shape
    X_train_flat = X_train_tensor.reshape(n_train * n_balls, n_feats)
    y_train_flat = y_train_matrix.reshape(n_train * n_balls).astype(np.int32)
    X_target_flat = X_target_slice.reshape(n_balls, n_feats)

    # Bảo vệ biên nếu nhãn huấn luyện suy biến 1 lớp
    unique_classes = np.unique(y_train_flat)
    if len(unique_classes) < 2:
        return np.full(N_NUMBERS, UNIFORM_PROB, dtype=np.float64)

    clf = make_gbdt_classifier(
        family=family,
        reg_mode=reg_mode,
        seed=seed,
        n_threads=n_threads,
        n_samples=len(y_train_flat),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_train_flat, y_train_flat)
        probs = clf.predict_proba(X_target_flat)[:, 1]

    return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def fit_predict_ovr45_model(
    X_train_draws: np.ndarray,
    y_train_matrix: np.ndarray,
    X_target_draw: np.ndarray,
    family: str,
    reg_mode: str = "moderate",
    seed: int = 42,
    n_threads: int = 1,
) -> np.ndarray:
    """Huấn luyện 45 bộ GBDT độc lập (One-vs-Rest) cho từng quả bóng và dự đoán 45 xác suất kỳ mục tiêu."""
    n_train = X_train_draws.shape[0]
    probs_out = np.empty(N_NUMBERS, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ball_idx in range(N_NUMBERS):
            y_ball = y_train_matrix[:, ball_idx].astype(np.int32)
            pos_count = int(y_ball.sum())
            # Khi cửa sổ huấn luyện quá nhỏ (W = 1..15), nhiều bóng có 0 lần xuất hiện -> dùng tiên nghiệm làm mượt
            if pos_count == 0 or pos_count == n_train:
                smoothed = (float(pos_count) + UNIFORM_PROB) / (float(n_train) + 1.0)
                probs_out[ball_idx] = smoothed
                continue

            clf = make_gbdt_classifier(
                family=family,
                reg_mode=reg_mode,
                seed=seed + ball_idx,
                n_threads=n_threads,
                n_samples=n_train,
            )
            clf.fit(X_train_draws, y_ball)
            probs_out[ball_idx] = float(clf.predict_proba(X_target_draw)[0, 1])

    return np.clip(probs_out, 1e-6, 1.0 - 1e-6)


def fit_predict_single_gbdt_window_step(
    history_labels: np.ndarray,
    family: str,
    window_size: int,
    interpretation: str = "A",
    architecture: str = "pooled_ball",
    reg_mode: str = "moderate",
    max_train_draws_interp_a: int = 400,
    min_history: int = 100,
    seed: int = 42,
    n_threads: int = 1,
) -> np.ndarray:
    """Huấn luyện 1 mô hình `(family, window_size)` CHỈ từ `history_labels = Y[:t]` và dự đoán kỳ `t`.

    Chống rò rỉ dữ liệu tuyệt đối:
    - Hàm chỉ nhận `Y[:t]`, không thể thấy nhãn kỳ `t` hay tương lai.
    - `interpretation == "A"` (Feature Lookback Window W): tính đặc trưng riêng theo cửa sổ W,
      huấn luyện trên tối đa `max_train_draws_interp_a` kỳ quá khứ gần nhất trước `t` (giữ ổn định
      tốc độ CPU đồng thời đủ mẫu lớn).
    - `interpretation == "B"` (Sliding Training Window W): dùng đặc trưng đa quy mô chuẩn `[10,30,50,100]`,
      nhưng CHỈ huấn luyện trên đúng `W` kỳ gần nhất trước `t` (`[t - W, t - 1]`).
    """
    y_hist = np.asarray(history_labels, dtype=np.int8)
    n_hist = y_hist.shape[0]
    window = int(window_size)

    if interpretation == "A":
        if architecture == "pooled_ball":
            feat_tensor, start_idx = build_window_ball_features(
                y_hist,
                window_size=window,
                min_start_index=min_history,
            )
            # Hàng cuối cùng của feat_tensor ứng với kỳ mục tiêu t; các hàng trước đó ứng với [start_idx .. n_hist - 1]
            X_all_hist = feat_tensor[:-1]
            y_all_hist = y_hist[start_idx:n_hist]
            X_target = feat_tensor[-1]

            if max_train_draws_interp_a > 0 and len(X_all_hist) > max_train_draws_interp_a:
                X_train = X_all_hist[-max_train_draws_interp_a:]
                y_train = y_all_hist[-max_train_draws_interp_a:]
            else:
                X_train = X_all_hist
                y_train = y_all_hist

            return fit_predict_pooled_ball_model(
                X_train_tensor=X_train,
                y_train_matrix=y_train,
                X_target_slice=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=seed,
                n_threads=n_threads,
            )

        if architecture == "ovr45":
            X_draw_all, start_idx = build_window_draw_features(
                y_hist,
                window_size=window,
                min_start_index=min_history,
            )
            X_all_hist = X_draw_all[:-1]
            y_all_hist = y_hist[start_idx:n_hist]
            X_target = X_draw_all[-1:]

            if max_train_draws_interp_a > 0 and len(X_all_hist) > max_train_draws_interp_a:
                X_train = X_all_hist[-max_train_draws_interp_a:]
                y_train = y_all_hist[-max_train_draws_interp_a:]
            else:
                X_train = X_all_hist
                y_train = y_all_hist

            return fit_predict_ovr45_model(
                X_train_draws=X_train,
                y_train_matrix=y_train,
                X_target_draw=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=seed,
                n_threads=n_threads,
            )

        raise ValueError(f"Unsupported architecture: {architecture}")

    if interpretation == "B":
        if architecture == "pooled_ball":
            feat_tensor, start_idx = build_multiscale_ball_features(
                y_hist,
                rolling_windows=(10, 30, 50, 100),
                min_history=min_history,
            )
            X_all_hist = feat_tensor[:-1]
            y_all_hist = y_hist[start_idx:n_hist]
            X_target = feat_tensor[-1]

            # Cách hiểu B: CHỈ lấy đúng W kỳ gần nhất để huấn luyện
            actual_w = min(window, len(X_all_hist))
            X_train = X_all_hist[-actual_w:]
            y_train = y_all_hist[-actual_w:]

            return fit_predict_pooled_ball_model(
                X_train_tensor=X_train,
                y_train_matrix=y_train,
                X_target_slice=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=seed,
                n_threads=n_threads,
            )

        if architecture == "ovr45":
            dummy_row = np.zeros((1, N_NUMBERS), dtype=np.int8)
            padded = np.vstack([y_hist, dummy_row])
            feat_ds = build_causal_features(
                padded,
                rolling_windows=(10, 30, 50, 100),
                min_history=min_history,
            )
            X_all_hist = feat_ds.X[min_history:n_hist].astype(np.float32)
            y_all_hist = y_hist[min_history:n_hist]
            X_target = feat_ds.X[n_hist : n_hist + 1].astype(np.float32)

            actual_w = min(window, len(X_all_hist))
            X_train = X_all_hist[-actual_w:]
            y_train = y_all_hist[-actual_w:]

            return fit_predict_ovr45_model(
                X_train_draws=X_train,
                y_train_matrix=y_train,
                X_target_draw=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=seed,
                n_threads=n_threads,
            )

        raise ValueError(f"Unsupported architecture: {architecture}")

    raise ValueError(f"Unsupported interpretation: {interpretation}. Expected 'A' or 'B'.")


def _run_one_model_over_draws(
    y_all: np.ndarray,
    draw_indices: list[int],
    family: str,
    window_size: int,
    interpretation: str,
    architecture: str,
    reg_mode: str,
    max_train_draws_interp_a: int,
    min_history: int,
    base_seed: int,
    model_idx: int,
) -> tuple[int, np.ndarray]:
    """Hàm worker chạy tuần tự 1 mô hình `(family, W)` qua toàn bộ các kỳ cần cuốn chiếu.

    Tối ưu cực lớn cho Cách hiểu A & B:
    - Với mỗi mô hình `(family, W)`, ta có thể tính trước bảng đặc trưng nhân quả từng kỳ CHỈ MỘT LẦN
      trên tiền tố tối đa cần thiết, nhưng để giữ đảm bảo chống rò rỉ tuyệt đối và kiểm chứng toán học
      đơn giản, ta tính mảng đặc trưng nhân quả đúng 1 lần theo công thức chỉ dùng `< draw_idx`
      (đã được chứng minh bit-identical bằng unit test), sau đó chỉ lặp bước `fit -> predict` cho
      từng `draw_idx` trên đúng phần quá khứ `< draw_idx`!
    """
    n_steps = len(draw_indices)
    max_draw_index = max(draw_indices)
    probs_for_model = np.empty((n_steps, N_NUMBERS), dtype=np.float32)

    # Tiền tính ma trận đặc trưng nhân quả cho các kỳ <= max_draw_index (hàng s chỉ đọc y_all[:s])
    # Lưu ý: cắt cứng y_all[:max_draw_index] trước khi tính -> không bao giờ chạm vào nhãn kỳ cuối.
    y_prefix = np.asarray(y_all[:max_draw_index], dtype=np.int8)
    window = int(window_size)

    if interpretation == "A" and architecture == "pooled_ball":
        full_tensor, start_idx = build_window_ball_features(
            y_prefix,
            window_size=window,
            min_start_index=min_history,
        )
        for step_pos, draw_idx in enumerate(draw_indices):
            rel_t = draw_idx - start_idx
            X_hist_all = full_tensor[:rel_t]
            y_hist_all = y_all[start_idx:draw_idx]
            X_target = full_tensor[rel_t]

            if max_train_draws_interp_a > 0 and len(X_hist_all) > max_train_draws_interp_a:
                X_train = X_hist_all[-max_train_draws_interp_a:]
                y_train = y_hist_all[-max_train_draws_interp_a:]
            else:
                X_train = X_hist_all
                y_train = y_hist_all

            probs_for_model[step_pos] = fit_predict_pooled_ball_model(
                X_train_tensor=X_train,
                y_train_matrix=y_train,
                X_target_slice=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=base_seed + model_idx * 17,
                n_threads=1,
            ).astype(np.float32)
        return model_idx, probs_for_model

    if interpretation == "B" and architecture == "pooled_ball":
        full_tensor, start_idx = build_multiscale_ball_features(
            y_prefix,
            rolling_windows=(10, 30, 50, 100),
            min_history=min_history,
        )
        for step_pos, draw_idx in enumerate(draw_indices):
            rel_t = draw_idx - start_idx
            X_hist_all = full_tensor[:rel_t]
            y_hist_all = y_all[start_idx:draw_idx]
            X_target = full_tensor[rel_t]

            actual_w = min(window, len(X_hist_all))
            X_train = X_hist_all[-actual_w:]
            y_train = y_hist_all[-actual_w:]

            probs_for_model[step_pos] = fit_predict_pooled_ball_model(
                X_train_tensor=X_train,
                y_train_matrix=y_train,
                X_target_slice=X_target,
                family=family,
                reg_mode=reg_mode,
                seed=base_seed + model_idx * 17,
                n_threads=1,
            ).astype(np.float32)
        return model_idx, probs_for_model

    # Trường hợp tổng quát (ovr45 hoặc kiểm chứng từng bước độc lập)
    for step_pos, draw_idx in enumerate(draw_indices):
        probs_for_model[step_pos] = fit_predict_single_gbdt_window_step(
            history_labels=y_all[:draw_idx],
            family=family,
            window_size=window,
            interpretation=interpretation,
            architecture=architecture,
            reg_mode=reg_mode,
            max_train_draws_interp_a=max_train_draws_interp_a,
            min_history=min_history,
            seed=base_seed + model_idx * 17,
            n_threads=1,
        ).astype(np.float32)

    return model_idx, probs_for_model


def build_model_catalog(
    windows: Sequence[int],
    families: Sequence[str] = GBDT_FAMILIES,
) -> list[dict[str, Any]]:
    """Tạo danh mục chuẩn cho toàn bộ `len(families) * len(windows)` mô hình (mặc định 105 mô hình)."""
    catalog: list[dict[str, Any]] = []
    for family in families:
        for window in windows:
            catalog.append(
                {
                    "family": str(family),
                    "window": int(window),
                    "model_name": f"{family}_W{int(window):02d}",
                }
            )
    return catalog


def run_105_model_walkforward(
    draws_df: pd.DataFrame,
    y_all: np.ndarray,
    windows: Sequence[int],
    n_eval_draws: int = 100,
    n_warmup_draws: int = 60,
    interpretation: str = "B",
    architecture: str = "pooled_ball",
    reg_mode: str = "moderate",
    max_train_draws_interp_a: int = 400,
    min_history: int = 100,
    seed: int = 42,
    n_jobs: int = -1,
    families: Sequence[str] = GBDT_FAMILIES,
) -> dict[str, Any]:
    """Chạy song song toàn bộ kho 105 mô hình (3 GBDT × 35 cửa sổ) trên `n_warmup + n_eval` kỳ.

    Song song hóa theo trục 105 mô hình bằng `joblib.Parallel` (mỗi worker dùng 1 thread GBDT)
    để khai thác tối đa toàn bộ nhân CPU và tránh tranh chấp luồng OpenMP.
    """
    total_available = len(y_all)
    total_wf_draws = int(n_warmup_draws) + int(n_eval_draws)
    start_draw_index = total_available - total_wf_draws
    if start_draw_index <= min_history:
        raise ValueError(
            f"start_draw_index ({start_draw_index}) must be > min_history ({min_history})"
        )

    draw_indices = list(range(start_draw_index, total_available))
    catalog = build_model_catalog(windows=windows, families=families)
    n_models = len(catalog)

    print(
        f"  Running {n_models} GBDT models ({len(families)} families x {len(windows)} windows) "
        f"| mode={interpretation}/{architecture}/{reg_mode} | draws={total_wf_draws} "
        f"({n_warmup_draws} warm-up + {n_eval_draws} eval) | n_jobs={n_jobs}...",
        flush=True,
    )
    t_start = time.perf_counter()

    tasks = []
    for model_idx, spec in enumerate(catalog):
        tasks.append(
            delayed(_run_one_model_over_draws)(
                y_all=y_all,
                draw_indices=draw_indices,
                family=spec["family"],
                window_size=spec["window"],
                interpretation=interpretation,
                architecture=architecture,
                reg_mode=reg_mode,
                max_train_draws_interp_a=max_train_draws_interp_a,
                min_history=min_history,
                base_seed=seed,
                model_idx=model_idx,
            )
        )

    worker_outputs = Parallel(n_jobs=n_jobs, verbose=0)(tasks)
    elapsed_sec = time.perf_counter() - t_start

    # Ghép thành mảng (total_wf_draws, n_models, 45)
    probs_matrix = np.empty((total_wf_draws, n_models, N_NUMBERS), dtype=np.float32)
    for model_idx, model_probs in worker_outputs:
        probs_matrix[:, model_idx, :] = model_probs

    # Trích Top-12 (giữ đúng thứ tự hạng 1..12, 1-indexed) và Top-6 cho từng kỳ và từng mô hình
    top12_picks = np.empty((total_wf_draws, n_models, 12), dtype=np.int16)
    top6_picks = np.empty((total_wf_draws, n_models, K_DRAWN), dtype=np.int16)

    for model_idx in range(n_models):
        model_probs_2d = probs_matrix[:, model_idx, :].astype(np.float64)
        ranked_zero_based = select_top_k(model_probs_2d, k=12, seed=seed + model_idx * 31)
        top12_picks[:, model_idx, :] = (ranked_zero_based + 1).astype(np.int16)
        top6_picks[:, model_idx, :] = (ranked_zero_based[:, :K_DRAWN] + 1).astype(np.int16)

    y_true = y_all[start_draw_index:total_available].astype(np.int8)
    draw_ids = draws_df["draw_id"].iloc[start_draw_index:total_available].astype(str).to_numpy()
    dates = draws_df["date"].iloc[start_draw_index:total_available].astype(str).to_numpy()

    print(
        f"  -> Completed {n_models} models x {total_wf_draws} draws in {elapsed_sec:.2f}s "
        f"({elapsed_sec / total_wf_draws:.2f}s/draw).",
        flush=True,
    )

    return {
        "probs": probs_matrix,
        "top12_picks": top12_picks,
        "top6_picks": top6_picks,
        "y_true": y_true,
        "draw_ids": draw_ids,
        "dates": dates,
        "model_names": np.asarray([spec["model_name"] for spec in catalog]),
        "model_families": np.asarray([spec["family"] for spec in catalog]),
        "model_windows": np.asarray([spec["window"] for spec in catalog], dtype=np.int32),
        "start_draw_index": int(start_draw_index),
        "n_warmup_draws": int(n_warmup_draws),
        "n_eval_draws": int(n_eval_draws),
        "interpretation": str(interpretation),
        "architecture": str(architecture),
        "reg_mode": str(reg_mode),
        "loop_runtime_sec": float(elapsed_sec),
    }


def save_phase4c_cache(cache_path: Path, pool_data: dict[str, Any]) -> None:
    """Lưu kho xác suất và Top-12 của 105 mô hình ra tệp nén .npz."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        probs=pool_data["probs"].astype(np.float32),
        top12_picks=pool_data["top12_picks"].astype(np.int16),
        top6_picks=pool_data["top6_picks"].astype(np.int16),
        y_true=pool_data["y_true"].astype(np.int8),
        draw_ids=pool_data["draw_ids"].astype(str),
        dates=pool_data["dates"].astype(str),
        model_names=pool_data["model_names"].astype(str),
        model_families=pool_data["model_families"].astype(str),
        model_windows=pool_data["model_windows"].astype(np.int32),
        start_draw_index=np.asarray([pool_data["start_draw_index"]], dtype=np.int32),
        n_warmup_draws=np.asarray([pool_data["n_warmup_draws"]], dtype=np.int32),
        n_eval_draws=np.asarray([pool_data["n_eval_draws"]], dtype=np.int32),
        meta_strings=np.asarray(
            [
                pool_data["interpretation"],
                pool_data["architecture"],
                pool_data["reg_mode"],
            ]
        ),
        loop_runtime_sec=np.asarray([pool_data["loop_runtime_sec"]], dtype=np.float64),
    )


def load_phase4c_cache(cache_path: Path) -> dict[str, Any]:
    """Nạp lại tệp bộ nhớ đệm .npz của kho 105 mô hình Giai đoạn 4C."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Phase 4C cache not found: {cache_path}")
    archive = np.load(cache_path, allow_pickle=False)
    meta = [str(item) for item in archive["meta_strings"]]
    return {
        "probs": archive["probs"].astype(np.float32),
        "top12_picks": archive["top12_picks"].astype(np.int16),
        "top6_picks": archive["top6_picks"].astype(np.int16),
        "y_true": archive["y_true"].astype(np.int8),
        "draw_ids": archive["draw_ids"].astype(str),
        "dates": archive["dates"].astype(str),
        "model_names": archive["model_names"].astype(str),
        "model_families": archive["model_families"].astype(str),
        "model_windows": archive["model_windows"].astype(np.int32),
        "start_draw_index": int(archive["start_draw_index"][0]),
        "n_warmup_draws": int(archive["n_warmup_draws"][0]),
        "n_eval_draws": int(archive["n_eval_draws"][0]),
        "interpretation": meta[0],
        "architecture": meta[1],
        "reg_mode": meta[2],
        "loop_runtime_sec": float(archive["loop_runtime_sec"][0]),
    }


def filter_pool_by_windows(pool_data: dict[str, Any], min_window: int, max_window: int = 10000) -> dict[str, Any]:
    """Cắt con một kho mô hình đã lưu cache theo dải cửa sổ `[min_window, max_window]` (không cần train lại)."""
    windows = np.asarray(pool_data["model_windows"], dtype=np.int32)
    keep_mask = (windows >= int(min_window)) & (windows <= int(max_window))
    if int(keep_mask.sum()) < 15:
        raise ValueError(f"Filtered pool has only {int(keep_mask.sum())} models (< 15 required for Top-15).")
    filtered = dict(pool_data)
    filtered["probs"] = pool_data["probs"][:, keep_mask, :]
    filtered["top12_picks"] = pool_data["top12_picks"][:, keep_mask, :]
    filtered["top6_picks"] = pool_data["top6_picks"][:, keep_mask, :]
    filtered["model_names"] = pool_data["model_names"][keep_mask]
    filtered["model_families"] = pool_data["model_families"][keep_mask]
    filtered["model_windows"] = pool_data["model_windows"][keep_mask]
    return filtered


def _run_one_expanding_model_over_draws(
    y_all: np.ndarray,
    draw_indices: list[int],
    family: str,
    reg_mode: str,
    min_history: int,
    base_seed: int,
    fam_idx: int,
) -> tuple[int, np.ndarray]:
    """Chạy cuốn chiếu 1 mô hình đối chứng Expanding (huấn luyện toàn bộ lịch sử 100..t-1)."""
    n_steps = len(draw_indices)
    max_draw_index = max(draw_indices)
    probs_for_model = np.empty((n_steps, N_NUMBERS), dtype=np.float32)

    y_prefix = np.asarray(y_all[:max_draw_index], dtype=np.int8)
    full_tensor, start_idx = build_multiscale_ball_features(
        y_prefix,
        rolling_windows=(10, 30, 50, 100),
        min_history=min_history,
    )
    for step_pos, draw_idx in enumerate(draw_indices):
        rel_t = draw_idx - start_idx
        X_train = full_tensor[:rel_t]
        y_train = y_all[start_idx:draw_idx]
        X_target = full_tensor[rel_t]
        probs_for_model[step_pos] = fit_predict_pooled_ball_model(
            X_train_tensor=X_train,
            y_train_matrix=y_train,
            X_target_slice=X_target,
            family=family,
            reg_mode=reg_mode,
            seed=base_seed + fam_idx * 17,
            n_threads=1,
        ).astype(np.float32)
    return fam_idx, probs_for_model


def run_expanding_reference_models(
    draws_df: pd.DataFrame,
    y_all: np.ndarray,
    n_eval_draws: int = 100,
    reg_mode: str = "moderate",
    min_history: int = 100,
    seed: int = 42,
    n_jobs: int = 3,
    families: Sequence[str] = GBDT_FAMILIES,
) -> dict[str, Any]:
    """Chạy 3 mô hình đối chứng Expanding (XGBoost, LightGBM, CatBoost) trên đúng 100 kỳ đánh giá chính."""
    total_available = len(y_all)
    start_draw_index = total_available - int(n_eval_draws)
    draw_indices = list(range(start_draw_index, total_available))
    t0 = time.perf_counter()

    tasks = [
        delayed(_run_one_expanding_model_over_draws)(
            y_all=y_all,
            draw_indices=draw_indices,
            family=str(fam),
            reg_mode=reg_mode,
            min_history=min_history,
            base_seed=seed,
            fam_idx=idx,
        )
        for idx, fam in enumerate(families)
    ]
    worker_out = Parallel(n_jobs=min(n_jobs, len(families)), verbose=0)(tasks)
    elapsed = time.perf_counter() - t0

    probs = np.empty((n_eval_draws, len(families), N_NUMBERS), dtype=np.float32)
    for idx, p_arr in worker_out:
        probs[:, idx, :] = p_arr

    top12_picks = np.empty((n_eval_draws, len(families), 12), dtype=np.int16)
    top6_picks = np.empty((n_eval_draws, len(families), K_DRAWN), dtype=np.int16)
    for idx in range(len(families)):
        ranked = select_top_k(probs[:, idx, :].astype(np.float64), k=12, seed=seed + idx * 31)
        top12_picks[:, idx, :] = (ranked + 1).astype(np.int16)
        top6_picks[:, idx, :] = (ranked[:, :K_DRAWN] + 1).astype(np.int16)

    print(f"  -> Completed 3 Expanding ref models ({reg_mode}) x {n_eval_draws} draws in {elapsed:.2f}s.", flush=True)
    return {
        "probs": probs,
        "top12_picks": top12_picks,
        "top6_picks": top6_picks,
        "y_true": y_all[start_draw_index:total_available].astype(np.int8),
        "draw_ids": draws_df["draw_id"].iloc[start_draw_index:total_available].astype(str).to_numpy(),
        "dates": draws_df["date"].iloc[start_draw_index:total_available].astype(str).to_numpy(),
        "model_names": np.asarray([f"{f}_Expanding" for f in families]),
        "model_families": np.asarray([str(f) for f in families]),
        "model_windows": np.asarray([0 for _ in families], dtype=np.int32),
        "start_draw_index": int(start_draw_index),
        "n_warmup_draws": 0,
        "n_eval_draws": int(n_eval_draws),
        "interpretation": "Expanding",
        "architecture": "pooled_ball",
        "reg_mode": str(reg_mode),
        "loop_runtime_sec": float(elapsed),
    }
