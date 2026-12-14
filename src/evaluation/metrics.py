"""Các hàm tính độ đo đánh giá, chọn Top-6 phá đồng hạng ngẫu nhiên và khoảng tin cậy Bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import (
    K_DRAWN,
    N_NUMBERS,
    THEORETICAL_AVG_HITS_AT_6,
    THEORETICAL_HIT_RATE_GE_3,
    THEORETICAL_UNIFORM_BRIER,
    THEORETICAL_UNIFORM_LOG_LOSS,
    UNIFORM_PROB,
)


def validate_inputs(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra kích thước mảng 2 chiều (N, 45), không chứa NaN/Inf và xác suất thuộc [0, 1]."""
    true_labels = np.asarray(y_true, dtype=np.float64)
    predicted_probs = np.asarray(y_prob, dtype=np.float64)

    if true_labels.ndim != 2 or predicted_probs.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays, got y_true={true_labels.shape}, y_prob={predicted_probs.shape}"
        )
    if true_labels.shape != predicted_probs.shape:
        raise ValueError(
            f"Shape mismatch: y_true={true_labels.shape} vs y_prob={predicted_probs.shape}"
        )
    if true_labels.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected {N_NUMBERS} columns, got {true_labels.shape[1]}")
    if np.any(np.isnan(predicted_probs)) or np.any(np.isinf(predicted_probs)):
        raise ValueError("Predicted probabilities contain NaN or Inf.")
    if np.any((predicted_probs < -1e-9) | (predicted_probs > 1.0 + 1e-9)):
        raise ValueError(
            f"Predicted probabilities out of [0, 1]: "
            f"min={predicted_probs.min():.6f}, max={predicted_probs.max():.6f}"
        )

    clipped_probs = np.clip(predicted_probs, 0.0, 1.0)
    return true_labels, clipped_probs


def select_top_k(
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    seed: int = 42,
) -> np.ndarray:
    """Chọn ra chỉ số của k bóng có xác suất cao nhất ở mỗi kỳ quay.

    Phá đồng hạng công bằng (Tie-breaking):
    - Nếu các bóng có xác suất khác nhau rõ rệt, thứ tự phụ thuộc hoàn toàn vào y_prob.
    - Nếu nhiều bóng có xác suất bằng nhau hệt nhau (ví dụ mốc Uniform 6/45), ta dùng
      khóa phụ ngẫu nhiên có seed cố định để tránh thiên vị luôn chọn 6 bóng đầu (01..06).
    """
    predicted_probs = np.asarray(y_prob, dtype=np.float64)
    n_draws, n_balls = predicted_probs.shape
    random_generator = np.random.default_rng(seed)
    top_indices = np.empty((n_draws, k), dtype=np.int64)

    for draw_index in range(n_draws):
        prob_row = predicted_probs[draw_index]
        # np.lexsort sắp xếp theo khóa cuối cùng (-prob_row: giảm dần xác suất) làm khóa chính,
        # và khóa đầu tiên (tie_breaker: số ngẫu nhiên) để phá đồng hạng.
        tie_breaker = random_generator.random(n_balls)
        sorted_order = np.lexsort((tie_breaker, -prob_row))
        top_indices[draw_index] = sorted_order[:k]

    return top_indices


def compute_hits_per_draw(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    seed: int = 42,
) -> np.ndarray:
    """Đếm số bóng dự đoán trúng trong Top-k của từng kỳ quay."""
    true_labels, predicted_probs = validate_inputs(y_true, y_prob)
    top_indices = select_top_k(predicted_probs, k=k, seed=seed)

    n_draws = true_labels.shape[0]
    hits_per_draw = np.empty(n_draws, dtype=np.int64)
    for draw_index in range(n_draws):
        chosen_balls = top_indices[draw_index]
        hits_per_draw[draw_index] = int(true_labels[draw_index, chosen_balls].sum())

    return hits_per_draw


def compute_draw_log_losses(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Tính Binary Cross-Entropy (Log Loss) trung bình trên 45 bóng cho từng kỳ quay."""
    true_labels, predicted_probs = validate_inputs(y_true, y_prob)
    # Cắt chặn xác suất trong [eps, 1 - eps] để tránh log(0) gây ra vô cực (Inf)
    safe_probs = np.clip(predicted_probs, eps, 1.0 - eps)
    element_losses = -(
        true_labels * np.log(safe_probs) + (1.0 - true_labels) * np.log(1.0 - safe_probs)
    )
    return np.mean(element_losses, axis=1)


def compute_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Tính Log Loss (Binary Cross-Entropy) trung bình trên toàn bộ ma trận N x 45."""
    draw_log_losses = compute_draw_log_losses(y_true, y_prob, eps=eps)
    return float(np.mean(draw_log_losses))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính Brier Score (sai số bình phương trung bình của xác suất) trên toàn bộ N x 45 nhãn."""
    true_labels, predicted_probs = validate_inputs(y_true, y_prob)
    squared_errors = (predicted_probs - true_labels) ** 2
    return float(np.mean(squared_errors))


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Tính khoảng tin cậy Bootstrap (phương pháp phân vị) cho giá trị trung bình của vector 1D."""
    metric_values = np.asarray(values, dtype=np.float64)
    sample_count = len(metric_values)
    random_generator = np.random.default_rng(seed)

    # Lấy mẫu có hoàn lại n_bootstrap lần, mỗi lần chọn sample_count kỳ
    resample_indices = random_generator.integers(0, sample_count, size=(n_bootstrap, sample_count))
    bootstrap_means = metric_values[resample_indices].mean(axis=1)

    tail_alpha = (1.0 - ci) / 2.0
    lower_bound, upper_bound = np.quantile(bootstrap_means, [tail_alpha, 1.0 - tail_alpha])
    return float(lower_bound), float(upper_bound)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    hit_threshold: int = 3,
    eps: float = 1e-15,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính đầy đủ bộ độ đo đánh giá (Hits@6, Hit Rate >= 3, Log Loss, Brier, phân bố xác suất)."""
    true_labels, predicted_probs = validate_inputs(y_true, y_prob)
    n_draws = true_labels.shape[0]

    hits_per_draw = compute_hits_per_draw(true_labels, predicted_probs, k=k, seed=seed)
    hit_ge_threshold = (hits_per_draw >= hit_threshold).astype(np.float64)
    draw_log_losses = compute_draw_log_losses(true_labels, predicted_probs, eps=eps)

    avg_hits = float(hits_per_draw.mean())
    hit_rate_ge_3 = float(hit_ge_threshold.mean())
    mean_log_loss = float(draw_log_losses.mean())
    brier_score = compute_brier_score(true_labels, predicted_probs)

    hits_ci = bootstrap_ci(hits_per_draw, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    hit_rate_ge3_ci = bootstrap_ci(hit_ge_threshold, n_bootstrap=n_bootstrap, ci=ci, seed=seed + 1)
    log_loss_ci = bootstrap_ci(draw_log_losses, n_bootstrap=n_bootstrap, ci=ci, seed=seed + 2)

    hit_distribution: dict[str, int] = {}
    for hit_count in range(k + 1):
        hit_distribution[str(hit_count)] = int(np.sum(hits_per_draw == hit_count))

    return {
        "n_draws": int(n_draws),
        "avg_hits_at_6": avg_hits,
        "avg_hits_ci_95": [hits_ci[0], hits_ci[1]],
        "delta_hits_vs_theory": avg_hits - THEORETICAL_AVG_HITS_AT_6,
        "hit_rate_ge_3": hit_rate_ge_3,
        "hit_rate_ge_3_pct": hit_rate_ge_3 * 100.0,
        "hit_rate_ge_3_ci_95": [hit_rate_ge3_ci[0], hit_rate_ge3_ci[1]],
        "log_loss": mean_log_loss,
        "log_loss_ci_95": [log_loss_ci[0], log_loss_ci[1]],
        "delta_log_loss_vs_uniform": mean_log_loss - THEORETICAL_UNIFORM_LOG_LOSS,
        "brier_score": brier_score,
        "mean_prob_sum": float(predicted_probs.sum(axis=1).mean()),
        "prob_mean": float(predicted_probs.mean()),
        "prob_std": float(predicted_probs.std()),
        "prob_min": float(predicted_probs.min()),
        "prob_max": float(predicted_probs.max()),
        "hit_distribution": hit_distribution,
    }


def theoretical_reference_metrics() -> dict[str, float]:
    """Trả về bộ giá trị mốc lý thuyết giải tích của chiến lược chọn ngẫu nhiên đều."""
    return {
        "avg_hits_at_6": THEORETICAL_AVG_HITS_AT_6,
        "hit_rate_ge_3": THEORETICAL_HIT_RATE_GE_3,
        "hit_rate_ge_3_pct": THEORETICAL_HIT_RATE_GE_3 * 100.0,
        "log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
        "brier_score": THEORETICAL_UNIFORM_BRIER,
        "uniform_prob": UNIFORM_PROB,
    }
