"""Các mô hình Xác suất ở Giai đoạn 2 cho Vietlott Mega 6/45:
1. Tần suất lịch sử làm mượt Dirichlet (SmoothedFrequencyModel)
2. Xích Markov bậc 1 với ma trận chuyển tiếp 45 x 45 (FirstOrderMarkovModel)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.models.base import BaseLotteryModel

# Tỷ lệ chuẩn hóa cho prior Dirichlet: 45 / 6 = 7.5
# Đảm bảo tổng xác suất dự đoán của 45 bóng luôn bằng đúng 6.0 với mọi giá trị alpha >= 0.
PRIOR_RATIO: float = N_NUMBERS / K_DRAWN


class SmoothedFrequencyModel(BaseLotteryModel):
    """Ước lượng tần suất xuất hiện lịch sử có làm mượt Dirichlet / Laplace.

    Công thức cho quả bóng i khi có c_i lần xuất hiện trong N kỳ trước đó:
        p_i = (c_i + alpha) / (N + 7.5 * alpha)

    Tính chất toán học quan trọng:
    - Tổng p_i trên 45 bóng luôn bằng (6*N + 45*alpha) / (N + 7.5*alpha) = 6.0 chính xác.
    - Khi alpha = 0: trở về tần suất thực nghiệm thuần túy (MLE = c_i / N).
    - Khi alpha -> vô cực: xác suất co dần về mốc ngẫu nhiên đều 6 / 45.
    """

    name = "Smoothed Historical Frequency"
    group = "Probabilistic"

    def __init__(
        self,
        alpha: float = 10.0,
        mode: Literal["static", "expanding"] = "static",
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if mode not in ("static", "expanding"):
            raise ValueError(f"mode must be 'static' or 'expanding', got {mode}")

        self.alpha = float(alpha)
        self.mode = mode
        self.fitted_probs_: np.ndarray | None = None
        self.train_counts_: np.ndarray | None = None
        self.n_train_: int = 0

    def get_params(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "mode": self.mode}

    def fit(self, y_train: np.ndarray) -> "SmoothedFrequencyModel":
        """Học vector tần suất làm mượt cố định từ tập Train."""
        train_labels = np.asarray(y_train, dtype=np.float64)
        self.n_train_ = train_labels.shape[0]
        self.train_counts_ = train_labels.sum(axis=0)

        denominator = self.n_train_ + PRIOR_RATIO * self.alpha
        smoothed_probs = (self.train_counts_ + self.alpha) / denominator
        self.fitted_probs_ = self._validate_probs(smoothed_probs)
        return self

    def predict_static(self, n_draws: int) -> np.ndarray:
        """Lặp lại vector xác suất đã học trên Train cho n_draws kỳ quay."""
        if self.fitted_probs_ is None:
            raise RuntimeError("Model must be fitted before predict_static.")
        return np.tile(self.fitted_probs_, (n_draws, 1))

    def predict_expanding(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Dự đoán cuốn chiếu nhân quả (expanding window) cho các kỳ [start_idx, end_idx).

        Để dự đoán kỳ t, mô hình chỉ cộng dồn số lần xuất hiện từ kỳ 0 đến kỳ t - 1,
        tuyệt đối không dùng thông tin của kỳ t hoặc các kỳ tương lai.
        """
        all_labels = np.asarray(y_all, dtype=np.float64)
        output_count = end_idx - start_idx
        if output_count <= 0:
            raise ValueError("end_idx must be > start_idx")

        # Tổng tiền tố: prefix_counts[t] = tổng số lần xuất hiện trong các kỳ 0..t-1
        prefix_counts = np.zeros((all_labels.shape[0] + 1, N_NUMBERS), dtype=np.float64)
        prefix_counts[1:] = np.cumsum(all_labels, axis=0)

        predicted_probs = np.empty((output_count, N_NUMBERS), dtype=np.float64)
        for offset, draw_index in enumerate(range(start_idx, end_idx)):
            if draw_index == 0:
                # Kỳ đầu tiên chưa có lịch sử nên dùng phân bố đều 6/45
                predicted_probs[offset] = UNIFORM_PROB
            else:
                counts_before_draw = prefix_counts[draw_index]
                denominator = float(draw_index) + PRIOR_RATIO * self.alpha
                predicted_probs[offset] = (counts_before_draw + self.alpha) / denominator

        return self._validate_probs(predicted_probs)

    def predict_slice(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Dự đoán cho đoạn [start_idx, end_idx) theo chế độ đã cấu hình (static/expanding)."""
        if self.mode == "static":
            return self.predict_static(end_idx - start_idx)
        return self.predict_expanding(y_all, start_idx, end_idx)


class FirstOrderMarkovModel(BaseLotteryModel):
    """Xích Markov bậc 1 trên 45 quả bóng bằng ma trận xác suất chuyển tiếp 45 x 45.

    Xác suất chuyển tiếp từ bóng i ở kỳ t-1 sang bóng j ở kỳ t:
        M[i, j] = (C[i, j] + alpha) / (n_i + 7.5 * alpha)
    trong đó:
    - C[i, j]: số cặp kỳ liên tiếp mà bóng i xuất hiện ở kỳ trước và bóng j xuất hiện ở kỳ sau.
    - n_i: tổng số lần bóng i xuất hiện ở kỳ trước.
    - Mỗi hàng của M có tổng đúng bằng 6.0.

    Từ 6 bóng hoạt động ở kỳ liền trước y_{t-1}, xác suất dự đoán cho kỳ t là:
        p_t = (y_{t-1} @ M) / 6
    (tổng xác suất trên 45 bóng vẫn bằng đúng 6.0 và co về 6/45 khi alpha -> vô cực).
    """

    name = "First-Order Markov Chain"
    group = "Probabilistic"

    def __init__(
        self,
        alpha: float = 25.0,
        mode: Literal["static", "expanding"] = "static",
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if mode not in ("static", "expanding"):
            raise ValueError(f"mode must be 'static' or 'expanding', got {mode}")

        self.alpha = float(alpha)
        self.mode = mode
        self.transition_matrix_: np.ndarray | None = None
        self.cooccurrence_: np.ndarray | None = None
        self.prev_counts_: np.ndarray | None = None

    def get_params(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "mode": self.mode}

    def _matrix_from_counts(
        self,
        transition_counts: np.ndarray,
        prev_ball_counts: np.ndarray,
    ) -> np.ndarray:
        """Tính ma trận chuyển tiếp 45 x 45 từ bảng đếm cặp liên tiếp và tần suất kỳ trước."""
        denominators = prev_ball_counts[:, None] + PRIOR_RATIO * self.alpha
        transition_matrix = np.full((N_NUMBERS, N_NUMBERS), UNIFORM_PROB, dtype=np.float64)

        # Chỉ chia ở các hàng có mẫu số > 0; nếu bóng chưa từng xuất hiện và alpha = 0 thì giữ 6/45
        for ball_index in range(N_NUMBERS):
            row_denominator = float(denominators[ball_index, 0])
            if row_denominator > 0.0:
                transition_matrix[ball_index] = (
                    transition_counts[ball_index] + self.alpha
                ) / row_denominator

        return transition_matrix

    def fit(self, y_train: np.ndarray) -> "FirstOrderMarkovModel":
        """Ước lượng ma trận chuyển tiếp 45 x 45 từ các cặp kỳ liên tiếp trong tập Train."""
        train_labels = np.asarray(y_train, dtype=np.float64)
        if train_labels.shape[0] < 2:
            raise ValueError("Need at least 2 draws to fit 1st-order Markov Chain.")

        prev_draws = train_labels[:-1]
        next_draws = train_labels[1:]
        self.cooccurrence_ = prev_draws.T @ next_draws  # Kích thước (45, 45)
        self.prev_counts_ = prev_draws.sum(axis=0)  # Kích thước (45,)
        self.transition_matrix_ = self._matrix_from_counts(self.cooccurrence_, self.prev_counts_)
        return self

    def predict_static(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Dự đoán các kỳ [start_idx, end_idx) bằng ma trận chuyển tiếp cố định đã học trên Train."""
        if self.transition_matrix_ is None:
            raise RuntimeError("Model must be fitted before predict_static.")

        all_labels = np.asarray(y_all, dtype=np.float64)
        output_count = end_idx - start_idx
        predicted_probs = np.empty((output_count, N_NUMBERS), dtype=np.float64)

        for offset, draw_index in enumerate(range(start_idx, end_idx)):
            if draw_index == 0:
                predicted_probs[offset] = UNIFORM_PROB
            else:
                prev_draw_vector = all_labels[draw_index - 1]
                predicted_probs[offset] = (prev_draw_vector @ self.transition_matrix_) / float(K_DRAWN)

        return self._validate_probs(predicted_probs)

    def predict_expanding(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Dự đoán cuốn chiếu nhân quả (expanding window) cho Xích Markov bậc 1.

        Khi dự đoán kỳ t, bảng đếm chuyển tiếp chỉ gồm các cặp (tau-1 -> tau) với tau <= t-1.
        Chỉ sau khi dự đoán xong kỳ t, kết quả thật của kỳ t mới được cộng thêm để dùng cho kỳ t+1.
        """
        all_labels = np.asarray(y_all, dtype=np.float64)
        output_count = end_idx - start_idx
        predicted_probs = np.empty((output_count, N_NUMBERS), dtype=np.float64)

        # Khởi tạo bảng đếm từ toàn bộ các cặp chuyển tiếp nằm trước start_idx
        transition_counts = np.zeros((N_NUMBERS, N_NUMBERS), dtype=np.float64)
        prev_ball_counts = np.zeros(N_NUMBERS, dtype=np.float64)
        if start_idx >= 2:
            initial_prev_draws = all_labels[: start_idx - 1]
            initial_next_draws = all_labels[1:start_idx]
            transition_counts = initial_prev_draws.T @ initial_next_draws
            prev_ball_counts = initial_prev_draws.sum(axis=0)

        for offset, draw_index in enumerate(range(start_idx, end_idx)):
            if draw_index < 2:
                # Kỳ 0 và kỳ 1 chưa có cặp chuyển tiếp quá khứ nào nên dùng xác suất đều 6/45
                predicted_probs[offset] = UNIFORM_PROB
            else:
                current_transition_matrix = self._matrix_from_counts(
                    transition_counts, prev_ball_counts
                )
                prev_draw_vector = all_labels[draw_index - 1]
                predicted_probs[offset] = (
                    prev_draw_vector @ current_transition_matrix
                ) / float(K_DRAWN)

            # Cập nhật lịch sử SAU khi đã dự đoán kỳ hiện tại (chống rò rỉ dữ liệu)
            if draw_index >= 1:
                transition_counts += np.outer(all_labels[draw_index - 1], all_labels[draw_index])
                prev_ball_counts += all_labels[draw_index - 1]

        return self._validate_probs(predicted_probs)

    def predict_slice(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Dự đoán cho đoạn [start_idx, end_idx) theo chế độ đã cấu hình (static/expanding)."""
        if self.mode == "static":
            return self.predict_static(y_all, start_idx, end_idx)
        return self.predict_expanding(y_all, start_idx, end_idx)
