"""Các phương pháp Kết hợp mô hình (Ensemble Learning) cho Giai đoạn 4:
1. Soft Voting trọng số đều (Equal-Weight Soft Voting)
2. Soft Voting tối ưu trọng số không âm trên tập Validation (SLSQP đa điểm khởi tạo)
3. Stacking cấp quả bóng trên tập Validation (BallLevelStackingModel) với 2 không gian:
   - Không gian xác suất (probability)
   - Không gian log-odds (logit)

Nguyên tắc chống rò rỉ dữ liệu & chống quá khớp ở tầng Ensemble:
- Tuyệt đối không dùng tập Train để học trọng số hay huấn luyện meta-learner (vì các
  mô hình ML/DL có độ lỗi Train thấp ảo do quá khớp sẽ làm lệch trọng số).
- Toàn bộ việc học trọng số Soft Voting, chọn C bằng TimeSeriesSplit và huấn luyện
  meta-learner Stacking đều diễn ra hoàn toàn trên tập Validation (140 kỳ = 6.300 mẫu).
- Tập Test (210 kỳ) chỉ dùng để đánh giá cuối cùng đúng một lần.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import N_NUMBERS
from src.evaluation.metrics import compute_log_loss


def compute_weighted_average_probs(
    prob_matrices: list[np.ndarray],
    weights: np.ndarray | list[float],
) -> np.ndarray:
    """Tính trung bình có trọng số các ma trận xác suất đầu vào (mỗi ma trận kích thước N x 45)."""
    if not prob_matrices:
        raise ValueError("prob_matrices must not be empty.")

    weight_vector = np.asarray(weights, dtype=np.float64)
    if len(weight_vector) != len(prob_matrices):
        raise ValueError(
            f"Number of weights ({len(weight_vector)}) != number of models ({len(prob_matrices)})."
        )
    if np.any(weight_vector < -1e-9):
        raise ValueError(f"Soft voting weights must be non-negative, got {weight_vector}")
    if not np.isclose(weight_vector.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Soft voting weights must sum to 1.0, got {weight_vector.sum()}")

    combined_probs = np.zeros_like(prob_matrices[0], dtype=np.float64)
    for model_weight, prob_matrix in zip(weight_vector, prob_matrices):
        combined_probs += float(model_weight) * np.asarray(prob_matrix, dtype=np.float64)

    return np.clip(combined_probs, 1e-12, 1.0 - 1e-12)


def optimize_soft_voting_weights(
    val_prob_matrices: list[np.ndarray],
    y_val: np.ndarray,
    n_restarts: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Tối ưu vector trọng số không âm (tổng bằng 1) để cực tiểu hóa Validation Log Loss.

    Sử dụng thuật toán SLSQP kết hợp nhiều điểm khởi tạo (trọng số đều, các đỉnh đơn thức
    và điểm ngẫu nhiên Dirichlet) để tránh mắc kẹt tại cực tiểu địa phương.
    """
    n_models = len(val_prob_matrices)
    if n_models == 0:
        raise ValueError("val_prob_matrices must not be empty.")
    if n_models == 1:
        single_weight = np.array([1.0], dtype=np.float64)
        return single_weight, compute_log_loss(y_val, val_prob_matrices[0])

    # Xếp chồng các ma trận Val thành mảng 3 chiều (M, N_val, 45) để nhân nhanh
    stacked_val_probs = np.stack(
        [np.asarray(matrix, dtype=np.float64) for matrix in val_prob_matrices], axis=0
    )
    true_val_labels = np.asarray(y_val, dtype=np.float64)

    def objective_val_log_loss(weights: np.ndarray) -> float:
        blended = np.tensordot(weights, stacked_val_probs, axes=(0, 0))
        safe_probs = np.clip(blended, 1e-15, 1.0 - 1e-15)
        element_losses = -(
            true_val_labels * np.log(safe_probs)
            + (1.0 - true_val_labels) * np.log(1.0 - safe_probs)
        )
        return float(np.mean(element_losses))

    # Tạo danh sách nhiều điểm khởi tạo đa dạng trên đơn thức xác suất (simplex)
    initial_guesses: list[np.ndarray] = [np.full(n_models, 1.0 / n_models, dtype=np.float64)]

    # Thêm các điểm gần từng đỉnh (mỗi mô hình được ưu tiên 0.85, phần còn lại chia đều)
    for model_index in range(n_models):
        vertex_guess = np.full(n_models, 0.15 / (n_models - 1), dtype=np.float64)
        vertex_guess[model_index] = 0.85
        initial_guesses.append(vertex_guess)

    random_generator = np.random.default_rng(seed)
    remaining_restarts = max(0, n_restarts - len(initial_guesses))
    for _ in range(remaining_restarts):
        dirichlet_guess = random_generator.dirichlet(np.ones(n_models, dtype=np.float64))
        initial_guesses.append(dirichlet_guess)

    bounds = [(0.0, 1.0) for _ in range(n_models)]
    sum_to_one_constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    best_weights = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    best_loss = objective_val_log_loss(best_weights)

    for start_weights in initial_guesses:
        optimization_result = minimize(
            fun=objective_val_log_loss,
            x0=start_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=sum_to_one_constraint,
            options={"ftol": 1e-12, "maxiter": 300},
        )
        candidate_weights = np.clip(optimization_result.x, 0.0, 1.0)
        weight_sum = float(candidate_weights.sum())
        if weight_sum > 0.0:
            candidate_weights = candidate_weights / weight_sum
            candidate_loss = objective_val_log_loss(candidate_weights)
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_weights = candidate_weights

    # Kiểm tra thêm từng đỉnh thuần (trọng số 1.0 cho duy nhất 1 mô hình) phòng trường hợp nghiệm nằm đúng biên
    for model_index in range(n_models):
        pure_vertex = np.zeros(n_models, dtype=np.float64)
        pure_vertex[model_index] = 1.0
        vertex_loss = objective_val_log_loss(pure_vertex)
        if vertex_loss < best_loss:
            best_loss = vertex_loss
            best_weights = pure_vertex

    return best_weights, float(best_loss)


def transform_meta_features(
    prob_matrices: list[np.ndarray],
    space: Literal["probability", "logit"] = "probability",
    clip_eps: float = 1e-6,
) -> np.ndarray:
    """Biến đổi danh sách M ma trận dự đoán (N, 45) thành bảng meta-feature phẳng (N * 45, M).

    - space="probability": giữ nguyên giá trị xác suất p_m.
    - space="logit": chuyển sang không gian log-odds ln(p_m / (1 - p_m)) để tuyến tính hóa
      trước khi đưa vào meta-learner Logistic Regression.
    """
    if space not in ("probability", "logit"):
        raise ValueError(f"space must be 'probability' or 'logit', got {space}")

    # Xếp thành mảng (N, 45, M)
    stacked = np.stack(
        [np.asarray(matrix, dtype=np.float64) for matrix in prob_matrices], axis=-1
    )
    clipped = np.clip(stacked, clip_eps, 1.0 - clip_eps)

    if space == "logit":
        transformed = np.log(clipped / (1.0 - clipped))
    else:
        transformed = clipped

    n_draws, n_balls, n_models = transformed.shape
    assert n_balls == N_NUMBERS
    return transformed.reshape(n_draws * n_balls, n_models)


class BallLevelStackingModel:
    """Meta-learner Stacking (Logistic Regression phạt L2) học ở cấp từng quả bóng trên tập Val.

    Cách hoạt động:
    - Với 140 kỳ Validation x 45 bóng = 6.300 mẫu sạch (hoàn toàn ngoài mẫu Train) và chỉ có M
      đặc trưng đầu vào (tương ứng M mô hình nền), tỷ lệ mẫu/đặc trưng rất cao giúp tránh quá khớp.
    - Tham số điều chuẩn C được chọn bằng TimeSeriesSplit ngay trên 140 kỳ Validation (chia fold
      theo kỳ quay để không bao giờ tách 45 bóng của cùng 1 kỳ sang hai fold khác nhau).
    """

    def __init__(
        self,
        space: Literal["probability", "logit"] = "probability",
        c_grid: list[float] | None = None,
        n_cv_splits: int = 5,
        seed: int = 42,
    ) -> None:
        if space not in ("probability", "logit"):
            raise ValueError(f"space must be 'probability' or 'logit', got {space}")

        self.space = space
        self.c_grid = c_grid if c_grid is not None else [1e-4, 1e-3, 1e-2, 0.1, 1.0]
        self.n_cv_splits = int(n_cv_splits)
        self.seed = int(seed)

        self.best_C_: float | None = None
        self.cv_log_: list[dict[str, float]] = []
        self.pipeline_: Pipeline | None = None
        self.n_models_: int = 0

    def _build_pipeline(self, c_value: float) -> Pipeline:
        """Tạo pipeline gồm StandardScaler + LogisticRegression (phạt L2)."""
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "meta_lr",
                    LogisticRegression(
                        C=float(c_value),
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        val_prob_matrices: list[np.ndarray],
        y_val: np.ndarray,
    ) -> "BallLevelStackingModel":
        """Chọn C bằng TimeSeriesSplit trên tập Validation rồi huấn luyện meta-learner trên toàn Val."""
        self.n_models_ = len(val_prob_matrices)
        y_val_array = np.asarray(y_val, dtype=np.int8)
        n_val_draws = y_val_array.shape[0]

        # Chuẩn bị mảng 3 chiều (N_val, 45, M) trước khi cắt fold theo chỉ số kỳ quay
        flat_features = transform_meta_features(val_prob_matrices, space=self.space)
        meta_3d = flat_features.reshape(n_val_draws, N_NUMBERS, self.n_models_)

        splitter = TimeSeriesSplit(n_splits=self.n_cv_splits)
        self.cv_log_ = []
        best_c = self.c_grid[0]
        best_cv_log_loss = float("inf")

        for c_value in self.c_grid:
            fold_losses: list[float] = []
            for fold_train_draws, fold_val_draws in splitter.split(np.arange(n_val_draws)):
                X_fold_train = meta_3d[fold_train_draws].reshape(-1, self.n_models_)
                y_fold_train = y_val_array[fold_train_draws].reshape(-1)
                X_fold_val = meta_3d[fold_val_draws].reshape(-1, self.n_models_)
                y_fold_val_2d = y_val_array[fold_val_draws]

                fold_pipeline = self._build_pipeline(c_value)
                fold_pipeline.fit(X_fold_train, y_fold_train)
                fold_probs_2d = fold_pipeline.predict_proba(X_fold_val)[:, 1].reshape(
                    len(fold_val_draws), N_NUMBERS
                )
                fold_losses.append(compute_log_loss(y_fold_val_2d, fold_probs_2d))

            mean_cv_loss = float(np.mean(fold_losses))
            self.cv_log_.append({"C": float(c_value), "cv_val_log_loss": mean_cv_loss})
            if mean_cv_loss < best_cv_log_loss:
                best_cv_log_loss = mean_cv_loss
                best_c = float(c_value)

        # Huấn luyện meta-learner cuối cùng trên toàn bộ 6.300 mẫu của tập Validation với best_c
        self.best_C_ = float(best_c)
        self.pipeline_ = self._build_pipeline(self.best_C_)
        self.pipeline_.fit(flat_features, y_val_array.reshape(-1))
        return self

    def predict_proba(self, prob_matrices: list[np.ndarray]) -> np.ndarray:
        """Dự đoán ma trận xác suất (N, 45) từ danh sách dự đoán của M mô hình nền."""
        if self.pipeline_ is None:
            raise RuntimeError("Stacking model must be fitted before predict_proba.")
        if len(prob_matrices) != self.n_models_:
            raise ValueError(
                f"Expected {self.n_models_} base model matrices, got {len(prob_matrices)}."
            )

        n_draws = prob_matrices[0].shape[0]
        flat_features = transform_meta_features(prob_matrices, space=self.space)
        flat_probs = self.pipeline_.predict_proba(flat_features)[:, 1]
        probs_2d = flat_probs.reshape(n_draws, N_NUMBERS)
        return np.clip(probs_2d, 1e-12, 1.0 - 1e-12)

    def get_meta_coefficients(self, model_names: list[str]) -> dict[str, Any]:
        """Trích xuất hệ số chuẩn hóa (standardized coefficients) và intercept của meta-learner."""
        if self.pipeline_ is None:
            raise RuntimeError("Stacking model must be fitted first.")
        meta_lr: LogisticRegression = self.pipeline_.named_steps["meta_lr"]
        coefficients = meta_lr.coef_.ravel()

        coef_map: dict[str, float] = {}
        for name, coef_value in zip(model_names, coefficients):
            coef_map[name] = float(coef_value)

        return {
            "space": self.space,
            "best_C": self.best_C_,
            "intercept": float(meta_lr.intercept_[0]),
            "standardized_coefficients": coef_map,
            "cv_log": self.cv_log_,
        }


def compute_prediction_correlation_matrix(
    model_names: list[str],
    prob_matrices: list[np.ndarray],
) -> np.ndarray:
    """Tính ma trận tương quan Pearson (M x M) giữa các vector xác suất đã trải phẳng của M mô hình."""
    flattened_columns: list[np.ndarray] = []
    for prob_matrix in prob_matrices:
        flattened_columns.append(np.asarray(prob_matrix, dtype=np.float64).ravel())

    stacked_columns = np.vstack(flattened_columns)  # Kích thước (M, N * 45)
    correlation_matrix = np.corrcoef(stacked_columns)
    assert correlation_matrix.shape == (len(model_names), len(model_names))
    return correlation_matrix
