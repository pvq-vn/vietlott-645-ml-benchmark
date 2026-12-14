"""Mốc đối chứng ngẫu nhiên đều (Uniform Random Baseline) và mô phỏng Monte Carlo."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.models.base import BaseLotteryModel


class UniformRandomBaseline(BaseLotteryModel):
    """Mô hình chuẩn ngẫu nhiên đều: gán cùng xác suất p = 6/45 cho cả 45 quả bóng."""

    name = "Uniform Random Baseline"
    group = "Baseline"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def get_params(self) -> dict[str, Any]:
        return {"uniform_prob": UNIFORM_PROB, "seed": self.seed}

    def predict_proba(self, n_draws: int) -> np.ndarray:
        """Trả về ma trận (n_draws, 45) với mọi phần tử đều bằng 6/45."""
        return np.full((n_draws, N_NUMBERS), UNIFORM_PROB, dtype=np.float64)

    @staticmethod
    def run_monte_carlo(
        y_true: np.ndarray,
        n_trials: int = 1000,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Mô phỏng n_trials lượt chọn ngẫu nhiên 6 số độc lập trên tập nhãn y_true.

        Mục đích: đo độ dao động tự nhiên (độ lệch chuẩn và khoảng phân vị 5%–95%)
        khi đánh giá trên một tập hữu hạn (ví dụ 210 kỳ Test), giúp phân biệt giữa
        may mắn ngẫu nhiên và cải thiện thật sự.
        """
        true_labels = np.asarray(y_true, dtype=np.int8)
        n_draws, n_columns = true_labels.shape
        assert n_columns == N_NUMBERS

        random_generator = np.random.default_rng(seed)
        trial_avg_hits = np.empty(n_trials, dtype=np.float64)
        trial_hit_rate_ge_3 = np.empty(n_trials, dtype=np.float64)
        row_indices = np.arange(n_draws)[:, None]

        for trial_index in range(n_trials):
            # Sinh điểm ngẫu nhiên để chọn nhanh 6 bóng phân biệt trên mỗi kỳ
            random_scores = random_generator.random((n_draws, N_NUMBERS))
            chosen_top_6 = np.argpartition(-random_scores, K_DRAWN - 1, axis=1)[:, :K_DRAWN]
            hits_per_draw = true_labels[row_indices, chosen_top_6].sum(axis=1)

            trial_avg_hits[trial_index] = hits_per_draw.mean()
            trial_hit_rate_ge_3[trial_index] = (hits_per_draw >= 3).mean()

        return {
            "n_trials": int(n_trials),
            "n_draws": int(n_draws),
            "avg_hits_mean": float(trial_avg_hits.mean()),
            "avg_hits_std": float(trial_avg_hits.std(ddof=1)),
            "avg_hits_p05": float(np.quantile(trial_avg_hits, 0.05)),
            "avg_hits_p95": float(np.quantile(trial_avg_hits, 0.95)),
            "hit_rate_ge_3_mean_pct": float(trial_hit_rate_ge_3.mean() * 100.0),
            "hit_rate_ge_3_std_pct": float(trial_hit_rate_ge_3.std(ddof=1) * 100.0),
            "hit_rate_ge_3_p05_pct": float(np.quantile(trial_hit_rate_ge_3, 0.05) * 100.0),
            "hit_rate_ge_3_p95_pct": float(np.quantile(trial_hit_rate_ge_3, 0.95) * 100.0),
        }
