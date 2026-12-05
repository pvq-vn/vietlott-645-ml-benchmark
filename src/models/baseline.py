"""Uniform Random Baseline (analytical, seeded single-run, and Monte Carlo)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.models.base import BaseLotteryModel


class UniformRandomBaseline(BaseLotteryModel):
    """Uniform random predictor assigning constant probability p = 6/45 to every ball."""

    name = "Uniform Random Baseline"
    group = "Baseline"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def get_params(self) -> dict[str, Any]:
        return {"uniform_prob": UNIFORM_PROB, "seed": self.seed}

    def predict_proba(self, n_draws: int) -> np.ndarray:
        """Return constant (n_draws, 45) uniform probability matrix with entries 6/45."""
        return np.full((n_draws, N_NUMBERS), UNIFORM_PROB, dtype=np.float64)

    @staticmethod
    def run_monte_carlo(
        y_true: np.ndarray,
        n_trials: int = 1000,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Simulate `n_trials` independent Uniform Random Top-6 draws across `y_true`.

        Provides exact empirical expectation and sampling spread (std, 5th-95th pct)
        on a finite evaluation split of size N.
        """
        yt = np.asarray(y_true, dtype=np.int8)
        n_draws, n_cols = yt.shape
        assert n_cols == N_NUMBERS

        rng = np.random.default_rng(seed)
        trial_avg_hits = np.empty(n_trials, dtype=np.float64)
        trial_hr3 = np.empty(n_trials, dtype=np.float64)

        for t_idx in range(n_trials):
            # Vectorized random selection of K_DRAWN distinct indices per draw
            rand_scores = rng.random((n_draws, N_NUMBERS))
            top_k = np.argpartition(-rand_scores, K_DRAWN - 1, axis=1)[:, :K_DRAWN]
            hits = yt[np.arange(n_draws)[:, None], top_k].sum(axis=1)
            trial_avg_hits[t_idx] = hits.mean()
            trial_hr3[t_idx] = (hits >= 3).mean()

        return {
            "n_trials": int(n_trials),
            "n_draws": int(n_draws),
            "avg_hits_mean": float(trial_avg_hits.mean()),
            "avg_hits_std": float(trial_avg_hits.std(ddof=1)),
            "avg_hits_p05": float(np.quantile(trial_avg_hits, 0.05)),
            "avg_hits_p95": float(np.quantile(trial_avg_hits, 0.95)),
            "hit_rate_ge_3_mean_pct": float(trial_hr3.mean() * 100.0),
            "hit_rate_ge_3_std_pct": float(trial_hr3.std(ddof=1) * 100.0),
            "hit_rate_ge_3_p05_pct": float(np.quantile(trial_hr3, 0.05) * 100.0),
            "hit_rate_ge_3_p95_pct": float(np.quantile(trial_hr3, 0.95) * 100.0),
        }
