"""Probabilistic models for Mega 6/45:
1. Smoothed Historical Frequency (Dirichlet / prior-centered Beta smoothing)
2. First-Order Markov Chain (45 x 45 smoothed transition probability matrix)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.models.base import BaseLotteryModel

PRIOR_RATIO: float = N_NUMBERS / K_DRAWN  # 45 / 6 = 7.5


class SmoothedFrequencyModel(BaseLotteryModel):
    """Historical frequency estimator with Dirichlet/Laplace smoothing.

    Formula for ball i given count c_i in N prior draws:
        p_i = (c_i + alpha) / (N + (45/6) * alpha) = (c_i + alpha) / (N + 7.5 * alpha)

    Properties:
    - Sum_i p_i = (6N + 45*alpha) / (N + 7.5*alpha) = 6 exactly for all alpha >= 0.
    - alpha = 0 recovers raw MLE empirical frequency c_i / N.
    - alpha -> inf shrinks cleanly to the theoretical uniform prior 6 / 45.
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
        """Fit frequency statistics on the training label matrix."""
        yt = np.asarray(y_train, dtype=np.float64)
        self.n_train_ = yt.shape[0]
        self.train_counts_ = yt.sum(axis=0)
        denom = self.n_train_ + PRIOR_RATIO * self.alpha
        probs = (self.train_counts_ + self.alpha) / denom
        self.fitted_probs_ = self._validate_probs(probs)
        return self

    def predict_static(self, n_draws: int) -> np.ndarray:
        """Broadcast Train-fitted frequency vector across `n_draws`."""
        if self.fitted_probs_ is None:
            raise RuntimeError("Model must be fitted before predict_static.")
        return np.tile(self.fitted_probs_, (n_draws, 1))

    def predict_expanding(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Strictly causal expanding-window prediction for draws [start_idx, end_idx).

        For each draw t in [start_idx, end_idx), probability is estimated solely from
        cumulative counts in draws [0, t - 1] (zero future leakage).
        """
        ya = np.asarray(y_all, dtype=np.float64)
        n_out = end_idx - start_idx
        if n_out <= 0:
            raise ValueError("end_idx must be > start_idx")

        # Prefix sums: prefix[t] = sum(y_all[:t]) -> strictly draws 0..t-1
        prefix = np.zeros((ya.shape[0] + 1, N_NUMBERS), dtype=np.float64)
        prefix[1:] = np.cumsum(ya, axis=0)

        t_indices = np.arange(start_idx, end_idx)
        counts_before_t = prefix[t_indices]  # shape: (n_out, 45)
        n_before_t = t_indices[:, None].astype(np.float64)

        probs = np.empty((n_out, N_NUMBERS), dtype=np.float64)
        zero_hist = t_indices == 0
        if np.any(zero_hist):
            probs[zero_hist] = UNIFORM_PROB
        nonzero = ~zero_hist
        if np.any(nonzero):
            denom = n_before_t[nonzero] + PRIOR_RATIO * self.alpha
            probs[nonzero] = (counts_before_t[nonzero] + self.alpha) / denom

        return self._validate_probs(probs)

    def predict_slice(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Predict for slice [start_idx, end_idx) according to configured mode."""
        if self.mode == "static":
            return self.predict_static(end_idx - start_idx)
        return self.predict_expanding(y_all, start_idx, end_idx)


class FirstOrderMarkovModel(BaseLotteryModel):
    """First-order Markov Chain over 45 balls via 45 x 45 smoothed transition matrix.

    Transition probability from ball i in draw t-1 to ball j in draw t:
        M[i, j] = (C[i, j] + alpha) / (n_i + 7.5 * alpha)
    where C[i, j] = count(i in S_{tau-1} and j in S_tau), n_i = count(i in S_{tau-1}).
    Each row sums strictly to 6.

    Given previous draw binary vector y_{t-1} (6 active balls), predicted probability for draw t:
        p_t = (1 / 6) * (y_{t-1} @ M)
    which satisfies sum_j p_{t, j} = 6 and converges to uniform 6/45 as alpha -> inf.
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

    def _matrix_from_counts(self, coocc: np.ndarray, prev_counts: np.ndarray) -> np.ndarray:
        denom = prev_counts[:, None] + PRIOR_RATIO * self.alpha
        # Safe fallback to uniform if a ball never appeared and alpha == 0
        mat = np.where(denom > 0, (coocc + self.alpha) / np.where(denom > 0, denom, 1.0), UNIFORM_PROB)
        return mat

    def fit(self, y_train: np.ndarray) -> "FirstOrderMarkovModel":
        """Estimate 45 x 45 transition matrix from consecutive training draw pairs."""
        yt = np.asarray(y_train, dtype=np.float64)
        if yt.shape[0] < 2:
            raise ValueError("Need at least 2 draws to fit 1st-order Markov Chain.")
        y_prev = yt[:-1]
        y_next = yt[1:]
        self.cooccurrence_ = y_prev.T @ y_next  # (45, 45)
        self.prev_counts_ = y_prev.sum(axis=0)  # (45,)
        self.transition_matrix_ = self._matrix_from_counts(self.cooccurrence_, self.prev_counts_)
        return self

    def predict_static(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Predict draws [start_idx, end_idx) using Train-fitted transition matrix and y_{t-1}."""
        if self.transition_matrix_ is None:
            raise RuntimeError("Model must be fitted before predict_static.")
        ya = np.asarray(y_all, dtype=np.float64)
        n_out = end_idx - start_idx
        probs = np.empty((n_out, N_NUMBERS), dtype=np.float64)

        for offset, t in enumerate(range(start_idx, end_idx)):
            if t == 0:
                probs[offset] = UNIFORM_PROB
            else:
                probs[offset] = (ya[t - 1] @ self.transition_matrix_) / float(K_DRAWN)

        return self._validate_probs(probs)

    def predict_expanding(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Strictly causal expanding-window Markov prediction for draws [start_idx, end_idx).

        When predicting draw t, transition counts ONLY include pairs (tau-1 -> tau) for tau <= t-1.
        """
        ya = np.asarray(y_all, dtype=np.float64)
        n_out = end_idx - start_idx
        probs = np.empty((n_out, N_NUMBERS), dtype=np.float64)

        # Initialize counts with all pairs strictly before start_idx: (0->1) ... (start_idx-2 -> start_idx-1)
        coocc = np.zeros((N_NUMBERS, N_NUMBERS), dtype=np.float64)
        prev_counts = np.zeros(N_NUMBERS, dtype=np.float64)
        if start_idx >= 2:
            y_prev_init = ya[: start_idx - 1]
            y_next_init = ya[1:start_idx]
            coocc = y_prev_init.T @ y_next_init
            prev_counts = y_prev_init.sum(axis=0)

        for offset, t in enumerate(range(start_idx, end_idx)):
            if t == 0:
                probs[offset] = UNIFORM_PROB
            elif t == 1:
                probs[offset] = UNIFORM_PROB
            else:
                mat = self._matrix_from_counts(coocc, prev_counts)
                probs[offset] = (ya[t - 1] @ mat) / float(K_DRAWN)

            # After predicting draw t, reveal draw t to update counts for draw t+1
            if t >= 1:
                coocc += np.outer(ya[t - 1], ya[t])
                prev_counts += ya[t - 1]

        return self._validate_probs(probs)

    def predict_slice(self, y_all: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Predict for slice [start_idx, end_idx) according to configured mode."""
        if self.mode == "static":
            return self.predict_static(y_all, start_idx, end_idx)
        return self.predict_expanding(y_all, start_idx, end_idx)
