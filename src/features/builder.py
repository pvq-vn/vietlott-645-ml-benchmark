"""Strictly causal (1..t-1) feature engineering module for Vietlott Mega 6/45.

Feature sets implemented per project specification (Section 3.1):
1. Rolling Frequency (Tần suất trượt): appearance rate of each ball (01..45) over the
   most recent 10, 30, 50, and 100 draws strictly preceding draw t (4 x 45 = 180 features).
2. Recency / Gap (Độ trễ xuất hiện): number of consecutive draws up to draw t-1 since
   each ball (01..45) last appeared (45 features).
3. Previous Draw Aggregates (Đặc trưng tổng hợp kỳ liền trước, t-1):
   - prev_sum: sum of the 6 winning numbers in draw t-1
   - prev_even_ratio: proportion of even numbers in draw t-1
   - prev_low_ratio: proportion of low numbers (01..22) in draw t-1
   (3 features).

Total = 228 strictly causal numerical features.
Rows with index t < min_history (default 100) are filled with NaN to prevent accidental
usage of incomplete rolling windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import K_DRAWN, N_NUMBERS
from src.evaluation.split import ChronologicalSplit


@dataclass(frozen=True)
class FeatureDataset:
    """Container holding the causal feature matrix and metadata."""

    X: np.ndarray  # shape: (T, n_features), NaN for rows < min_history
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
        """Slice (X, y) into aligned (Train, Val, Test) partitions with zero-NaN assertions."""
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

        for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError(f"{name} contains NaN or Inf values!")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_causal_features(
    y_all: np.ndarray,
    rolling_windows: Sequence[int] = (10, 30, 50, 100),
    min_history: int | None = None,
    low_max_number: int = 22,
) -> FeatureDataset:
    """Build strictly causal features where row t ONLY depends on draws [0, t - 1].

    Args:
        y_all: Binary label matrix of shape (T, 45), sorted chronologically ascending.
        rolling_windows: Historical window sizes for per-ball rolling appearance rates.
        min_history: Minimum prior draws required (defaults to max(rolling_windows)).
        low_max_number: Upper bound (inclusive) defining the "low" ball group (01..22).

    Returns:
        FeatureDataset with full (T, n_features) array (rows < min_history are NaN).
    """
    ya = np.asarray(y_all, dtype=np.float64)
    if ya.ndim != 2 or ya.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected y_all shape (T, {N_NUMBERS}), got {ya.shape}")

    n_draws = ya.shape[0]
    windows = tuple(int(w) for w in rolling_windows)
    if any(w <= 0 for w in windows):
        raise ValueError(f"All rolling windows must be > 0, got {windows}")
    req_history = int(min_history) if min_history is not None else max(windows)
    if req_history < max(windows):
        raise ValueError(
            f"min_history ({req_history}) must be >= max(rolling_windows) ({max(windows)})"
        )
    if n_draws <= req_history:
        raise ValueError(f"Not enough draws ({n_draws}) for min_history={req_history}")

    # Precompute prefix sums: prefix[t] = sum(ya[:t]) -> strictly draws 0..t-1
    prefix = np.zeros((n_draws + 1, N_NUMBERS), dtype=np.float64)
    prefix[1:] = np.cumsum(ya, axis=0)

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    feature_groups: dict[str, list[int]] = {}
    col_cursor = 0

    # 1. Rolling frequencies over each window W (strictly [t - W, t - 1])
    for w in windows:
        block = np.full((n_draws, N_NUMBERS), np.nan, dtype=np.float64)
        t_idx = np.arange(req_history, n_draws)
        block[t_idx] = (prefix[t_idx] - prefix[t_idx - w]) / float(w)
        blocks.append(block)

        group_name = f"rolling_freq_{w}"
        feature_groups[group_name] = list(range(col_cursor, col_cursor + N_NUMBERS))
        feature_names.extend([f"roll_freq_w{w}_b{b:02d}" for b in range(1, N_NUMBERS + 1)])
        col_cursor += N_NUMBERS

    # 2. Recency / Gap: consecutive absent draws up to draw t - 1
    # Before observing draw t, record gap; afterwards update gap using y_all[t].
    recency = np.full((n_draws, N_NUMBERS), np.nan, dtype=np.float64)
    current_gap = np.zeros(N_NUMBERS, dtype=np.float64)
    for t in range(n_draws):
        if t >= req_history:
            recency[t] = current_gap
        # Update strictly AFTER recording features for draw t
        appeared = ya[t] > 0.5
        current_gap = np.where(appeared, 0.0, current_gap + 1.0)

    blocks.append(recency)
    feature_groups["recency_gap"] = list(range(col_cursor, col_cursor + N_NUMBERS))
    feature_names.extend([f"recency_gap_b{b:02d}" for b in range(1, N_NUMBERS + 1)])
    col_cursor += N_NUMBERS

    # 3. Previous draw (t - 1) aggregate features
    ball_values = np.arange(1, N_NUMBERS + 1, dtype=np.float64)
    even_mask = (ball_values % 2 == 0).astype(np.float64)
    low_mask = (ball_values <= float(low_max_number)).astype(np.float64)

    prev_agg = np.full((n_draws, 3), np.nan, dtype=np.float64)
    y_prev = ya[req_history - 1 : n_draws - 1]  # strictly t - 1 for each t in [req_history, n_draws)
    prev_agg[req_history:, 0] = y_prev @ ball_values  # prev_sum
    prev_agg[req_history:, 1] = (y_prev @ even_mask) / float(K_DRAWN)  # prev_even_ratio
    prev_agg[req_history:, 2] = (y_prev @ low_mask) / float(K_DRAWN)  # prev_low_ratio

    blocks.append(prev_agg)
    feature_groups["prev_draw_agg"] = [col_cursor, col_cursor + 1, col_cursor + 2]
    feature_names.extend(["prev_sum", "prev_even_ratio", "prev_low_ratio"])
    col_cursor += 3

    X = np.hstack(blocks)
    assert X.shape == (n_draws, len(feature_names))
    return FeatureDataset(
        X=X,
        feature_names=feature_names,
        feature_groups=feature_groups,
        rolling_windows=windows,
        min_history=req_history,
        low_max_number=low_max_number,
    )
