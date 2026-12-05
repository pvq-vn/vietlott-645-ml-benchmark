"""Unit tests for Phase 2 chronological split and exact evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import (
    K_DRAWN,
    N_NUMBERS,
    THEORETICAL_AVG_HITS_AT_6,
    THEORETICAL_HIT_RATE_GE_3,
    THEORETICAL_UNIFORM_LOG_LOSS,
    UNIFORM_PROB,
)
from src.evaluation.metrics import (
    compute_hits_per_draw,
    compute_log_loss,
    evaluate_predictions,
    select_top_k,
)
from src.evaluation.split import create_chronological_split


def test_chronological_split_disjoint_and_exhaustive() -> None:
    split = create_chronological_split(n_total=1399, train_ratio=0.75, val_ratio=0.10, test_ratio=0.15, min_history=100)
    assert split.train_start == 0
    assert split.train_end == split.val_start
    assert split.val_end == split.test_start
    assert split.test_end == 1399
    assert split.n_train + split.n_val + split.n_test == 1399
    assert split.train_ml_slice.start == 100
    assert split.train_ml_slice.stop == split.train_end


def test_theoretical_constants_exact() -> None:
    assert np.isclose(THEORETICAL_AVG_HITS_AT_6, 0.80, atol=1e-12)
    assert np.isclose(THEORETICAL_HIT_RATE_GE_3, 194130 / 8145060, atol=1e-12)
    expected_ll = -(UNIFORM_PROB * np.log(UNIFORM_PROB) + (1 - UNIFORM_PROB) * np.log(1 - UNIFORM_PROB))
    assert np.isclose(THEORETICAL_UNIFORM_LOG_LOSS, expected_ll, atol=1e-12)


def test_uniform_log_loss_invariant_across_valid_draws() -> None:
    rng = np.random.default_rng(7)
    y = np.zeros((50, N_NUMBERS), dtype=np.int8)
    for i in range(50):
        y[i, rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1
    p_uniform = np.full_like(y, UNIFORM_PROB, dtype=np.float64)
    ll = compute_log_loss(y, p_uniform)
    assert np.isclose(ll, THEORETICAL_UNIFORM_LOG_LOSS, atol=1e-12)


def test_perfect_predictions_yield_six_hits_and_near_zero_log_loss() -> None:
    y = np.zeros((10, N_NUMBERS), dtype=np.int8)
    for i in range(10):
        y[i, [0, 5, 10, 20, 30, 44]] = 1
    p = np.where(y == 1, 0.9999, 0.0001)
    metrics = evaluate_predictions(y, p, n_bootstrap=100, seed=42)
    assert metrics["avg_hits_at_6"] == 6.0
    assert metrics["hit_rate_ge_3"] == 1.0
    assert metrics["log_loss"] < 0.001


def test_tie_breaking_does_not_always_pick_first_six_balls() -> None:
    p_tied = np.full((30, N_NUMBERS), UNIFORM_PROB, dtype=np.float64)
    top_k = select_top_k(p_tied, k=K_DRAWN, seed=42)
    first_six = np.arange(6)
    all_same = all(np.array_equal(np.sort(row), first_six) for row in top_k)
    assert not all_same, "Tie-breaking appears biased toward indices 0..5!"


def test_hits_per_draw_exact_count() -> None:
    y = np.zeros((2, N_NUMBERS), dtype=np.int8)
    y[0, [0, 1, 2, 10, 20, 30]] = 1
    y[1, [5, 6, 7, 8, 9, 10]] = 1
    p = np.zeros((2, N_NUMBERS), dtype=np.float64)
    p[0, [0, 1, 2, 3, 4, 5]] = 0.9  # 3 hits: 0, 1, 2
    p[1, [0, 1, 2, 3, 4, 5]] = 0.9  # 1 hit: 5
    hits = compute_hits_per_draw(y, p, k=6, seed=42)
    assert list(hits) == [3, 1]
