"""CRITICAL anti-data-leakage tests for Phase 2 probabilistic models and Phase 3 feature builder.

Verifies mathematically and empirically that perturbing draw t or any future draw > t
produces BIT-IDENTICAL features and predictions for draw t.
"""

from __future__ import annotations

import numpy as np

from src.config import K_DRAWN, N_NUMBERS
from src.features.builder import build_causal_features
from src.models.probabilistic import FirstOrderMarkovModel, SmoothedFrequencyModel


def _synthetic_draws(n_draws: int = 250, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for t in range(n_draws):
        y[t, rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1
    return y


def test_feature_builder_has_zero_future_leakage() -> None:
    """Mutating draws [t_probe, end) MUST NOT change feature row t_probe at all."""
    y_orig = _synthetic_draws(n_draws=220, seed=123)
    feat_orig = build_causal_features(y_orig, rolling_windows=(10, 30, 50, 100), min_history=100)

    t_probe = 150
    y_perturbed = y_orig.copy()
    # Completely overwrite draw t_probe and all subsequent draws with different valid combinations
    for t in range(t_probe, len(y_perturbed)):
        y_perturbed[t] = 0
        y_perturbed[t, [0, 1, 2, 3, 4, 5]] = 1

    feat_perturbed = build_causal_features(y_perturbed, rolling_windows=(10, 30, 50, 100), min_history=100)

    # All rows <= t_probe (from min_history up to and including t_probe) MUST be bit-identical
    np.testing.assert_array_equal(
        feat_orig.X[100 : t_probe + 1],
        feat_perturbed.X[100 : t_probe + 1],
    )

    # Sanity check: row t_probe + 1 SHOULD differ since it legitimately observes draw t_probe
    assert not np.array_equal(feat_orig.X[t_probe + 1], feat_perturbed.X[t_probe + 1])


def test_feature_values_match_manual_calculation() -> None:
    """Verify exact numerical correctness of rolling freq, recency gap, and prev-draw aggregates."""
    y = _synthetic_draws(n_draws=130, seed=99)
    feat = build_causal_features(y, rolling_windows=(10, 30, 50, 100), min_history=100)
    t = 115

    # Check rolling window 10
    w10_cols = feat.feature_groups["rolling_freq_10"]
    expected_w10 = y[t - 10 : t].mean(axis=0)
    np.testing.assert_allclose(feat.X[t, w10_cols], expected_w10, atol=1e-12)

    # Check rolling window 100
    w100_cols = feat.feature_groups["rolling_freq_100"]
    expected_w100 = y[t - 100 : t].mean(axis=0)
    np.testing.assert_allclose(feat.X[t, w100_cols], expected_w100, atol=1e-12)

    # Check recency gap manually for every ball
    rec_cols = feat.feature_groups["recency_gap"]
    for b in range(N_NUMBERS):
        prior_hits = np.where(y[:t, b] == 1)[0]
        expected_gap = float((t - 1) - prior_hits[-1]) if len(prior_hits) > 0 else float(t)
        assert feat.X[t, rec_cols[b]] == expected_gap

    # Check previous draw (t - 1) aggregates manually
    agg_cols = feat.feature_groups["prev_draw_agg"]
    prev_balls = np.where(y[t - 1] == 1)[0] + 1
    assert np.isclose(feat.X[t, agg_cols[0]], float(prev_balls.sum()))
    assert np.isclose(feat.X[t, agg_cols[1]], float(np.sum(prev_balls % 2 == 0) / 6.0))
    assert np.isclose(feat.X[t, agg_cols[2]], float(np.sum(prev_balls <= 22) / 6.0))


def test_burn_in_rows_are_nan() -> None:
    y = _synthetic_draws(n_draws=150, seed=7)
    feat = build_causal_features(y, rolling_windows=(10, 30, 50, 100), min_history=100)
    assert np.isnan(feat.X[:100]).all()
    assert not np.isnan(feat.X[100:]).any()


def test_expanding_probabilistic_models_zero_future_leakage() -> None:
    """Mutating draws [t_probe, end) MUST NOT change expanding predictions at t_probe."""
    y_orig = _synthetic_draws(n_draws=180, seed=55)
    t_probe = 130
    y_pert = y_orig.copy()
    for t in range(t_probe, len(y_pert)):
        y_pert[t] = 0
        y_pert[t, [39, 40, 41, 42, 43, 44]] = 1

    freq = SmoothedFrequencyModel(alpha=10.0, mode="expanding")
    p_f_orig = freq.predict_expanding(y_orig, 100, t_probe + 1)
    p_f_pert = freq.predict_expanding(y_pert, 100, t_probe + 1)
    np.testing.assert_array_equal(p_f_orig, p_f_pert)

    mk = FirstOrderMarkovModel(alpha=25.0, mode="expanding")
    p_m_orig = mk.predict_expanding(y_orig, 100, t_probe + 1)
    p_m_pert = mk.predict_expanding(y_pert, 100, t_probe + 1)
    np.testing.assert_array_equal(p_m_orig, p_m_pert)
