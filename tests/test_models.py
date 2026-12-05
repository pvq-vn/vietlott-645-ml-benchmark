"""Unit tests for Phase 2 probabilistic and Phase 3 ML models invariants."""

from __future__ import annotations

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.features.builder import build_causal_features
from src.models.baseline import UniformRandomBaseline
from src.models.ml_models import (
    MultiLabelLightGBMModel,
    OneVsRestLogisticModel,
    OneVsRestRandomForestModel,
)
from src.models.probabilistic import FirstOrderMarkovModel, SmoothedFrequencyModel


def _make_draws(n_draws: int = 240, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for t in range(n_draws):
        y[t, rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1
    return y


def test_probabilistic_models_sum_to_six_and_converge_to_uniform() -> None:
    y = _make_draws(200, seed=11)
    y_train = y[:150]

    for alpha in [0.0, 1.0, 10.0, 1e6]:
        freq = SmoothedFrequencyModel(alpha=alpha, mode="static").fit(y_train)
        p = freq.predict_static(10)
        assert p.shape == (10, N_NUMBERS)
        np.testing.assert_allclose(p.sum(axis=1), 6.0, atol=1e-9)
        if alpha == 1e6:
            np.testing.assert_allclose(p, UNIFORM_PROB, atol=1e-4)

    for alpha in [1.0, 25.0, 1e6]:
        mk = FirstOrderMarkovModel(alpha=alpha, mode="static").fit(y_train)
        p = mk.predict_static(y, 150, 165)
        assert p.shape == (15, N_NUMBERS)
        np.testing.assert_allclose(p.sum(axis=1), 6.0, atol=1e-9)
        if alpha == 1e6:
            np.testing.assert_allclose(p, UNIFORM_PROB, atol=1e-4)


def test_uniform_baseline_monte_carlo_near_theory() -> None:
    y = _make_draws(200, seed=99)
    mc = UniformRandomBaseline.run_monte_carlo(y, n_trials=400, seed=42)
    assert 0.72 <= mc["avg_hits_mean"] <= 0.88
    assert 1.0 <= mc["hit_rate_ge_3_mean_pct"] <= 4.0


def test_ml_models_fit_and_predict_valid_probabilities() -> None:
    y = _make_draws(260, seed=21)
    feat = build_causal_features(y, rolling_windows=(10, 30, 50, 100), min_history=100)
    X_tr, y_tr = feat.X[100:220], y[100:220]
    X_te = feat.X[220:260]

    lr = OneVsRestLogisticModel(C=0.01, max_iter=500, seed=42, n_jobs=1).fit(X_tr, y_tr)
    p_lr = lr.predict_proba(X_te)
    assert p_lr.shape == (40, N_NUMBERS)
    assert np.all((p_lr > 0.0) & (p_lr < 1.0))

    rf = OneVsRestRandomForestModel(
        n_estimators=20, max_depth=3, min_samples_leaf=10, seed=42, n_jobs=1
    ).fit(X_tr, y_tr)
    p_rf = rf.predict_proba(X_te)
    assert p_rf.shape == (40, N_NUMBERS)
    assert np.all((p_rf > 0.0) & (p_rf < 1.0))

    lgb = MultiLabelLightGBMModel(
        n_estimators=20, learning_rate=0.05, num_leaves=4, max_depth=2,
        min_child_samples=15, reg_lambda=10.0, seed=42, n_jobs=1
    ).fit(X_tr, y_tr)
    p_lgb = lgb.predict_proba(X_te)
    assert p_lgb.shape == (40, N_NUMBERS)
    assert np.all((p_lgb > 0.0) & (p_lgb < 1.0))
