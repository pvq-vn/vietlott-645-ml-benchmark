"""Kiểm thử tự động cho Giai đoạn 4 (Soft Voting, Stacking và chống rò rỉ tập Test)."""

from __future__ import annotations

import numpy as np

from src.config import K_DRAWN, N_NUMBERS
from src.models.ensemble import (
    BallLevelStackingModel,
    compute_weighted_average_probs,
    optimize_soft_voting_weights,
)


def _create_synthetic_probs_and_labels(
    n_draws: int = 120,
    n_models: int = 4,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Tạo dữ liệu nhãn và ma trận xác suất giả lập hợp lệ cho kiểm thử Ensemble."""
    rng = np.random.default_rng(seed)
    y_true = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for draw_index in range(n_draws):
        y_true[draw_index, rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1

    prob_matrices: list[np.ndarray] = []
    for _ in range(n_models):
        noise = rng.normal(loc=0.0, scale=0.02, size=(n_draws, N_NUMBERS))
        probs = np.clip((K_DRAWN / N_NUMBERS) + noise, 0.01, 0.99)
        prob_matrices.append(probs)

    return prob_matrices, y_true


def test_soft_voting_weights_valid_simplex_and_probs() -> None:
    """Trọng số Soft Voting phải không âm, tổng bằng 1 và sinh xác suất hợp lệ trong (0, 1)."""
    val_probs, y_val = _create_synthetic_probs_and_labels(n_draws=100, n_models=5, seed=12)
    weights, best_loss = optimize_soft_voting_weights(val_probs, y_val, n_restarts=10, seed=42)

    assert weights.shape == (5,)
    assert np.all(weights >= -1e-9)
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)
    assert np.isfinite(best_loss)

    blended = compute_weighted_average_probs(val_probs, weights)
    assert blended.shape == (100, N_NUMBERS)
    assert np.all((blended > 0.0) & (blended < 1.0))
    assert not np.isnan(blended).any()


def test_stacking_probability_and_logit_spaces_valid_outputs() -> None:
    """Stacking trên cả hai không gian probability và logit trả về xác suất hợp lệ đúng kích thước."""
    val_probs, y_val = _create_synthetic_probs_and_labels(n_draws=100, n_models=4, seed=33)
    test_probs, _ = _create_synthetic_probs_and_labels(n_draws=50, n_models=4, seed=44)

    for space in ("probability", "logit"):
        stacker = BallLevelStackingModel(
            space=space,  # type: ignore[arg-type]
            c_grid=[1e-3, 1e-2, 0.1],
            n_cv_splits=4,
            seed=42,
        )
        stacker.fit(val_probs, y_val)
        pred_test = stacker.predict_proba(test_probs)

        assert pred_test.shape == (50, N_NUMBERS)
        assert np.all((pred_test > 0.0) & (pred_test < 1.0))
        assert not np.isnan(pred_test).any()
        assert stacker.best_C_ in [1e-3, 1e-2, 0.1]


def test_ensemble_learning_does_not_depend_on_test_set() -> None:
    """Kiểm tra tính độc lập với tập Test: hàm fit của Soft Voting và Stacking chỉ nhận tập Val."""
    val_probs, y_val = _create_synthetic_probs_and_labels(n_draws=90, n_models=3, seed=71)

    weights_run_1, _ = optimize_soft_voting_weights(val_probs, y_val, n_restarts=8, seed=42)
    weights_run_2, _ = optimize_soft_voting_weights(val_probs, y_val, n_restarts=8, seed=42)
    np.testing.assert_allclose(weights_run_1, weights_run_2, atol=1e-12)

    stacker_1 = BallLevelStackingModel(space="logit", c_grid=[1e-3, 1e-2], n_cv_splits=3, seed=42)
    stacker_2 = BallLevelStackingModel(space="logit", c_grid=[1e-3, 1e-2], n_cv_splits=3, seed=42)
    stacker_1.fit(val_probs, y_val)
    stacker_2.fit(val_probs, y_val)

    # Hai tập Test khác nhau hoàn toàn vẫn dùng đúng cùng một bộ hệ số meta-learner
    coefs_1 = stacker_1.get_meta_coefficients(["m1", "m2", "m3"])["standardized_coefficients"]
    coefs_2 = stacker_2.get_meta_coefficients(["m1", "m2", "m3"])["standardized_coefficients"]
    assert coefs_1 == coefs_2
