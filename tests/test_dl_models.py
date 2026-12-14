"""Kiểm thử tự động cho Giai đoạn 3B (PyTorch Sequence LSTM và Tabular MLP trên CPU)."""

from __future__ import annotations

import numpy as np

from src.config import K_DRAWN, N_NUMBERS
from src.features.builder import build_causal_features
from src.models.dl_models import (
    SequenceLSTMModel,
    TabularMLPModel,
    build_causal_sequence_windows,
)


def _create_synthetic_draws(n_draws: int = 200, seed: int = 77) -> np.ndarray:
    """Tạo bộ dữ liệu kỳ quay giả lập hợp lệ (mỗi kỳ có đúng 6 số khác nhau trong 1..45)."""
    random_generator = np.random.default_rng(seed)
    labels = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for draw_index in range(n_draws):
        chosen_balls = random_generator.choice(N_NUMBERS, size=K_DRAWN, replace=False)
        labels[draw_index, chosen_balls] = 1
    return labels


def test_lstm_sequence_windows_zero_future_leakage() -> None:
    """Thay đổi dữ liệu từ kỳ t_probe trở về tương lai KHÔNG được làm đổi cửa sổ X_seq[t_probe]."""
    y_original = _create_synthetic_draws(n_draws=180, seed=101)
    window_size = 20
    start_idx = 100
    t_probe = 140

    y_perturbed = y_original.copy()
    for draw_index in range(t_probe, len(y_perturbed)):
        y_perturbed[draw_index] = 0
        y_perturbed[draw_index, [0, 1, 2, 3, 4, 5]] = 1

    windows_original = build_causal_sequence_windows(y_original, window_size, start_idx, t_probe + 1)
    windows_perturbed = build_causal_sequence_windows(y_perturbed, window_size, start_idx, t_probe + 1)

    # Toàn bộ cửa sổ đến hết kỳ t_probe phải giống hệt nhau từng bit
    np.testing.assert_array_equal(windows_original, windows_perturbed)

    # Cửa sổ của kỳ t_probe + 1 được phép khác vì nó quan sát kỳ t_probe hợp lệ
    next_original = build_causal_sequence_windows(y_original, window_size, t_probe + 1, t_probe + 2)
    next_perturbed = build_causal_sequence_windows(y_perturbed, window_size, t_probe + 1, t_probe + 2)
    assert not np.array_equal(next_original, next_perturbed)


def test_lstm_output_shape_range_and_reproducibility() -> None:
    """Kiểm tra kích thước đầu ra, xác suất thuộc (0, 1) và khả năng tái lập khi cùng seed."""
    y_all = _create_synthetic_draws(n_draws=190, seed=55)
    window_size = 10

    X_train = build_causal_sequence_windows(y_all, window_size, 100, 150)
    y_train = y_all[100:150]
    X_val = build_causal_sequence_windows(y_all, window_size, 150, 170)
    y_val = y_all[150:170]
    X_test = build_causal_sequence_windows(y_all, window_size, 170, 190)

    model_run_1 = SequenceLSTMModel(
        window_size=window_size,
        hidden_size=16,
        dropout=0.3,
        weight_decay=1e-2,
        lr=2e-3,
        batch_size=16,
        max_epochs=6,
        patience=3,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    model_run_2 = SequenceLSTMModel(
        window_size=window_size,
        hidden_size=16,
        dropout=0.3,
        weight_decay=1e-2,
        lr=2e-3,
        batch_size=16,
        max_epochs=6,
        patience=3,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    probs_run_1 = model_run_1.predict_proba(X_test)
    probs_run_2 = model_run_2.predict_proba(X_test)

    assert probs_run_1.shape == (20, N_NUMBERS)
    assert np.all((probs_run_1 > 0.0) & (probs_run_1 < 1.0))
    assert not np.isnan(probs_run_1).any()
    np.testing.assert_allclose(probs_run_1, probs_run_2, atol=1e-6)


def test_mlp_output_shape_range_and_reproducibility() -> None:
    """Kiểm tra Tabular MLP với 228 đặc trưng: đúng kích thước, xác suất hợp lệ và tái lập seed."""
    y_all = _create_synthetic_draws(n_draws=190, seed=88)
    feature_dataset = build_causal_features(y_all, rolling_windows=(10, 30, 50, 100), min_history=100)

    X_train, y_train = feature_dataset.X[100:150], y_all[100:150]
    X_val, y_val = feature_dataset.X[150:170], y_all[150:170]
    X_test = feature_dataset.X[170:190]

    model_run_1 = TabularMLPModel(
        hidden_size=32,
        num_hidden_layers=2,
        dropout=0.4,
        weight_decay=1e-2,
        lr=2e-3,
        batch_size=16,
        max_epochs=6,
        patience=3,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    model_run_2 = TabularMLPModel(
        hidden_size=32,
        num_hidden_layers=2,
        dropout=0.4,
        weight_decay=1e-2,
        lr=2e-3,
        batch_size=16,
        max_epochs=6,
        patience=3,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    probs_run_1 = model_run_1.predict_proba(X_test)
    probs_run_2 = model_run_2.predict_proba(X_test)

    assert probs_run_1.shape == (20, N_NUMBERS)
    assert np.all((probs_run_1 > 0.0) & (probs_run_1 < 1.0))
    assert not np.isnan(probs_run_1).any()
    np.testing.assert_allclose(probs_run_1, probs_run_2, atol=1e-6)
