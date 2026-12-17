"""Kiểm thử tự động cho Giai đoạn 4B: Tập số đặc biệt nhân quả, Votes, Walk-Forward & Split 50/50."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import K_DRAWN, N_NUMBERS
from src.features.builder import build_causal_features
from src.features.number_sets import (
    ball_numbers_to_mask,
    compute_absence_gaps,
    compute_special_number_sets,
    format_ball_list,
    mask_to_ball_numbers,
)
from src.models.walkforward import (
    WALKFORWARD_MODEL_NAMES,
    analyze_special_sets_and_crosstab,
    build_all_strategy_masks,
    compute_vote_matrix,
    evaluate_selection_mask,
    evaluate_strategy_suite,
    fit_predict_one_walkforward_step,
    run_split50_generalization_check,
    select_top_k_by_votes,
)


def _make_synthetic_labels(n_draws: int = 160, seed: int = 101) -> np.ndarray:
    """Tạo ma trận nhãn Mega 6/45 giả lập hợp lệ (mỗi kỳ đúng 6 số khác nhau)."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for draw_index in range(n_draws):
        chosen = rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)
        labels[draw_index, chosen] = 1
    return labels


def test_special_number_sets_zero_future_leakage() -> None:
    """Thay đổi dữ liệu từ kỳ t trở về sau tuyệt đối không làm đổi các tập số tại kỳ t."""
    y_original = _make_synthetic_labels(n_draws=140, seed=42)
    t_probe = 110

    y_perturbed = y_original.copy()
    for draw_index in range(t_probe, len(y_perturbed)):
        y_perturbed[draw_index] = 0
        y_perturbed[draw_index, [0, 1, 2, 3, 4, 5]] = 1

    sets_original = compute_special_number_sets(y_original[:t_probe])
    sets_perturbed = compute_special_number_sets(y_perturbed[:t_probe])

    for key in ("hot", "recent", "cold", "gan", "gan_ge_10"):
        assert sets_original[key] == sets_perturbed[key]
    for mask_key in ("hot", "recent", "cold", "gan", "gan_ge_10", "not_cold"):
        np.testing.assert_array_equal(
            sets_original["masks"][mask_key],
            sets_perturbed["masks"][mask_key],
        )


def test_absence_gaps_match_feature_builder_and_deterministic_tie_breaking() -> None:
    """Kiểm tra độ gan khớp chính xác với builder.py và quy ước phá đồng hạng tất định 100%."""
    y_all = _make_synthetic_labels(n_draws=130, seed=77)
    t_probe = 115

    # Khớp từng bóng với recency_gap trong build_causal_features
    feat = build_causal_features(y_all, rolling_windows=(10, 30, 50, 100), min_history=100)
    recency_cols = feat.feature_groups["recency_gap"]
    expected_gaps = feat.X[t_probe, recency_cols].astype(np.int64)
    actual_gaps = compute_absence_gaps(y_all[:t_probe])
    np.testing.assert_array_equal(actual_gaps, expected_gaps)

    # Kiểm tra kích thước tập số và tính tất định khi gọi nhiều lần
    result_a = compute_special_number_sets(
        y_all[:t_probe],
        hot_window=30,
        hot_top_n=12,
        recent_window=3,
        cold_window=30,
        cold_top_n=12,
        gan_top_n=12,
        gan_threshold=10,
    )
    result_b = compute_special_number_sets(
        y_all[:t_probe],
        hot_window=30,
        hot_top_n=12,
        recent_window=3,
        cold_window=30,
        cold_top_n=12,
        gan_top_n=12,
        gan_threshold=10,
    )
    assert len(result_a["hot"]) == 12
    assert len(result_a["cold"]) == 12
    assert len(result_a["gan"]) == 12
    assert result_a["hot"] == result_b["hot"]
    assert result_a["cold"] == result_b["cold"]
    assert result_a["gan"] == result_b["gan"]
    assert set(result_a["recent"]).issubset(set(range(1, N_NUMBERS + 1)))

    # Kiểm tra trực tiếp quy tắc phá đồng hạng trên dữ liệu tự tạo cố định:
    # 30 kỳ giống hệt nhau toàn bóng 1..6 trừ 2 kỳ cuối:
    # - kỳ 28 có bóng 10 (xuất hiện 1 lần, gap = 1)
    # - kỳ 29 có bóng 20 (xuất hiện 1 lần, gap = 0)
    # -> Trong Hot: bóng 20 và 10 cùng count = 1, bóng 20 có gap nhỏ hơn nên được xếp trước bóng 10.
    crafted = np.zeros((30, N_NUMBERS), dtype=np.int8)
    for row in range(28):
        crafted[row, [0, 1, 2, 3, 4, 5]] = 1
    crafted[28, [0, 1, 2, 3, 4, 9]] = 1  # bóng 10
    crafted[29, [0, 1, 2, 3, 4, 19]] = 1  # bóng 20

    crafted_sets = compute_special_number_sets(
        crafted,
        hot_window=30,
        hot_top_n=7,
        recent_window=2,
        cold_window=30,
        cold_top_n=5,
        gan_top_n=5,
        gan_threshold=10,
    )
    # 6 bóng đầu (1..6) có count >= 28; vị trí thứ 7 phải là bóng 20 (gap=0) thay vì bóng 10 (gap=1)
    assert 20 in crafted_sets["hot"]
    assert 10 not in crafted_sets["hot"]
    assert set(crafted_sets["recent"]) == {1, 2, 3, 4, 5, 10, 20}
    # Bóng 7, 8, 9, 11, 12 có count=0 và gap=30 (đồng hạng -> chọn số nhỏ nhất)
    assert crafted_sets["cold"] == [7, 8, 9, 11, 12]
    assert crafted_sets["gan"] == [7, 8, 9, 11, 12]

    # Kiểm tra các hàm chuyển đổi tiện ích
    mask_check = ball_numbers_to_mask([3, 12, 45])
    assert mask_to_ball_numbers(mask_check) == [3, 12, 45]
    assert format_ball_list([45, 3, 12]) == "03-12-45"


def test_vote_counting_and_combination_rules() -> None:
    """Kiểm tra đếm phiếu bầu Votes, phá đồng hạng bằng xác suất/tập số và cộng điểm."""
    # 1 kỳ, 3 mô hình:
    # Model 0: [1, 2, 3, 4, 5, 6]
    # Model 1: [1, 2, 3, 7, 8, 9]
    # Model 2: [1, 2, 10, 11, 12, 13]
    # -> Bóng 1, 2: 3 phiếu; Bóng 3: 2 phiếu; Bóng 4..13: 1 phiếu
    top6_picks = np.array(
        [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 7, 8, 9], [1, 2, 10, 11, 12, 13]]],
        dtype=np.int16,
    )
    votes = compute_vote_matrix(top6_picks)
    assert votes.shape == (1, N_NUMBERS)
    assert votes[0, 0] == 3  # bóng 1
    assert votes[0, 1] == 3  # bóng 2
    assert votes[0, 2] == 2  # bóng 3
    assert votes[0, 3] == 1  # bóng 4
    assert votes[0, 44] == 0  # bóng 45

    mean_probs = np.full((1, N_NUMBERS), 0.10, dtype=np.float64)
    # Cho bóng 11, 12, 13 có xác suất trung bình cao hơn các bóng 1-phiếu khác
    mean_probs[0, 10] = 0.25
    mean_probs[0, 11] = 0.24
    mean_probs[0, 12] = 0.23

    pure_mask = select_top_k_by_votes(votes, mean_probs, mode="pure", k=6)
    assert mask_to_ball_numbers(pure_mask[0]) == [1, 2, 3, 11, 12, 13]

    # Tie-break theo tập đặc biệt chứa bóng 4, 5, 6 (cùng 1 phiếu nhưng ưu tiên hơn 11, 12, 13)
    special_mask = np.zeros((1, N_NUMBERS), dtype=bool)
    special_mask[0, [3, 4, 5]] = True  # bóng 4, 5, 6
    tb_mask = select_top_k_by_votes(votes, mean_probs, special_masks=special_mask, mode="tiebreak", k=6)
    assert mask_to_ball_numbers(tb_mask[0]) == [1, 2, 3, 4, 5, 6]

    # Weighted Score: Votes + 1.5 * I(in set) cho bóng 20 (0 phiếu -> điểm 1.5 > các bóng 1 phiếu)
    boost_mask = np.zeros((1, N_NUMBERS), dtype=bool)
    boost_mask[0, 19] = True  # bóng 20
    wt_mask = select_top_k_by_votes(
        votes,
        mean_probs,
        special_masks=boost_mask,
        mode="weighted",
        score_bonus=1.5,
        k=6,
    )
    chosen_wt = mask_to_ball_numbers(wt_mask[0])
    assert 20 in chosen_wt
    assert len(chosen_wt) == 6


def test_evaluate_selection_mask_precision_and_empty_edge_case() -> None:
    """Kiểm tra công thức hit_precision và xử lý an toàn trường hợp 0 dự báo."""
    y_true = np.zeros((4, N_NUMBERS), dtype=np.int8)
    for row in range(4):
        y_true[row, [0, 1, 2, 3, 4, 5]] = 1

    # Dự báo 2 bóng ở kỳ 0 (trúng 2), 2 bóng ở kỳ 1 (trúng 1), 0 bóng ở kỳ 2, 4 bóng ở kỳ 3 (trúng 3)
    # Tổng dự báo = 8, tổng trúng = 6 -> hit_precision = 6/8 = 75.0%, active_draws = 3, hit_rate_ge_3 = 25%
    selected = np.zeros((4, N_NUMBERS), dtype=bool)
    selected[0, [0, 1]] = True
    selected[1, [0, 10]] = True
    selected[3, [0, 1, 2, 20]] = True

    metrics = evaluate_selection_mask(
        strategy_name="Test Rule",
        strategy_tier="Test",
        strategy_group="Test",
        selected_mask=selected,
        y_true=y_true,
        n_bootstrap=500,
        seed=42,
    )
    assert metrics["total_hits"] == 6
    assert metrics["total_predictions"] == 8
    assert metrics["active_draws"] == 3
    assert metrics["avg_preds_per_draw"] == pytest.approx(2.0)
    assert metrics["avg_hits_per_draw"] == pytest.approx(1.5)
    assert metrics["hit_precision"] == pytest.approx(0.75)
    assert metrics["hit_precision_pct"] == pytest.approx(75.0)
    assert metrics["hit_rate_ge_3_pct"] == pytest.approx(25.0)
    assert 0.0 <= metrics["p_value_binom"] <= 1.0
    assert 0.0 <= metrics["p_value_bootstrap"] <= 1.0

    # Trường hợp biên: 0 dự báo không được gây ZeroDivisionError
    empty_mask = np.zeros((4, N_NUMBERS), dtype=bool)
    empty_metrics = evaluate_selection_mask(
        strategy_name="Empty Rule",
        strategy_tier="Test",
        strategy_group="Test",
        selected_mask=empty_mask,
        y_true=y_true,
        n_bootstrap=200,
        seed=42,
    )
    assert empty_metrics["total_predictions"] == 0
    assert empty_metrics["total_hits"] == 0
    assert empty_metrics["active_draws"] == 0
    assert np.isnan(empty_metrics["hit_precision"])
    assert empty_metrics["p_value_binom"] == 1.0


def test_split50_generalization_and_crosstab_pipeline() -> None:
    """Kiểm tra toàn bộ luồng tổng hợp Votes, bảng chéo 2D và kiểm chứng tách đôi 50/50."""
    y_all = _make_synthetic_labels(n_draws=160, seed=123)
    n_eval = 40
    start_idx = 120
    y_eval = y_all[start_idx : start_idx + n_eval]

    rng = np.random.default_rng(42)
    probs = rng.uniform(0.05, 0.25, size=(n_eval, len(WALKFORWARD_MODEL_NAMES), N_NUMBERS))
    top6 = np.empty((n_eval, len(WALKFORWARD_MODEL_NAMES), K_DRAWN), dtype=np.int16)
    for i in range(n_eval):
        for m in range(len(WALKFORWARD_MODEL_NAMES)):
            chosen = np.argsort(-probs[i, m])[:K_DRAWN] + 1
            top6[i, m] = np.sort(chosen)

    special_sets = [compute_special_number_sets(y_all[: start_idx + i]) for i in range(n_eval)]
    strategies = build_all_strategy_masks(
        probs=probs,
        top6_picks=top6,
        special_sets_per_draw=special_sets,
        model_names=WALKFORWARD_MODEL_NAMES,
        vote_thresholds=(2, 3, 4, 5),
        score_bonus=0.5,
    )
    summary_df = evaluate_strategy_suite(strategies, y_eval, n_bootstrap=300, seed=42)
    assert len(summary_df) == len(strategies)
    assert "p_value_binom_holm" in summary_df.columns
    assert "p_value_bootstrap_holm" in summary_df.columns

    votes_matrix = compute_vote_matrix(top6)
    standalone_df, crosstab_df = analyze_special_sets_and_crosstab(
        votes_matrix, special_sets, y_eval, n_bootstrap=300, seed=42
    )
    assert len(standalone_df) == 6
    assert len(crosstab_df) == 5 * 7  # 5 mức Votes x 7 cột (All Balls + 6 tập đặc biệt)

    split_report = run_split50_generalization_check(
        strategies=strategies,
        y_true=y_eval,
        split_draws=20,
        min_preds_for_selection=40,
        n_bootstrap=300,
        seed=42,
    )
    assert split_report["split_first_draws"] == 20
    assert split_report["split_last_draws"] == 20
    for key in (
        "locked_best_single_model",
        "locked_votes_top6",
        "locked_best_pure_votes",
        "locked_best_votes_plus_sets",
    ):
        assert key in split_report
        assert "first50_precision_pct" in split_report[key]
        assert "last50_precision_pct" in split_report[key]


def test_walkforward_single_step_valid_outputs_and_reproducible() -> None:
    """Chạy thử 1 lượt Walk-Forward trên 7 mô hình nhẹ để xác nhận kích thước, phạm vi & tính tái lập."""
    y_history = _make_synthetic_labels(n_draws=135, seed=99)
    fast_hyperparams = {
        "Smoothed Frequency": {"alpha": 100.0},
        "Markov Chain 1st-Order": {"alpha": 100.0},
        "Logistic Regression": {"C": 0.001, "max_iter": 200},
        "Random Forest": {
            "n_estimators": 10,
            "max_depth": 2,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
        },
        "LightGBM": {
            "n_estimators": 10,
            "learning_rate": 0.05,
            "num_leaves": 7,
            "max_depth": 2,
            "min_child_samples": 10,
            "reg_lambda": 10.0,
            "reg_alpha": 0.0,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
        },
        "Sequence LSTM": {
            "window_size": 10,
            "hidden_size": 8,
            "dropout": 0.2,
            "weight_decay": 0.01,
            "lr": 0.003,
        },
        "Tabular MLP": {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "dropout": 0.2,
            "weight_decay": 0.01,
            "lr": 0.003,
        },
    }
    fast_dl = {
        "seed": 42,
        "val_tail_ratio": 0.15,
        "batch_size": 32,
        "max_epochs": 3,
        "early_stopping_patience": 2,
        "grad_clip_norm": 1.0,
    }

    probs_1, top6_1 = fit_predict_one_walkforward_step(
        history_labels=y_history,
        hyperparams=fast_hyperparams,
        min_history=100,
        dl_settings=fast_dl,
        seed=42,
        step_seed_offset=0,
    )
    probs_2, top6_2 = fit_predict_one_walkforward_step(
        history_labels=y_history,
        hyperparams=fast_hyperparams,
        min_history=100,
        dl_settings=fast_dl,
        seed=42,
        step_seed_offset=0,
    )

    assert probs_1.shape == (7, N_NUMBERS)
    assert top6_1.shape == (7, K_DRAWN)
    assert not np.isnan(probs_1).any()
    assert not np.isinf(probs_1).any()
    assert np.all((probs_1 > 0.0) & (probs_1 < 1.0))
    assert np.all((top6_1 >= 1) & (top6_1 <= N_NUMBERS))
    for model_idx in range(7):
        assert len(set(top6_1[model_idx].tolist())) == K_DRAWN

    np.testing.assert_allclose(probs_1, probs_2, atol=1e-6)
    np.testing.assert_array_equal(top6_1, top6_2)
