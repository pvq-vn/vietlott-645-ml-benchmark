"""Bộ kiểm thử tự động cho Giai đoạn 4C:
1. Chống rò rỉ dữ liệu tuyệt đối (bit-identical) cho đặc trưng cửa sổ W (Cách hiểu A & B).
2. Chống rò rỉ dữ liệu tuyệt đối (bit-identical) cho huấn luyện & dự đoán mô hình GBDT tại kỳ t.
3. Chống rò rỉ dữ liệu tuyệt đối (bit-identical) cho toàn bộ pipeline nhân quả:
   Ma trận điểm lịch sử -> Chọn Top-15 -> Bỏ phiếu 455 tổ hợp C(15,3) -> Chốt 6 số cuối tại kỳ t.
4. Kiểm tra chính xác logic bỏ phiếu Top-12 -> Top-6 (tầng 3/3 > 2/3 > 1/3 > 0/3) và đối chiếu
   khớp 100% giữa hàm tường minh từng bộ ba và hàm vector hóa 455 tổ hợp ở cả 5 chế độ phá đồng hạng.
5. Kiểm tra tính hợp lệ của chọn Top-15 (`pure_score`, `diversity_mmr`, `cross_family_quota`) và
   thí nghiệm đối chứng Selection Bias trên dữ liệu nhiễu thuần.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import K_DRAWN, N_NUMBERS
from src.models.phase4c_gbdt_pool import (
    build_multiscale_ball_features,
    build_window_ball_features,
    build_window_draw_features,
    filter_pool_by_windows,
    fit_predict_single_gbdt_window_step,
)
from src.models.phase4c_voting_c15_3 import (
    TRIPLETS_C15_3,
    compute_causal_jaccard_matrix,
    compute_causal_model_scores,
    compute_historical_score_matrix,
    run_causal_c15_3_pipeline,
    run_null_selection_bias_experiment,
    select_top15_models_causally,
    top12_picks_to_masks_and_borda,
    vote_all_455_triplets_vectorized,
    vote_single_triplet_top12_to_top6,
)


def _make_synthetic_lottery_labels(n_draws: int = 180, seed: int = 123) -> np.ndarray:
    """Sinh ma trận nhãn nhị phân hợp lệ (mỗi kỳ đúng 6 quả bóng) phục vụ kiểm thử nhanh."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((n_draws, N_NUMBERS), dtype=np.int8)
    for draw_idx in range(n_draws):
        chosen = rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)
        labels[draw_idx, chosen] = 1
    return labels


def test_phase4c_feature_builders_zero_future_leakage_bit_identical() -> None:
    """Sửa loạn dữ liệu từ kỳ t trở về sau không làm đổi bất kỳ bit đặc trưng nào tại kỳ t."""
    y_original = _make_synthetic_lottery_labels(n_draws=170, seed=42)
    t_check = 150

    # Tạo bản bị sửa hoàn toàn từ kỳ t_check trở đi
    y_corrupted = y_original.copy()
    rng_bad = np.random.default_rng(999)
    for idx in range(t_check, len(y_corrupted)):
        y_corrupted[idx] = 0
        y_corrupted[idx, rng_bad.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1

    # 1. Kiểm tra build_window_ball_features (Cách hiểu A) với cả W nhỏ (5) và W vừa (30)
    for window_size in (5, 30):
        feats_orig, start_orig = build_window_ball_features(y_original[:t_check], window_size=window_size, min_start_index=100)
        feats_full_corrupt, start_corr = build_window_ball_features(y_corrupted, window_size=window_size, min_start_index=100)
        assert start_orig == start_corr == 100
        # Dòng ứng với kỳ t_check: là dòng cuối [-1] khi cắt y[:t_check], và dòng [t_check - 100] khi truyền bản sửa từ t_check
        np.testing.assert_array_equal(feats_orig[-1], feats_full_corrupt[t_check - 100])

    # 2. Kiểm tra build_multiscale_ball_features (Cách hiểu B)
    ms_orig, _ = build_multiscale_ball_features(y_original[:t_check], min_history=100)
    ms_corr, _ = build_multiscale_ball_features(y_corrupted, min_history=100)
    np.testing.assert_array_equal(ms_orig[-1], ms_corr[t_check - 100])

    # 3. Kiểm tra build_window_draw_features (45-OvR)
    draw_orig, _ = build_window_draw_features(y_original[:t_check], window_size=25, min_start_index=100)
    draw_corr, _ = build_window_draw_features(y_corrupted, window_size=25, min_start_index=100)
    np.testing.assert_array_equal(draw_orig[-1], draw_corr[t_check - 100])


def test_phase4c_gbdt_single_step_reproducible_and_valid() -> None:
    """Kiểm tra cả 3 họ GBDT chạy hợp lệ ở cả Cách hiểu A & B, xác suất trong (0, 1) và tái lập theo seed."""
    y_syn = _make_synthetic_lottery_labels(n_draws=160, seed=77)
    y_hist = y_syn[:150]

    for interp in ("A", "B"):
        for family in ("LightGBM", "XGBoost", "CatBoost"):
            probs_run1 = fit_predict_single_gbdt_window_step(
                history_labels=y_hist,
                family=family,
                window_size=25,
                interpretation=interp,
                architecture="pooled_ball",
                reg_mode="moderate",
                max_train_draws_interp_a=40,
                min_history=100,
                seed=42,
                n_threads=1,
            )
            probs_run2 = fit_predict_single_gbdt_window_step(
                history_labels=y_hist,
                family=family,
                window_size=25,
                interpretation=interp,
                architecture="pooled_ball",
                reg_mode="moderate",
                max_train_draws_interp_a=40,
                min_history=100,
                seed=42,
                n_threads=1,
            )
            assert probs_run1.shape == (N_NUMBERS,)
            assert np.all(np.isfinite(probs_run1))
            assert np.all((probs_run1 > 0.0) & (probs_run1 < 1.0))
            np.testing.assert_allclose(probs_run1, probs_run2, rtol=0.0, atol=1e-7)


def test_triplet_voting_tier_priority_and_vectorized_equivalence() -> None:
    """Kiểm tra tầng ưu tiên 3/3 > 2/3 > 1/3 > 0/3 và khớp 100% giữa bản tường minh và bản vector hóa 455 tổ hợp."""
    # 1. Kiểm thử quy tắc tầng ưu tiên trên ví dụ tạo tay rõ ràng:
    # - 2 bóng (index 10, 20) có 3/3 phiếu -> BẮT BUỘC được chọn kể cả xác suất thấp hơn nhóm 2/3
    # - 5 bóng (index 1, 2, 3, 4, 5) có 2/3 phiếu -> chọn 4 bóng có xác suất cao nhất (2, 3, 4, 5)
    masks_3 = np.zeros((3, N_NUMBERS), dtype=np.float32)
    for m in range(3):
        masks_3[m, [10, 20]] = 1.0  # 3/3 phiếu
    masks_3[0, [1, 2, 3, 4, 5]] = 1.0
    masks_3[1, [1, 2, 3, 4, 5]] = 1.0  # 2/3 phiếu
    masks_3[2, [30, 31]] = 1.0  # 1/3 phiếu

    probs_3 = np.full((3, N_NUMBERS), 0.10, dtype=np.float64)
    probs_3[:, [10, 20]] = 0.05  # Xác suất thấp hơn nhưng 3/3 phiếu vẫn phải thắng tuyệt đối!
    probs_3[:, 1] = 0.20
    probs_3[:, 2] = 0.30
    probs_3[:, 3] = 0.40
    probs_3[:, 4] = 0.50
    probs_3[:, 5] = 0.60
    probs_3[:, [30, 31]] = 0.99  # Chỉ 1/3 phiếu nên không được chen vào 6 bóng đầu

    borda_3 = np.zeros((3, N_NUMBERS), dtype=np.float32)
    picked = vote_single_triplet_top12_to_top6(
        triplet_top12_masks=masks_3,
        triplet_probs=probs_3,
        triplet_borda=borda_3,
        tie_break_mode="mean_probs",
        k_final=6,
    )
    assert set(picked.tolist()) == {10, 20, 2, 3, 4, 5}

    # 2. Kiểm tra khớp 100% giữa bản tường minh và bản vector hóa cho toàn bộ 455 tổ hợp ở cả 5 chế độ tie-break
    rng = np.random.default_rng(2026)
    top15_probs = rng.uniform(0.05, 0.35, size=(15, N_NUMBERS))
    top15_top12_picks = np.argsort(-top15_probs, axis=1)[:, :12] + 1  # 1-indexed
    top15_masks, top15_borda = top12_picks_to_masks_and_borda(top15_top12_picks[None, :, :])
    top15_masks = top15_masks[0]
    top15_borda = top15_borda[0]
    top15_weights = rng.uniform(0.5, 1.5, size=15)
    top15_weights /= top15_weights.sum()
    causal_ball_freq = rng.uniform(0.10, 0.18, size=N_NUMBERS)

    for tb_mode in ("mean_probs", "weighted_probs", "borda_rank", "weighted_borda_rank", "historical_ball_matrix"):
        vec_masks, _ = vote_all_455_triplets_vectorized(
            top15_masks=top15_masks,
            top15_probs=top15_probs,
            top15_borda=top15_borda,
            top15_weights=top15_weights,
            causal_ball_freq=causal_ball_freq,
            tie_break_mode=tb_mode,
            k_final=6,
        )
        assert vec_masks.shape == (455, N_NUMBERS)
        assert np.all(vec_masks.sum(axis=1) == 6)

        # Đối chiếu mẫu 40 bộ ba phân bố đều trong 455 bộ ba với hàm tường minh từng tầng
        for trip_idx in range(0, 455, 11):
            i0, i1, i2 = TRIPLETS_C15_3[trip_idx]
            explicit_picks = vote_single_triplet_top12_to_top6(
                triplet_top12_masks=top15_masks[[i0, i1, i2]],
                triplet_probs=top15_probs[[i0, i1, i2]],
                triplet_borda=top15_borda[[i0, i1, i2]],
                triplet_weights=top15_weights[[i0, i1, i2]],
                causal_ball_freq=causal_ball_freq,
                tie_break_mode=tb_mode,
                k_final=6,
            )
            vec_picks = np.where(vec_masks[trip_idx])[0]
            assert set(explicit_picks.tolist()) == set(vec_picks.tolist()), f"Mismatch in {tb_mode} triplet {trip_idx}"


def test_causal_c15_3_pipeline_zero_future_leakage_bit_identical() -> None:
    """Sửa nhãn thật từ kỳ t trở đi trong cache -> Top-15, bộ ba chọn và 6 số chốt tại kỳ t giống hệt từng bit."""
    rng = np.random.default_rng(42)
    n_warmup, n_eval, n_models = 20, 15, 30
    n_total = n_warmup + n_eval

    y_all_full = _make_synthetic_lottery_labels(n_draws=140, seed=42)
    start_idx = len(y_all_full) - n_total
    y_wf = y_all_full[start_idx:].copy()

    probs = rng.uniform(0.05, 0.30, size=(n_total, n_models, N_NUMBERS)).astype(np.float32)
    top12_picks = (np.argsort(-probs, axis=2)[:, :, :12] + 1).astype(np.int16)
    top6_picks = top12_picks[:, :, :6].copy()
    families = np.asarray(["XGBoost"] * 10 + ["LightGBM"] * 10 + ["CatBoost"] * 10)
    windows = np.asarray(([5, 10, 15, 20, 25, 30, 35, 40, 50, 60]) * 3, dtype=np.int32)
    names = np.asarray([f"{families[i]}_W{windows[i]:02d}" for i in range(n_models)])

    pool_orig = {
        "probs": probs,
        "top12_picks": top12_picks,
        "top6_picks": top6_picks,
        "y_true": y_wf,
        "model_names": names,
        "model_families": families,
        "model_windows": windows,
        "start_draw_index": start_idx,
        "n_warmup_draws": n_warmup,
        "n_eval_draws": n_eval,
    }

    # Kiểm tra filter_pool_by_windows cắt đúng 18 mô hình thuộc dải 21-60
    sub_21_60 = filter_pool_by_windows(pool_orig, min_window=21, max_window=60)
    assert sub_21_60["probs"].shape == (n_total, 18, N_NUMBERS)
    assert np.all(sub_21_60["model_windows"] >= 21)

    # Sửa hoàn toàn nhãn thật ở bước eval thứ `check_step = 7` và mọi bước sau đó!
    check_step = 7
    y_all_corrupt = y_all_full.copy()
    corrupt_global_start = start_idx + n_warmup + check_step
    for g_idx in range(corrupt_global_start, len(y_all_corrupt)):
        y_all_corrupt[g_idx] = 0
        y_all_corrupt[g_idx, :K_DRAWN] = 1  # Đổi hoàn toàn sang bộ 1..6

    pool_corrupt = dict(pool_orig)
    pool_corrupt["y_true"] = y_all_corrupt[start_idx:]

    for top15_mode in ("pure_score", "diversity_mmr", "cross_family_quota"):
        res_orig = run_causal_c15_3_pipeline(
            pool_data=pool_orig,
            y_all_full=y_all_full,
            scoring_criterion="top12_hits",
            eval_lookback=15,
            exp_decay=0.92,
            top15_mode=top15_mode,
            tie_break_mode="historical_ball_matrix",
            triplet_eval_lookback=15,
        )
        res_corr = run_causal_c15_3_pipeline(
            pool_data=pool_corrupt,
            y_all_full=y_all_corrupt,
            scoring_criterion="top12_hits",
            eval_lookback=15,
            exp_decay=0.92,
            top15_mode=top15_mode,
            tie_break_mode="historical_ball_matrix",
            triplet_eval_lookback=15,
        )
        # Tại đúng bước `check_step` (và mọi bước <= check_step), Top-15, bộ ba và 6 bóng chốt PHẢI giống hệt nhau!
        np.testing.assert_array_equal(
            res_orig["top15_history_indices"][: check_step + 1],
            res_corr["top15_history_indices"][: check_step + 1],
        )
        np.testing.assert_array_equal(
            res_orig["selected_triplet_global_models"][: check_step + 1],
            res_corr["selected_triplet_global_models"][: check_step + 1],
        )
        for strat_key in res_orig["selected_masks"]:
            np.testing.assert_array_equal(
                res_orig["selected_masks"][strat_key][: check_step + 1],
                res_corr["selected_masks"][strat_key][: check_step + 1],
            )
            np.testing.assert_array_equal(
                res_orig["pred_probs"][strat_key][: check_step + 1],
                res_corr["pred_probs"][strat_key][: check_step + 1],
            )


def test_top15_selection_modes_and_null_selection_bias_experiment() -> None:
    """Kiểm tra tính đúng đắn của các chế độ chọn Top-15 và thí nghiệm đối chứng nhiễu thuần."""
    families = ["XGBoost"] * 10 + ["LightGBM"] * 10 + ["CatBoost"] * 10
    scores = np.linspace(1.0, 3.0, 30)
    # 1. Cross-family quota phải chọn đúng 5 mô hình mỗi họ
    top15_cf = select_top15_models_causally(scores, families, selection_mode="cross_family_quota", top_n=15)
    assert len(top15_cf) == 15
    assert len(set(top15_cf.tolist())) == 15
    fam_counts = {fam: sum(1 for i in top15_cf if families[int(i)] == fam) for fam in ("XGBoost", "LightGBM", "CatBoost")}
    assert fam_counts == {"XGBoost": 5, "LightGBM": 5, "CatBoost": 5}

    # 2. Thí nghiệm Selection Bias chạy mượt và max(455) > mean(455) trên nhiễu thuần
    y_syn = _make_synthetic_lottery_labels(n_draws=90, seed=55)
    null_summary = run_null_selection_bias_experiment(
        y_eval_real=y_syn[30:],
        y_warmup_real=y_syn[:30],
        n_models=30,
        n_replications=3,
        seed=99,
    )
    t30 = null_summary["horizons"]["T_30"]
    assert t30["causal_top15_max_455_mean_pct"] > t30["causal_top15_mean_455_pct"]
    assert t30["insample_top15_max_455_mean_pct"] > t30["causal_top15_mean_455_pct"]
