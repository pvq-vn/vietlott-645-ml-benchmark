"""Giai đoạn 4B: Kiểm thử cuốn chiếu 100 lượt (Walk-Forward), đếm phiếu Votes & Tập số đặc biệt.

Thiết kế theo góp ý của giảng viên hướng dẫn:
1. Lùi lại 100 lượt (step_back = 100, 99, ..., 1 tương ứng chỉ số t = T-100 .. T-1):
   - Tại mỗi lượt t, CHỈ sử dụng lịch sử Y[:t] (từ kỳ 0 đến kỳ t - 1) để trích xuất
     228 đặc trưng, chuẩn hóa StandardScaler, huấn luyện 7 mô hình đại diện đa dạng
     và tính 5 tập số đặc biệt (Hot, Recent, Cold, Gan, Gan >= 10).
   - Lưu toàn bộ xác suất và dự báo Top-6 của 100 lượt vào bộ nhớ đệm (Cache) để phân tích nhanh.
2. Kết hợp dự báo (Combine):
   - Tầng 1: 7 mô hình đơn lẻ (mỗi họ 1 đại diện, không lặp cặp Static/Expanding).
   - Tầng 2: Combine thuần theo số phiếu bầu (Votes Top-6 và Votes >= k với k = 2, 3, 4, 5).
   - Tầng 3: Phân tích chẩn đoán từng tập số đặc biệt và bảng chéo 2 chiều (Mức Votes x Tập đặc biệt).
   - Tầng 4: Combine Votes + Tập đặc biệt (Lọc Filter, Phá đồng hạng Tie-break, Cộng điểm Score)
     kèm kiểm chứng tách đôi 50/50 theo thời gian (chọn luật trên 50 lượt đầu -> chấm độc lập
     trên 50 lượt sau) để chống Data Snooping.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB, resolve_path
from src.evaluation.metrics import select_top_k
from src.evaluation.statistics import holm_bonferroni_correction, paired_bootstrap_mean_diff
from src.features.builder import build_causal_features
from src.features.number_sets import (
    compute_special_number_sets,
    format_ball_list,
    mask_to_ball_numbers,
)
from src.models.dl_models import (
    SequenceLSTMModel,
    TabularMLPModel,
    build_causal_sequence_windows,
)
from src.models.ml_models import (
    MultiLabelLightGBMModel,
    OneVsRestLogisticModel,
    OneVsRestRandomForestModel,
)
from src.models.probabilistic import FirstOrderMarkovModel, SmoothedFrequencyModel

# Danh sách 7 mô hình đại diện đa dạng (mỗi họ đúng 1 phiếu bầu)
WALKFORWARD_MODEL_NAMES: list[str] = [
    "Smoothed Frequency",
    "Markov Chain 1st-Order",
    "Logistic Regression",
    "Random Forest",
    "LightGBM",
    "Sequence LSTM",
    "Tabular MLP",
]


def _find_model_hyperparams(report_data: dict[str, Any], target_name: str) -> dict[str, Any]:
    """Tìm từ điển siêu tham số của một mô hình cụ thể trong tệp báo cáo JSON."""
    for result_entry in report_data.get("results", []):
        if result_entry.get("model_name") == target_name:
            return dict(result_entry.get("hyperparams", {}))
    raise KeyError(f"Model '{target_name}' not found in report JSON.")


def load_best_hyperparams_from_reports(
    phase2_report_path: Path | None = None,
    phase3_report_path: Path | None = None,
    phase3b_report_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Đọc chính xác bộ siêu tham số tối ưu hiện hành từ báo cáo GĐ 2, GĐ 3 và GĐ 3B."""
    p2_path = phase2_report_path or resolve_path("results/phase2/phase2_probabilistic_report.json")
    p3_path = phase3_report_path or resolve_path("results/phase3/phase3_ml_report.json")
    p3b_path = phase3b_report_path or resolve_path("results/phase3b/phase3b_dl_report.json")

    phase2_report = json.loads(p2_path.read_text(encoding="utf-8"))
    phase3_report = json.loads(p3_path.read_text(encoding="utf-8"))
    phase3b_report = json.loads(p3b_path.read_text(encoding="utf-8"))

    # Ở Phase 2, bản Expanding có Val Log Loss tốt hơn và đồng nhất với cơ chế cuốn chiếu 0..t-1
    freq_params = _find_model_hyperparams(phase2_report, "Smoothed Frequency (Expanding)")
    markov_params = _find_model_hyperparams(phase2_report, "Markov Chain 1st-Order (Expanding)")

    lr_params = _find_model_hyperparams(phase3_report, "Logistic Regression (Tuned)")
    rf_params = _find_model_hyperparams(phase3_report, "Random Forest (Tuned)")
    lgbm_params = _find_model_hyperparams(phase3_report, "LightGBM (Tuned)")

    dl_best = phase3b_report.get("best_hyperparams", {})
    lstm_params = dict(dl_best["sequence_lstm"])
    mlp_params = dict(dl_best["tabular_mlp"])

    return {
        "Smoothed Frequency": {"alpha": float(freq_params["alpha"])},
        "Markov Chain 1st-Order": {"alpha": float(markov_params["alpha"])},
        "Logistic Regression": {
            "C": float(lr_params["C"]),
            "max_iter": int(lr_params.get("max_iter", 1000)),
        },
        "Random Forest": {
            "n_estimators": int(rf_params["n_estimators"]),
            "max_depth": rf_params["max_depth"],
            "min_samples_leaf": int(rf_params["min_samples_leaf"]),
            "max_features": rf_params["max_features"],
        },
        "LightGBM": {
            "n_estimators": int(lgbm_params["n_estimators"]),
            "learning_rate": float(lgbm_params["learning_rate"]),
            "num_leaves": int(lgbm_params["num_leaves"]),
            "max_depth": int(lgbm_params["max_depth"]),
            "min_child_samples": int(lgbm_params["min_child_samples"]),
            "reg_lambda": float(lgbm_params["reg_lambda"]),
            "reg_alpha": float(lgbm_params.get("reg_alpha", 0.0)),
            "subsample": float(lgbm_params["subsample"]),
            "colsample_bytree": float(lgbm_params["colsample_bytree"]),
        },
        "Sequence LSTM": {
            "window_size": int(lstm_params["window_size"]),
            "hidden_size": int(lstm_params["hidden_size"]),
            "dropout": float(lstm_params["dropout"]),
            "weight_decay": float(lstm_params["weight_decay"]),
            "lr": float(lstm_params["lr"]),
        },
        "Tabular MLP": {
            "hidden_size": int(mlp_params["hidden_size"]),
            "num_hidden_layers": int(mlp_params["num_hidden_layers"]),
            "dropout": float(mlp_params["dropout"]),
            "weight_decay": float(mlp_params["weight_decay"]),
            "lr": float(mlp_params["lr"]),
        },
    }


def fit_predict_one_walkforward_step(
    history_labels: np.ndarray,
    hyperparams: dict[str, dict[str, Any]],
    rolling_windows: Sequence[int] = (10, 30, 50, 100),
    min_history: int = 100,
    low_max_number: int = 22,
    dl_settings: dict[str, Any] | None = None,
    seed: int = 42,
    step_seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Huấn luyện lại toàn bộ 7 mô hình CHỈ từ lịch sử `Y[:t]` và dự đoán kỳ quay `t`.

    Chống rò rỉ dữ liệu tuyệt đối:
    - Hàm này KHÔNG nhận `y_all[t:]` làm tham số -> không thể chạm vào kỳ t hay tương lai.
    - Để tạo hàng đặc trưng cho kỳ `t`, ta ghép thêm 1 hàng giả toàn 0 ở cuối `history_labels`;
      vì `build_causal_features` tại chỉ số `t` chỉ đọc `0..t-1`, hàng đặc trưng của kỳ `t`
      hoàn toàn nhân quả và độc lập với nhãn thật của kỳ `t`.
    """
    y_history = np.asarray(history_labels, dtype=np.int8)
    history_len = y_history.shape[0]
    if history_len <= min_history:
        raise ValueError(
            f"Need more than min_history ({min_history}) draws in history, got {history_len}"
        )

    dl_cfg = dl_settings or {}
    dl_seed = int(dl_cfg.get("seed", seed))
    val_tail_ratio = float(dl_cfg.get("val_tail_ratio", 0.10))
    dl_batch_size = int(dl_cfg.get("batch_size", 64))
    dl_max_epochs = int(dl_cfg.get("max_epochs", 25))
    dl_patience = int(dl_cfg.get("early_stopping_patience", 5))
    dl_grad_clip = float(dl_cfg.get("grad_clip_norm", 1.0))

    # Tạo 228 đặc trưng nhân quả CHỈ từ history_labels (0..t-1)
    dummy_target_row = np.zeros((1, N_NUMBERS), dtype=np.int8)
    padded_history = np.vstack([y_history, dummy_target_row])
    feature_dataset = build_causal_features(
        padded_history,
        rolling_windows=rolling_windows,
        min_history=min_history,
        low_max_number=low_max_number,
    )

    X_train_full = feature_dataset.X[min_history:history_len]
    y_train_full = y_history[min_history:history_len]
    X_target_row = feature_dataset.X[history_len : history_len + 1]

    # Tách 10% cuối của vùng [min_history, t) làm validation nội bộ cho Early Stopping của LSTM & MLP
    available_ml_draws = history_len - min_history
    internal_val_size = max(10, int(round(available_ml_draws * val_tail_ratio)))
    internal_train_end = history_len - internal_val_size

    probs_all_models = np.empty((len(WALKFORWARD_MODEL_NAMES), N_NUMBERS), dtype=np.float64)

    # 1. Smoothed Frequency (Dirichlet) — học trên toàn bộ lịch sử 0..t-1
    freq_model = SmoothedFrequencyModel(
        alpha=float(hyperparams["Smoothed Frequency"]["alpha"]),
        mode="static",
    )
    freq_model.fit(y_history)
    probs_all_models[0] = freq_model.predict_static(1)[0]

    # 2. Markov Chain 1st-Order — học ma trận chuyển tiếp trên 0..t-1, dự đoán từ kỳ t-1
    markov_model = FirstOrderMarkovModel(
        alpha=float(hyperparams["Markov Chain 1st-Order"]["alpha"]),
        mode="static",
    )
    markov_model.fit(y_history)
    prev_draw_vector = y_history[-1].astype(np.float64)
    assert markov_model.transition_matrix_ is not None
    markov_prob = (prev_draw_vector @ markov_model.transition_matrix_) / float(K_DRAWN)
    probs_all_models[1] = np.clip(markov_prob, 1e-12, 1.0 - 1e-12)

    # 3. Logistic Regression (OvR + StandardScaler fit strictly trên [min_history, t))
    # Dùng n_jobs=1 vì 45 bài toán lbfgs rất nhỏ, chạy tuần tự nhanh hơn ~25 lần trên Windows CPU
    lr_params = hyperparams["Logistic Regression"]
    lr_model = OneVsRestLogisticModel(
        C=float(lr_params["C"]),
        max_iter=int(lr_params["max_iter"]),
        seed=seed,
        n_jobs=1,
    )
    lr_model.fit(X_train_full, y_train_full)
    probs_all_models[2] = lr_model.predict_proba(X_target_row)[0]

    # 4. Random Forest (OvR) — chạy song song n_jobs=-1 (joblib tái sử dụng worker pool trên CPU)
    rf_params = hyperparams["Random Forest"]
    rf_model = OneVsRestRandomForestModel(
        n_estimators=int(rf_params["n_estimators"]),
        max_depth=rf_params["max_depth"],
        min_samples_leaf=int(rf_params["min_samples_leaf"]),
        max_features=rf_params["max_features"],
        seed=seed,
        n_jobs=-1,
    )
    rf_model.fit(X_train_full, y_train_full)
    probs_all_models[3] = rf_model.predict_proba(X_target_row)[0]

    # 5. LightGBM (OvR) — chạy song song n_jobs=-1
    lgbm_params = hyperparams["LightGBM"]
    lgbm_model = MultiLabelLightGBMModel(
        n_estimators=int(lgbm_params["n_estimators"]),
        learning_rate=float(lgbm_params["learning_rate"]),
        num_leaves=int(lgbm_params["num_leaves"]),
        max_depth=int(lgbm_params["max_depth"]),
        min_child_samples=int(lgbm_params["min_child_samples"]),
        reg_lambda=float(lgbm_params["reg_lambda"]),
        reg_alpha=float(lgbm_params.get("reg_alpha", 0.0)),
        subsample=float(lgbm_params["subsample"]),
        colsample_bytree=float(lgbm_params["colsample_bytree"]),
        seed=seed,
        n_jobs=-1,
    )
    lgbm_model.fit(X_train_full, y_train_full)
    probs_all_models[4] = lgbm_model.predict_proba(X_target_row)[0]

    # 6. Sequence LSTM (PyTorch CPU, 1 seed cố định, Early Stopping trên 10% đuôi nội bộ)
    lstm_params = hyperparams["Sequence LSTM"]
    window_size = int(lstm_params["window_size"])
    X_seq_train = build_causal_sequence_windows(y_history, window_size, min_history, internal_train_end)
    y_seq_train = y_history[min_history:internal_train_end]
    X_seq_val = build_causal_sequence_windows(y_history, window_size, internal_train_end, history_len)
    y_seq_val = y_history[internal_train_end:history_len]
    X_seq_target = y_history[-window_size:].astype(np.float32)[None, :, :]

    lstm_model = SequenceLSTMModel(
        window_size=window_size,
        hidden_size=int(lstm_params["hidden_size"]),
        dropout=float(lstm_params["dropout"]),
        weight_decay=float(lstm_params["weight_decay"]),
        lr=float(lstm_params["lr"]),
        batch_size=dl_batch_size,
        max_epochs=dl_max_epochs,
        patience=dl_patience,
        grad_clip_norm=dl_grad_clip,
        use_early_stopping=True,
        seed=dl_seed,
    )
    lstm_model.fit(X_seq_train, y_seq_train, X_seq_val, y_seq_val)
    probs_all_models[5] = lstm_model.predict_proba(X_seq_target)[0]

    # 7. Tabular MLP (PyTorch CPU, 1 seed cố định, StandardScaler fit chỉ trên phần train nội bộ)
    mlp_params = hyperparams["Tabular MLP"]
    X_mlp_train = feature_dataset.X[min_history:internal_train_end]
    y_mlp_train = y_history[min_history:internal_train_end]
    X_mlp_val = feature_dataset.X[internal_train_end:history_len]
    y_mlp_val = y_history[internal_train_end:history_len]

    mlp_model = TabularMLPModel(
        hidden_size=int(mlp_params["hidden_size"]),
        num_hidden_layers=int(mlp_params["num_hidden_layers"]),
        dropout=float(mlp_params["dropout"]),
        weight_decay=float(mlp_params["weight_decay"]),
        lr=float(mlp_params["lr"]),
        batch_size=dl_batch_size,
        max_epochs=dl_max_epochs,
        patience=dl_patience,
        grad_clip_norm=dl_grad_clip,
        use_early_stopping=True,
        seed=dl_seed,
    )
    mlp_model.fit(X_mlp_train, y_mlp_train, X_mlp_val, y_mlp_val)
    probs_all_models[6] = mlp_model.predict_proba(X_target_row)[0]

    # Chọn Top-6 (dạng 1-indexed từ 1..45, sắp xếp tăng dần) cho từng mô hình
    top6_picks = np.empty((len(WALKFORWARD_MODEL_NAMES), K_DRAWN), dtype=np.int16)
    for model_index in range(len(WALKFORWARD_MODEL_NAMES)):
        prob_row = probs_all_models[model_index : model_index + 1]
        picked_zero_based = select_top_k(
            prob_row,
            k=K_DRAWN,
            seed=seed + step_seed_offset * 100 + model_index,
        )[0]
        picked_one_based = sorted(int(index) + 1 for index in picked_zero_based)
        top6_picks[model_index] = np.asarray(picked_one_based, dtype=np.int16)

    return probs_all_models, top6_picks


def run_walkforward_loop(
    draws_df: pd.DataFrame,
    y_all: np.ndarray,
    hyperparams: dict[str, dict[str, Any]],
    n_walkforward_draws: int = 100,
    rolling_windows: Sequence[int] = (10, 30, 50, 100),
    min_history: int = 100,
    low_max_number: int = 22,
    dl_settings: dict[str, Any] | None = None,
    seed: int = 42,
    torch_num_threads: int = 4,
    progress_every: int = 10,
) -> dict[str, Any]:
    """Chạy vòng lặp cuốn chiếu 100 lượt (lùi 100, 99, ..., 1) trên CPU và gom toàn bộ kết quả."""
    total_draws = len(y_all)
    start_draw_index = total_draws - int(n_walkforward_draws)
    if start_draw_index <= min_history:
        raise ValueError(
            f"start_draw_index ({start_draw_index}) must be > min_history ({min_history})"
        )

    # Khóa số luồng PyTorch giúp mạng nhỏ chạy ổn định và nhanh hơn trên CPU Windows
    previous_threads = torch.get_num_threads()
    if torch_num_threads >= 1:
        torch.set_num_threads(int(torch_num_threads))

    n_models = len(WALKFORWARD_MODEL_NAMES)
    all_probs = np.empty((n_walkforward_draws, n_models, N_NUMBERS), dtype=np.float64)
    all_top6 = np.empty((n_walkforward_draws, n_models, K_DRAWN), dtype=np.int16)
    all_y_true = np.empty((n_walkforward_draws, N_NUMBERS), dtype=np.int8)
    draw_ids: list[str] = []
    dates: list[str] = []
    step_backs: list[int] = []

    loop_start_time = time.perf_counter()
    try:
        for step_idx in range(n_walkforward_draws):
            draw_index = start_draw_index + step_idx
            step_back = n_walkforward_draws - step_idx  # 100, 99, ..., 1

            # Cắt lịch sử CHỈ đến trước kỳ draw_index (0 .. draw_index - 1)
            history_labels = y_all[:draw_index]

            step_probs, step_top6 = fit_predict_one_walkforward_step(
                history_labels=history_labels,
                hyperparams=hyperparams,
                rolling_windows=rolling_windows,
                min_history=min_history,
                low_max_number=low_max_number,
                dl_settings=dl_settings,
                seed=seed,
                step_seed_offset=step_idx,
            )

            all_probs[step_idx] = step_probs
            all_top6[step_idx] = step_top6
            all_y_true[step_idx] = y_all[draw_index]
            draw_ids.append(str(draws_df["draw_id"].iloc[draw_index]))
            dates.append(str(draws_df["date"].iloc[draw_index]))
            step_backs.append(step_back)

            completed = step_idx + 1
            if completed == 1 or completed % progress_every == 0 or completed == n_walkforward_draws:
                elapsed_sec = time.perf_counter() - loop_start_time
                avg_sec_per_step = elapsed_sec / completed
                eta_sec = avg_sec_per_step * (n_walkforward_draws - completed)
                print(
                    f"  [Walk-Forward {completed:3d}/{n_walkforward_draws}] "
                    f"step_back={step_back:3d} | draw=#{draw_ids[-1]} ({dates[-1]}) | "
                    f"elapsed={elapsed_sec:6.1f}s | ETA={eta_sec:5.1f}s",
                    flush=True,
                )
    finally:
        torch.set_num_threads(previous_threads)

    total_loop_sec = time.perf_counter() - loop_start_time
    return {
        "probs": all_probs,
        "top6_picks": all_top6,
        "y_true": all_y_true,
        "draw_ids": np.asarray(draw_ids),
        "dates": np.asarray(dates),
        "step_backs": np.asarray(step_backs, dtype=np.int32),
        "model_names": np.asarray(WALKFORWARD_MODEL_NAMES),
        "start_draw_index": int(start_draw_index),
        "loop_runtime_sec": float(total_loop_sec),
    }


def save_walkforward_cache(cache_path: Path, wf_data: dict[str, Any]) -> None:
    """Lưu toàn bộ mảng xác suất và Top-6 của 100 lượt Walk-Forward ra tệp .npz."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        probs=wf_data["probs"],
        top6_picks=wf_data["top6_picks"],
        y_true=wf_data["y_true"],
        draw_ids=wf_data["draw_ids"],
        dates=wf_data["dates"],
        step_backs=wf_data["step_backs"],
        model_names=wf_data["model_names"],
        start_draw_index=np.asarray([wf_data["start_draw_index"]], dtype=np.int32),
        loop_runtime_sec=np.asarray([wf_data.get("loop_runtime_sec", 0.0)], dtype=np.float64),
    )


def load_walkforward_cache(cache_path: Path) -> dict[str, Any]:
    """Nạp lại tệp bộ nhớ đệm walkforward_100_probs.npz."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Walk-forward cache file not found: {cache_path}")
    archive = np.load(cache_path, allow_pickle=False)
    return {
        "probs": archive["probs"].astype(np.float64),
        "top6_picks": archive["top6_picks"].astype(np.int16),
        "y_true": archive["y_true"].astype(np.int8),
        "draw_ids": archive["draw_ids"].astype(str),
        "dates": archive["dates"].astype(str),
        "step_backs": archive["step_backs"].astype(np.int32),
        "model_names": archive["model_names"].astype(str),
        "start_draw_index": int(archive["start_draw_index"][0]),
        "loop_runtime_sec": float(archive["loop_runtime_sec"][0]),
    }


def compute_vote_matrix(top6_picks: np.ndarray) -> np.ndarray:
    """Đếm số phiếu bầu (0..M) cho từng quả bóng trong 45 bóng ở mỗi kỳ quay.

    `top6_picks` có kích thước `(N, M, 6)` chứa số bóng 1-indexed từ 1 đến 45.
    Trả về ma trận nguyên `(N, 45)` trong đó cột `ball - 1` là số mô hình chọn bóng `ball`.
    """
    picks_array = np.asarray(top6_picks, dtype=np.int64)
    if picks_array.ndim != 3:
        raise ValueError(f"Expected top6_picks shape (N, M, 6), got {picks_array.shape}")

    n_draws, n_models, k_picks = picks_array.shape
    votes_matrix = np.zeros((n_draws, N_NUMBERS), dtype=np.int64)

    for draw_idx in range(n_draws):
        for model_idx in range(n_models):
            for pick_pos in range(k_picks):
                ball_number = int(picks_array[draw_idx, model_idx, pick_pos])
                if ball_number < 1 or ball_number > N_NUMBERS:
                    raise ValueError(f"Invalid ball number {ball_number} in top6_picks.")
                votes_matrix[draw_idx, ball_number - 1] += 1

    return votes_matrix


def select_top_k_by_votes(
    votes_matrix: np.ndarray,
    mean_probs: np.ndarray,
    special_masks: np.ndarray | None = None,
    mode: str = "pure",
    score_bonus: float = 0.5,
    k: int = K_DRAWN,
) -> np.ndarray:
    """Chọn đúng `k` quả bóng mỗi kỳ theo phiếu bầu Votes (thuần, tie-break hoặc cộng điểm).

    Các chế độ hỗ trợ:
    - `mode="pure"`: sắp xếp giảm dần theo `votes`, phá đồng hạng theo `mean_probs` giảm dần,
      sau đó số bóng nhỏ hơn (100% tất định).
    - `mode="tiebreak"`: sắp xếp giảm dần theo `votes`, đồng hạng thì ưu tiên bóng nằm trong
      `special_masks`, tiếp đến `mean_probs` giảm dần, rồi số bóng nhỏ hơn.
    - `mode="weighted"`: tính `score = votes + score_bonus * I(ball in set)`, sắp xếp giảm dần
      theo `score`, đồng hạng thì theo `mean_probs` giảm dần, rồi số bóng nhỏ hơn.
    """
    n_draws = votes_matrix.shape[0]
    selected_mask = np.zeros((n_draws, N_NUMBERS), dtype=bool)

    for draw_idx in range(n_draws):
        candidates: list[tuple[float, ...]] = []
        for ball_index in range(N_NUMBERS):
            ball_votes = float(votes_matrix[draw_idx, ball_index])
            ball_mean_prob = float(mean_probs[draw_idx, ball_index])
            in_special_set = 0.0
            if special_masks is not None and bool(special_masks[draw_idx, ball_index]):
                in_special_set = 1.0

            if mode == "pure":
                sort_key = (-ball_votes, -ball_mean_prob, float(ball_index))
            elif mode == "tiebreak":
                sort_key = (-ball_votes, -in_special_set, -ball_mean_prob, float(ball_index))
            elif mode == "weighted":
                combined_score = ball_votes + float(score_bonus) * in_special_set
                sort_key = (-combined_score, -ball_mean_prob, float(ball_index))
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            candidates.append(sort_key)

        candidates.sort()
        for rank_idx in range(k):
            chosen_ball_index = int(candidates[rank_idx][-1])
            selected_mask[draw_idx, chosen_ball_index] = True

    return selected_mask


def compute_special_sets_for_walkforward(
    y_all: np.ndarray,
    start_draw_index: int,
    n_walkforward_draws: int,
    special_sets_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Tính 5 tập số đặc biệt nhân quả tại từng kỳ `t` trong 100 lượt cuốn chiếu (chỉ nhìn `Y[:t]`)."""
    hot_window = int(special_sets_config.get("hot_window", 30))
    hot_top_n = int(special_sets_config.get("hot_top_n", 12))
    recent_window = int(special_sets_config.get("recent_window", 3))
    cold_window = int(special_sets_config.get("cold_window", 30))
    cold_top_n = int(special_sets_config.get("cold_top_n", 12))
    gan_top_n = int(special_sets_config.get("gan_top_n", 12))
    gan_threshold = int(special_sets_config.get("gan_threshold", 10))

    special_sets_list: list[dict[str, Any]] = []
    for step_idx in range(n_walkforward_draws):
        draw_index = start_draw_index + step_idx
        history_only = y_all[:draw_index]
        sets_for_draw = compute_special_number_sets(
            history_labels=history_only,
            hot_window=hot_window,
            hot_top_n=hot_top_n,
            recent_window=recent_window,
            cold_window=cold_window,
            cold_top_n=cold_top_n,
            gan_top_n=gan_top_n,
            gan_threshold=gan_threshold,
        )
        special_sets_list.append(sets_for_draw)

    return special_sets_list


def build_walkforward_records_dataframe(
    wf_data: dict[str, Any],
    special_sets_per_draw: list[dict[str, Any]],
) -> pd.DataFrame:
    """Tạo bảng 100 bản ghi chi tiết (walkforward_100_records.csv) theo đúng mô tả của giảng viên."""
    probs = wf_data["probs"]
    top6_picks = wf_data["top6_picks"]
    y_true = wf_data["y_true"]
    draw_ids = wf_data["draw_ids"]
    dates = wf_data["dates"]
    step_backs = wf_data["step_backs"]
    model_names = [str(name) for name in wf_data["model_names"]]

    votes_matrix = compute_vote_matrix(top6_picks)
    mean_probs = probs.mean(axis=1)
    votes_top6_mask = select_top_k_by_votes(votes_matrix, mean_probs, mode="pure", k=K_DRAWN)

    model_slugs = [
        "freq",
        "markov",
        "lr",
        "rf",
        "lgbm",
        "lstm",
        "mlp",
    ]

    records: list[dict[str, Any]] = []
    n_draws = len(y_true)
    for step_idx in range(n_draws):
        actual_balls = mask_to_ball_numbers(y_true[step_idx] > 0)
        actual_set = set(actual_balls)

        row_dict: dict[str, Any] = {
            "step_back": int(step_backs[step_idx]),
            "draw_id": str(draw_ids[step_idx]),
            "date": str(dates[step_idx]),
            "actual_numbers": format_ball_list(actual_balls),
        }

        # Dự báo Top-6 và số bóng trúng của từng mô hình trong 7 mô hình
        for model_idx, slug in enumerate(model_slugs):
            if model_idx >= len(model_names):
                break
            model_balls = [int(number) for number in top6_picks[step_idx, model_idx]]
            model_hits = len(actual_set.intersection(model_balls))
            row_dict[f"pred_{slug}"] = format_ball_list(model_balls)
            row_dict[f"hits_{slug}"] = model_hits

        # Tổng hợp theo Votes
        votes_ge3_balls = mask_to_ball_numbers(votes_matrix[step_idx] >= 3)
        votes_ge3_hits = len(actual_set.intersection(votes_ge3_balls))
        votes_top6_balls = mask_to_ball_numbers(votes_top6_mask[step_idx])
        votes_top6_hits = len(actual_set.intersection(votes_top6_balls))

        row_dict["votes_ge_3"] = format_ball_list(votes_ge3_balls)
        row_dict["votes_ge_3_count"] = len(votes_ge3_balls)
        row_dict["votes_ge_3_hits"] = votes_ge3_hits
        row_dict["votes_top6"] = format_ball_list(votes_top6_balls)
        row_dict["votes_top6_hits"] = votes_top6_hits

        # Các tập số đặc biệt nhân quả tại kỳ quay t (chỉ dùng lịch sử 0..t-1)
        sets_t = special_sets_per_draw[step_idx]
        row_dict["set_hot"] = format_ball_list(sets_t["hot"])
        row_dict["set_recent"] = format_ball_list(sets_t["recent"])
        row_dict["set_cold"] = format_ball_list(sets_t["cold"])
        row_dict["set_gan"] = format_ball_list(sets_t["gan"])
        row_dict["set_gan_ge_10"] = format_ball_list(sets_t["gan_ge_10"])

        records.append(row_dict)

    return pd.DataFrame(records)


def evaluate_selection_mask(
    strategy_name: str,
    strategy_tier: str,
    strategy_group: str,
    selected_mask: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Đánh giá một chiến lược dự báo theo thước đo chính: Tổng trúng / Tổng dự báo (%).

    Khoảng tin cậy 95% và p-value được tính theo cụm từng kỳ quay (draw-level cluster bootstrap)
    để phản ánh đúng cấu trúc tương quan nội kỳ của phân phối siêu bội, đồng thời bổ sung
    p-value nhị thức hai phía (exact binomial test) so với mốc lý thuyết p0 = 6/45 = 13.3333%.
    """
    mask_bool = np.asarray(selected_mask, dtype=bool)
    true_bool = np.asarray(y_true, dtype=np.int8) > 0

    if mask_bool.shape != true_bool.shape:
        raise ValueError(f"Shape mismatch: mask={mask_bool.shape} vs y_true={true_bool.shape}")

    n_draws = mask_bool.shape[0]
    preds_per_draw = mask_bool.sum(axis=1).astype(np.int64)
    hits_per_draw = (mask_bool & true_bool).sum(axis=1).astype(np.int64)

    total_predictions = int(preds_per_draw.sum())
    total_hits = int(hits_per_draw.sum())
    active_draws = int(np.sum(preds_per_draw > 0))
    avg_preds_per_draw = float(preds_per_draw.mean())
    avg_hits_per_draw = float(hits_per_draw.mean())
    hit_rate_ge_3_pct = float(np.mean(hits_per_draw >= 3) * 100.0)

    if total_predictions == 0:
        return {
            "strategy_name": strategy_name,
            "tier": strategy_tier,
            "group": strategy_group,
            "n_draws": int(n_draws),
            "active_draws": 0,
            "total_hits": 0,
            "total_predictions": 0,
            "avg_preds_per_draw": 0.0,
            "avg_hits_per_draw": 0.0,
            "hit_rate_ge_3_pct": 0.0,
            "hit_precision": float("nan"),
            "hit_precision_pct": float("nan"),
            "delta_vs_uniform_pct": float("nan"),
            "precision_ci_low_pct": float("nan"),
            "precision_ci_high_pct": float("nan"),
            "p_value_binom": 1.0,
            "p_value_bootstrap": 1.0,
        }

    hit_precision = float(total_hits / total_predictions)
    hit_precision_pct = hit_precision * 100.0
    delta_vs_uniform_pct = (hit_precision - UNIFORM_PROB) * 100.0

    # 1. Kiểm định nhị thức hai phía so với mốc ngẫu nhiên đều p0 = 6/45
    binom_result = stats.binomtest(
        k=total_hits,
        n=total_predictions,
        p=UNIFORM_PROB,
        alternative="two-sided",
    )
    p_value_binom = float(binom_result.pvalue)

    # 2. Bootstrap 95% CI lấy mẫu lặp lại theo 100 kỳ quay (cluster bootstrap)
    random_generator = np.random.default_rng(seed)
    resample_indices = random_generator.integers(0, n_draws, size=(n_bootstrap, n_draws))
    boot_hits_totals = hits_per_draw[resample_indices].sum(axis=1)
    boot_preds_totals = preds_per_draw[resample_indices].sum(axis=1)

    valid_boot_mask = boot_preds_totals > 0
    if np.any(valid_boot_mask):
        boot_precisions_pct = (
            boot_hits_totals[valid_boot_mask] / boot_preds_totals[valid_boot_mask]
        ) * 100.0
        ci_low_pct, ci_high_pct = np.quantile(boot_precisions_pct, [0.025, 0.975])
    else:
        ci_low_pct, ci_high_pct = float("nan"), float("nan")

    # 3. Bootstrap hai phía kiểm định H0: E[hits_t - (6/45) * preds_t] = 0
    excess_hits_per_draw = hits_per_draw.astype(np.float64) - UNIFORM_PROB * preds_per_draw.astype(
        np.float64
    )
    boot_excess_result = paired_bootstrap_mean_diff(
        excess_hits_per_draw,
        n_bootstrap=n_bootstrap,
        ci=0.95,
        seed=seed + 17,
    )
    p_value_bootstrap = float(boot_excess_result["p_value_bootstrap"])

    return {
        "strategy_name": strategy_name,
        "tier": strategy_tier,
        "group": strategy_group,
        "n_draws": int(n_draws),
        "active_draws": active_draws,
        "total_hits": total_hits,
        "total_predictions": total_predictions,
        "avg_preds_per_draw": avg_preds_per_draw,
        "avg_hits_per_draw": avg_hits_per_draw,
        "hit_rate_ge_3_pct": hit_rate_ge_3_pct,
        "hit_precision": hit_precision,
        "hit_precision_pct": hit_precision_pct,
        "delta_vs_uniform_pct": delta_vs_uniform_pct,
        "precision_ci_low_pct": float(ci_low_pct),
        "precision_ci_high_pct": float(ci_high_pct),
        "p_value_binom": p_value_binom,
        "p_value_bootstrap": p_value_bootstrap,
    }


def build_all_strategy_masks(
    probs: np.ndarray,
    top6_picks: np.ndarray,
    special_sets_per_draw: list[dict[str, Any]],
    model_names: Sequence[str],
    vote_thresholds: Sequence[int] = (2, 3, 4, 5),
    score_bonus: float = 0.5,
) -> list[dict[str, Any]]:
    """Xây dựng mặt nạ lựa chọn `(N, 45)` cho toàn bộ Tầng 1, Tầng 2 và Tầng 4."""
    n_draws = probs.shape[0]
    votes_matrix = compute_vote_matrix(top6_picks)
    mean_probs = probs.mean(axis=1)

    # Xếp mặt nạ của từng tập số đặc biệt thành mảng 2D kích thước (N, 45)
    set_mask_arrays: dict[str, np.ndarray] = {}
    for set_key in ("hot", "recent", "cold", "gan", "gan_ge_10", "not_cold"):
        rows = [special_sets_per_draw[i]["masks"][set_key] for i in range(n_draws)]
        set_mask_arrays[set_key] = np.vstack(rows).astype(bool)

    strategies: list[dict[str, Any]] = []

    # --- Tầng 1: 7 mô hình đơn lẻ (mỗi mô hình chọn Top-6) ---
    for model_idx, model_name in enumerate(model_names):
        single_mask = np.zeros((n_draws, N_NUMBERS), dtype=bool)
        for draw_idx in range(n_draws):
            for ball_number in top6_picks[draw_idx, model_idx]:
                single_mask[draw_idx, int(ball_number) - 1] = True
        strategies.append(
            {
                "strategy_name": str(model_name),
                "tier": "Tier 1: Single Model",
                "group": "Single Model",
                "mask": single_mask,
            }
        )

    # --- Tầng 2: Combine thuần theo Votes ---
    votes_top6_mask = select_top_k_by_votes(votes_matrix, mean_probs, mode="pure", k=K_DRAWN)
    strategies.append(
        {
            "strategy_name": "Votes Top-6",
            "tier": "Tier 2: Pure Votes",
            "group": "Pure Votes",
            "mask": votes_top6_mask,
        }
    )
    for threshold in vote_thresholds:
        threshold_int = int(threshold)
        strategies.append(
            {
                "strategy_name": f"Votes >= {threshold_int}",
                "tier": "Tier 2: Pure Votes",
                "group": "Pure Votes",
                "mask": (votes_matrix >= threshold_int),
            }
        )

    # --- Tầng 4A: Nhóm lọc (Filter: Votes >= k AND Special Set) ---
    filter_specs = [
        ("Votes >= 3 AND Hot", 3, "hot"),
        ("Votes >= 3 AND Recent", 3, "recent"),
        ("Votes >= 3 AND Gan", 3, "gan"),
        ("Votes >= 3 AND NOT Cold", 3, "not_cold"),
        ("Votes >= 2 AND Hot", 2, "hot"),
        ("Votes >= 2 AND Recent", 2, "recent"),
        ("Votes >= 2 AND Gan", 2, "gan"),
    ]
    for label, threshold_val, set_key in filter_specs:
        filter_mask = (votes_matrix >= threshold_val) & set_mask_arrays[set_key]
        strategies.append(
            {
                "strategy_name": label,
                "tier": "Tier 4: Votes + Special Sets",
                "group": "Votes + Sets (Filter)",
                "mask": filter_mask,
            }
        )

    # --- Tầng 4B: Nhóm phá đồng hạng (Tie-break Votes Top-6 bằng tập đặc biệt) ---
    tiebreak_specs = [
        ("Votes Top-6 (Tie-break Hot)", "hot"),
        ("Votes Top-6 (Tie-break Recent)", "recent"),
        ("Votes Top-6 (Tie-break Gan)", "gan"),
    ]
    for label, set_key in tiebreak_specs:
        tb_mask = select_top_k_by_votes(
            votes_matrix=votes_matrix,
            mean_probs=mean_probs,
            special_masks=set_mask_arrays[set_key],
            mode="tiebreak",
            k=K_DRAWN,
        )
        strategies.append(
            {
                "strategy_name": label,
                "tier": "Tier 4: Votes + Special Sets",
                "group": "Votes + Sets (Tie-break)",
                "mask": tb_mask,
            }
        )

    # --- Tầng 4C: Nhóm cộng điểm (Score = Votes + bonus * I(in Set), lấy Top-6) ---
    weighted_specs = [
        (f"Score: Votes + {score_bonus:g}*Hot (Top-6)", "hot"),
        (f"Score: Votes + {score_bonus:g}*Recent (Top-6)", "recent"),
        (f"Score: Votes + {score_bonus:g}*Gan (Top-6)", "gan"),
        (f"Score: Votes + {score_bonus:g}*NOT Cold (Top-6)", "not_cold"),
    ]
    for label, set_key in weighted_specs:
        weighted_mask = select_top_k_by_votes(
            votes_matrix=votes_matrix,
            mean_probs=mean_probs,
            special_masks=set_mask_arrays[set_key],
            mode="weighted",
            score_bonus=score_bonus,
            k=K_DRAWN,
        )
        strategies.append(
            {
                "strategy_name": label,
                "tier": "Tier 4: Votes + Special Sets",
                "group": "Votes + Sets (Weighted Score)",
                "mask": weighted_mask,
            }
        )

    return strategies


def evaluate_strategy_suite(
    strategies: list[dict[str, Any]],
    y_true: np.ndarray,
    n_bootstrap: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Chấm điểm toàn bộ danh sách chiến lược và áp dụng hiệu chỉnh đa kiểm định Holm-Bonferroni."""
    rows: list[dict[str, Any]] = []
    for idx, strategy in enumerate(strategies):
        metrics = evaluate_selection_mask(
            strategy_name=strategy["strategy_name"],
            strategy_tier=strategy["tier"],
            strategy_group=strategy["group"],
            selected_mask=strategy["mask"],
            y_true=y_true,
            n_bootstrap=n_bootstrap,
            seed=seed + idx * 31,
        )
        rows.append(metrics)

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return summary_df

    p_binom_adj = holm_bonferroni_correction(summary_df["p_value_binom"].to_numpy())
    p_boot_adj = holm_bonferroni_correction(summary_df["p_value_bootstrap"].to_numpy())
    summary_df["p_value_binom_holm"] = p_binom_adj
    summary_df["p_value_bootstrap_holm"] = p_boot_adj

    # Chiến lược chỉ được xem là vượt trội có ý nghĩa khi tỷ lệ trúng > 6/45 và p_holm < alpha
    beats_uniform: list[bool] = []
    for _, row in summary_df.iterrows():
        is_higher = (not pd.isna(row["delta_vs_uniform_pct"])) and (row["delta_vs_uniform_pct"] > 0.0)
        is_sig = (row["p_value_bootstrap_holm"] < alpha) and (row["p_value_binom_holm"] < alpha)
        beats_uniform.append(bool(is_higher and is_sig))
    summary_df["significantly_beats_uniform"] = beats_uniform

    return summary_df


def analyze_special_sets_and_crosstab(
    votes_matrix: np.ndarray,
    special_sets_per_draw: list[dict[str, Any]],
    y_true: np.ndarray,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân tích Tầng 3: hiệu năng riêng từng tập số đặc biệt & bảng chéo 2 chiều (Votes x Sets)."""
    n_draws = y_true.shape[0]
    true_bool = np.asarray(y_true, dtype=np.int8) > 0

    set_specs = [
        ("Hot (Top-12, W=30)", "hot"),
        ("Recent (W=3)", "recent"),
        ("Cold (Bottom-12, W=30)", "cold"),
        ("Gan (Top-12)", "gan"),
        ("Gan >= 10", "gan_ge_10"),
        ("NOT Cold", "not_cold"),
    ]

    set_mask_arrays: dict[str, np.ndarray] = {"All Balls": np.ones((n_draws, N_NUMBERS), dtype=bool)}
    for set_label, set_key in set_specs:
        rows = [special_sets_per_draw[i]["masks"][set_key] for i in range(n_draws)]
        set_mask_arrays[set_label] = np.vstack(rows).astype(bool)

    # 3A. Đánh giá riêng lẻ từng tập số đặc biệt
    standalone_rows: list[dict[str, Any]] = []
    for idx, (set_label, _) in enumerate(set_specs):
        metrics = evaluate_selection_mask(
            strategy_name=set_label,
            strategy_tier="Tier 3: Special Sets Standalone",
            strategy_group="Special Set",
            selected_mask=set_mask_arrays[set_label],
            y_true=y_true,
            n_bootstrap=n_bootstrap,
            seed=seed + 500 + idx * 19,
        )
        metrics["analysis_type"] = "standalone_set"
        metrics["vote_bucket"] = "All Votes"
        metrics["special_set"] = set_label
        standalone_rows.append(metrics)

    standalone_df = pd.DataFrame(standalone_rows)
    standalone_df["p_value_binom_holm"] = holm_bonferroni_correction(
        standalone_df["p_value_binom"].to_numpy()
    )
    standalone_df["p_value_bootstrap_holm"] = holm_bonferroni_correction(
        standalone_df["p_value_bootstrap"].to_numpy()
    )

    # 3B. Bảng phân tích chéo 2 chiều: Mức Votes in {0, 1, 2, 3, >=4} x Tập số đặc biệt
    vote_buckets: list[tuple[str, np.ndarray]] = [
        ("Votes = 0", votes_matrix == 0),
        ("Votes = 1", votes_matrix == 1),
        ("Votes = 2", votes_matrix == 2),
        ("Votes = 3", votes_matrix == 3),
        ("Votes >= 4", votes_matrix >= 4),
    ]
    crosstab_sets = ["All Balls"] + [label for label, _ in set_specs]

    crosstab_rows: list[dict[str, Any]] = []
    for bucket_label, bucket_mask in vote_buckets:
        for set_label in crosstab_sets:
            cell_mask = bucket_mask & set_mask_arrays[set_label]
            total_preds = int(cell_mask.sum())
            total_hits = int((cell_mask & true_bool).sum())

            if total_preds > 0:
                precision_pct = (total_hits / total_preds) * 100.0
                delta_pct = precision_pct - UNIFORM_PROB * 100.0
                p_binom = float(
                    stats.binomtest(
                        k=total_hits,
                        n=total_preds,
                        p=UNIFORM_PROB,
                        alternative="two-sided",
                    ).pvalue
                )
            else:
                precision_pct = float("nan")
                delta_pct = float("nan")
                p_binom = 1.0

            crosstab_rows.append(
                {
                    "analysis_type": "votes_x_set_crosstab",
                    "vote_bucket": bucket_label,
                    "special_set": set_label,
                    "total_hits": total_hits,
                    "total_predictions": total_preds,
                    "hit_precision_pct": precision_pct,
                    "delta_vs_uniform_pct": delta_pct,
                    "p_value_binom": p_binom,
                }
            )

    crosstab_df = pd.DataFrame(crosstab_rows)
    return standalone_df, crosstab_df


def run_split50_generalization_check(
    strategies: list[dict[str, Any]],
    y_true: np.ndarray,
    split_draws: int = 50,
    min_preds_for_selection: int = 100,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Kiểm chứng tách đôi 50/50 theo thời gian để chống Data Snooping (tự lừa mình khi chọn luật).

    - Nửa đầu (lượt 1..50): đánh giá toàn bộ chiến lược và CHỌN KHÓA CỨNG:
      (a) Mô hình đơn lẻ tốt nhất trên 50 lượt đầu,
      (b) Luật cố định `Votes Top-6`,
      (c) Chiến lược `Votes + Tập đặc biệt` tốt nhất có ít nhất `min_preds_for_selection` dự báo.
    - Nửa sau (lượt 51..100): mang nguyên các luật đã khóa sang chấm độc lập đúng 1 lần.
    """
    n_draws = y_true.shape[0]
    if split_draws <= 0 or split_draws >= n_draws:
        raise ValueError(f"split_draws ({split_draws}) must be in (0, {n_draws})")

    y_first = y_true[:split_draws]
    y_second = y_true[split_draws:]

    first_half_rows: list[dict[str, Any]] = []
    second_half_rows: list[dict[str, Any]] = []

    for idx, strategy in enumerate(strategies):
        mask_first = strategy["mask"][:split_draws]
        mask_second = strategy["mask"][split_draws:]

        metrics_first = evaluate_selection_mask(
            strategy_name=strategy["strategy_name"],
            strategy_tier=strategy["tier"],
            strategy_group=strategy["group"],
            selected_mask=mask_first,
            y_true=y_first,
            n_bootstrap=n_bootstrap,
            seed=seed + 1000 + idx * 13,
        )
        metrics_second = evaluate_selection_mask(
            strategy_name=strategy["strategy_name"],
            strategy_tier=strategy["tier"],
            strategy_group=strategy["group"],
            selected_mask=mask_second,
            y_true=y_second,
            n_bootstrap=n_bootstrap,
            seed=seed + 2000 + idx * 13,
        )
        first_half_rows.append(metrics_first)
        second_half_rows.append(metrics_second)

    first_df = pd.DataFrame(first_half_rows)
    second_df = pd.DataFrame(second_half_rows)

    # Ghép thành bảng đối chiếu First-50 vs Last-50 cho toàn bộ chiến lược
    comparison_rows: list[dict[str, Any]] = []
    for idx in range(len(strategies)):
        row_first = first_df.iloc[idx]
        row_second = second_df.iloc[idx]
        comparison_rows.append(
            {
                "strategy_name": str(row_first["strategy_name"]),
                "tier": str(row_first["tier"]),
                "group": str(row_first["group"]),
                "first50_hits": int(row_first["total_hits"]),
                "first50_preds": int(row_first["total_predictions"]),
                "first50_precision_pct": float(row_first["hit_precision_pct"]),
                "first50_ci_low_pct": float(row_first["precision_ci_low_pct"]),
                "first50_ci_high_pct": float(row_first["precision_ci_high_pct"]),
                "last50_hits": int(row_second["total_hits"]),
                "last50_preds": int(row_second["total_predictions"]),
                "last50_precision_pct": float(row_second["hit_precision_pct"]),
                "last50_ci_low_pct": float(row_second["precision_ci_low_pct"]),
                "last50_ci_high_pct": float(row_second["precision_ci_high_pct"]),
                "last50_p_binom": float(row_second["p_value_binom"]),
                "last50_p_bootstrap": float(row_second["p_value_bootstrap"]),
                "generalization_drop_pct": float(
                    row_second["hit_precision_pct"] - row_first["hit_precision_pct"]
                ),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)

    # 1. Chọn mô hình đơn lẻ tốt nhất trên 50 lượt đầu
    single_candidates = comparison_df[comparison_df["tier"] == "Tier 1: Single Model"]
    best_single_row = single_candidates.sort_values(
        by=["first50_precision_pct", "first50_hits"], ascending=[False, False]
    ).iloc[0]

    # 2. Lấy chiến lược cố định Votes Top-6
    votes_top6_row = comparison_df[comparison_df["strategy_name"] == "Votes Top-6"].iloc[0]

    # 3. Chọn chiến lược Votes + Tập đặc biệt tốt nhất trên 50 lượt đầu (đủ tối thiểu min_preds_for_selection)
    tier4_candidates = comparison_df[
        (comparison_df["tier"] == "Tier 4: Votes + Special Sets")
        & (comparison_df["first50_preds"] >= int(min_preds_for_selection))
    ]
    if tier4_candidates.empty:
        # Phòng hờ cho tập nhỏ trong unit test: nới lỏng điều kiện tối thiểu nếu không có luật nào đạt ngưỡng
        tier4_candidates = comparison_df[
            (comparison_df["tier"] == "Tier 4: Votes + Special Sets")
            & (comparison_df["first50_preds"] > 0)
        ]
    best_tier4_row = tier4_candidates.sort_values(
        by=["first50_precision_pct", "first50_hits"], ascending=[False, False]
    ).iloc[0]

    # Tương tự chọn thêm chiến lược Pure Votes tốt nhất trên 50 lượt đầu có đủ mẫu
    tier2_candidates = comparison_df[
        (comparison_df["tier"] == "Tier 2: Pure Votes")
        & (comparison_df["first50_preds"] >= int(min_preds_for_selection))
    ]
    if tier2_candidates.empty:
        tier2_candidates = comparison_df[
            (comparison_df["tier"] == "Tier 2: Pure Votes")
            & (comparison_df["first50_preds"] > 0)
        ]
    best_tier2_row = tier2_candidates.sort_values(
        by=["first50_precision_pct", "first50_hits"], ascending=[False, False]
    ).iloc[0]

    return {
        "split_first_draws": int(split_draws),
        "split_last_draws": int(n_draws - split_draws),
        "min_preds_for_selection": int(min_preds_for_selection),
        "locked_best_single_model": best_single_row.to_dict(),
        "locked_votes_top6": votes_top6_row.to_dict(),
        "locked_best_pure_votes": best_tier2_row.to_dict(),
        "locked_best_votes_plus_sets": best_tier4_row.to_dict(),
        "all_strategies_split50": comparison_rows,
    }
