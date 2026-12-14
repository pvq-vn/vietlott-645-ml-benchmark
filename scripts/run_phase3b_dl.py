"""Kịch bản chạy Giai đoạn 3B: Huấn luyện, tinh chỉnh và đánh giá mô hình Học sâu PyTorch trên CPU."""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    THEORETICAL_AVG_HITS_AT_6,
    THEORETICAL_HIT_RATE_GE_3,
    THEORETICAL_UNIFORM_LOG_LOSS,
    load_config,
    resolve_path,
)
from src.data.preprocess import load_processed_dataset
from src.evaluation.metrics import compute_log_loss, evaluate_predictions, theoretical_reference_metrics
from src.evaluation.pipeline import (
    evaluate_model_splits,
    persist_phase_results,
    results_to_dataframe,
    save_prediction_artifact,
)
from src.evaluation.split import ChronologicalSplit, create_chronological_split
from src.features.builder import build_causal_features
from src.models.dl_models import (
    SequenceLSTMModel,
    TabularMLPModel,
    build_causal_sequence_windows,
)


def prepare_lstm_splits(
    y_all: np.ndarray,
    split: ChronologicalSplit,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo sẵn bộ 3 mảng cửa sổ trượt (Train, Val, Test) nhân quả cho một window_size."""
    X_train_seq = build_causal_sequence_windows(y_all, window_size, split.min_history, split.train_end)
    X_val_seq = build_causal_sequence_windows(y_all, window_size, split.val_start, split.val_end)
    X_test_seq = build_causal_sequence_windows(y_all, window_size, split.test_start, split.test_end)
    return X_train_seq, X_val_seq, X_test_seq


def tune_sequence_lstm(
    y_all: np.ndarray,
    split: ChronologicalSplit,
    dl_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Dò lưới siêu tham số gọn cho Sequence LSTM và chọn cấu hình tốt nhất theo Val Log Loss."""
    lstm_config = dl_config["lstm"]
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]

    # Tạo sẵn cửa sổ chuỗi cho từng độ dài W để tránh cắt lặp lại nhiều lần
    cached_windows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for window_size in lstm_config["window_size_grid"]:
        window_int = int(window_size)
        cached_windows[window_int] = prepare_lstm_splits(y_all, split, window_int)

    combinations = list(
        itertools.product(
            lstm_config["window_size_grid"],
            lstm_config["hidden_size_grid"],
            lstm_config["dropout_grid"],
            lstm_config["weight_decay_grid"],
            lstm_config["lr_grid"],
        )
    )
    print(f"  -> Evaluating {len(combinations)} Sequence LSTM configurations on CPU...")

    tuning_rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    best_val_log_loss = float("inf")

    for step_index, (window_size, hidden_size, dropout, weight_decay, lr) in enumerate(
        combinations, start=1
    ):
        window_int = int(window_size)
        X_train_seq, X_val_seq, _ = cached_windows[window_int]

        model = SequenceLSTMModel(
            window_size=window_int,
            hidden_size=int(hidden_size),
            dropout=float(dropout),
            weight_decay=float(weight_decay),
            lr=float(lr),
            batch_size=int(dl_config["batch_size"]),
            max_epochs=int(dl_config["max_epochs"]),
            patience=int(dl_config["early_stopping_patience"]),
            grad_clip_norm=float(dl_config["grad_clip_norm"]),
            use_early_stopping=True,
            seed=seed,
        )
        model.fit(X_train_seq, y_train_ml, X_val_seq, y_val)

        train_log_loss = compute_log_loss(y_train_ml, model.predict_proba(X_train_seq))
        val_log_loss = compute_log_loss(y_val, model.predict_proba(X_val_seq))

        record = {
            "model_family": "Sequence LSTM",
            "window_size": window_int,
            "hidden_size": int(hidden_size),
            "num_hidden_layers": 1,
            "dropout": float(dropout),
            "weight_decay": float(weight_decay),
            "lr": float(lr),
            "best_epoch": int(model.history_["best_epoch"]),
            "epochs_ran": int(model.history_["epochs_ran"]),
            "train_log_loss": train_log_loss,
            "val_log_loss": val_log_loss,
            "overfit_gap_val_ll": val_log_loss - train_log_loss,
            "fit_time_sec": round(model.fit_time_sec_, 3),
        }
        tuning_rows.append(record)

        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_params = {
                "window_size": window_int,
                "hidden_size": int(hidden_size),
                "dropout": float(dropout),
                "weight_decay": float(weight_decay),
                "lr": float(lr),
            }

        if step_index % 12 == 0 or step_index == len(combinations):
            print(
                f"     [LSTM {step_index}/{len(combinations)}] "
                f"Current best Val Log Loss = {best_val_log_loss:.6f}"
            )

    return best_params, tuning_rows


def tune_tabular_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    dl_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Dò lưới siêu tham số gọn cho Tabular MLP và chọn cấu hình tốt nhất theo Val Log Loss."""
    mlp_config = dl_config["mlp"]

    combinations = list(
        itertools.product(
            mlp_config["hidden_size_grid"],
            mlp_config["num_hidden_layers_grid"],
            mlp_config["dropout_grid"],
            mlp_config["weight_decay_grid"],
            mlp_config["lr_grid"],
        )
    )
    print(f"  -> Evaluating {len(combinations)} Tabular MLP configurations on CPU...")

    tuning_rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    best_val_log_loss = float("inf")

    for step_index, (hidden_size, num_layers, dropout, weight_decay, lr) in enumerate(
        combinations, start=1
    ):
        model = TabularMLPModel(
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_layers),
            dropout=float(dropout),
            weight_decay=float(weight_decay),
            lr=float(lr),
            batch_size=int(dl_config["batch_size"]),
            max_epochs=int(dl_config["max_epochs"]),
            patience=int(dl_config["early_stopping_patience"]),
            grad_clip_norm=float(dl_config["grad_clip_norm"]),
            use_early_stopping=True,
            seed=seed,
        )
        model.fit(X_train, y_train, X_val, y_val)

        train_log_loss = compute_log_loss(y_train, model.predict_proba(X_train))
        val_log_loss = compute_log_loss(y_val, model.predict_proba(X_val))

        record = {
            "model_family": "Tabular MLP",
            "window_size": 0,
            "hidden_size": int(hidden_size),
            "num_hidden_layers": int(num_layers),
            "dropout": float(dropout),
            "weight_decay": float(weight_decay),
            "lr": float(lr),
            "best_epoch": int(model.history_["best_epoch"]),
            "epochs_ran": int(model.history_["epochs_ran"]),
            "train_log_loss": train_log_loss,
            "val_log_loss": val_log_loss,
            "overfit_gap_val_ll": val_log_loss - train_log_loss,
            "fit_time_sec": round(model.fit_time_sec_, 3),
        }
        tuning_rows.append(record)

        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_params = {
                "hidden_size": int(hidden_size),
                "num_hidden_layers": int(num_layers),
                "dropout": float(dropout),
                "weight_decay": float(weight_decay),
                "lr": float(lr),
            }

        if step_index % 16 == 0 or step_index == len(combinations):
            print(
                f"     [MLP {step_index}/{len(combinations)}] "
                f"Current best Val Log Loss = {best_val_log_loss:.6f}"
            )

    return best_params, tuning_rows


def _summarize_seed_metrics(per_seed_records: list[dict[str, float]]) -> dict[str, Any]:
    """Tính trung bình và độ lệch chuẩn (mean ± std) qua nhiều random seed."""
    metric_keys = [
        "train_log_loss",
        "val_log_loss",
        "test_log_loss",
        "test_brier_score",
        "test_avg_hits6",
        "test_hit_rate_ge3_pct",
    ]
    summary: dict[str, Any] = {"per_seed": per_seed_records}
    for key in metric_keys:
        values = np.array([record[key] for record in per_seed_records], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return summary


def train_multiseed_lstm(
    best_params: dict[str, Any],
    y_all: np.ndarray,
    split: ChronologicalSplit,
    dl_config: dict[str, Any],
    seeds: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Huấn luyện lại cấu hình LSTM thắng cuộc trên nhiều seed và lấy trung bình xác suất."""
    X_train_seq, X_val_seq, X_test_seq = prepare_lstm_splits(
        y_all, split, best_params["window_size"]
    )
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]
    y_test = y_all[split.test_slice]

    train_prob_list: list[np.ndarray] = []
    val_prob_list: list[np.ndarray] = []
    test_prob_list: list[np.ndarray] = []
    per_seed_records: list[dict[str, float]] = []
    first_seed_history: dict[str, Any] = {}

    for index, run_seed in enumerate(seeds):
        model = SequenceLSTMModel(
            window_size=best_params["window_size"],
            hidden_size=best_params["hidden_size"],
            dropout=best_params["dropout"],
            weight_decay=best_params["weight_decay"],
            lr=best_params["lr"],
            batch_size=int(dl_config["batch_size"]),
            max_epochs=int(dl_config["max_epochs"]),
            patience=int(dl_config["early_stopping_patience"]),
            grad_clip_norm=float(dl_config["grad_clip_norm"]),
            use_early_stopping=True,
            seed=run_seed,
        )
        model.fit(X_train_seq, y_train_ml, X_val_seq, y_val)

        if index == 0:
            first_seed_history = dict(model.history_)

        p_train = model.predict_proba(X_train_seq)
        p_val = model.predict_proba(X_val_seq)
        p_test = model.predict_proba(X_test_seq)

        train_prob_list.append(p_train)
        val_prob_list.append(p_val)
        test_prob_list.append(p_test)

        test_eval = evaluate_predictions(y_test, p_test, n_bootstrap=200, seed=run_seed)
        per_seed_records.append(
            {
                "seed": int(run_seed),
                "best_epoch": int(model.history_["best_epoch"]),
                "train_log_loss": compute_log_loss(y_train_ml, p_train),
                "val_log_loss": compute_log_loss(y_val, p_val),
                "test_log_loss": test_eval["log_loss"],
                "test_brier_score": test_eval["brier_score"],
                "test_avg_hits6": test_eval["avg_hits_at_6"],
                "test_hit_rate_ge3_pct": test_eval["hit_rate_ge_3_pct"],
            }
        )

    mean_train_probs = np.mean(train_prob_list, axis=0)
    mean_val_probs = np.mean(val_prob_list, axis=0)
    mean_test_probs = np.mean(test_prob_list, axis=0)
    seed_summary = _summarize_seed_metrics(per_seed_records)
    return mean_train_probs, mean_val_probs, mean_test_probs, seed_summary, first_seed_history


def train_multiseed_mlp(
    best_params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dl_config: dict[str, Any],
    seeds: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Huấn luyện lại cấu hình Tabular MLP thắng cuộc trên nhiều seed và lấy trung bình xác suất."""
    train_prob_list: list[np.ndarray] = []
    val_prob_list: list[np.ndarray] = []
    test_prob_list: list[np.ndarray] = []
    per_seed_records: list[dict[str, float]] = []
    first_seed_history: dict[str, Any] = {}

    for index, run_seed in enumerate(seeds):
        model = TabularMLPModel(
            hidden_size=best_params["hidden_size"],
            num_hidden_layers=best_params["num_hidden_layers"],
            dropout=best_params["dropout"],
            weight_decay=best_params["weight_decay"],
            lr=best_params["lr"],
            batch_size=int(dl_config["batch_size"]),
            max_epochs=int(dl_config["max_epochs"]),
            patience=int(dl_config["early_stopping_patience"]),
            grad_clip_norm=float(dl_config["grad_clip_norm"]),
            use_early_stopping=True,
            seed=run_seed,
        )
        model.fit(X_train, y_train, X_val, y_val)

        if index == 0:
            first_seed_history = dict(model.history_)

        p_train = model.predict_proba(X_train)
        p_val = model.predict_proba(X_val)
        p_test = model.predict_proba(X_test)

        train_prob_list.append(p_train)
        val_prob_list.append(p_val)
        test_prob_list.append(p_test)

        test_eval = evaluate_predictions(y_test, p_test, n_bootstrap=200, seed=run_seed)
        per_seed_records.append(
            {
                "seed": int(run_seed),
                "best_epoch": int(model.history_["best_epoch"]),
                "train_log_loss": compute_log_loss(y_train, p_train),
                "val_log_loss": compute_log_loss(y_val, p_val),
                "test_log_loss": test_eval["log_loss"],
                "test_brier_score": test_eval["brier_score"],
                "test_avg_hits6": test_eval["avg_hits_at_6"],
                "test_hit_rate_ge3_pct": test_eval["hit_rate_ge_3_pct"],
            }
        )

    mean_train_probs = np.mean(train_prob_list, axis=0)
    mean_val_probs = np.mean(val_prob_list, axis=0)
    mean_test_probs = np.mean(test_prob_list, axis=0)
    seed_summary = _summarize_seed_metrics(per_seed_records)
    return mean_train_probs, mean_val_probs, mean_test_probs, seed_summary, first_seed_history


def plot_learning_curves(
    lstm_tuned_history: dict[str, Any],
    lstm_overfit_history: dict[str, Any],
    mlp_tuned_history: dict[str, Any],
    mlp_overfit_history: dict[str, Any],
    output_path: Path,
) -> None:
    """Vẽ biểu đồ 2x2 so sánh đường cong học tập (Train vs Val Log Loss) giữa Tuned và Overfit Diag."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=200)

    panels = [
        (axes[0, 0], lstm_tuned_history, "Sequence LSTM (Tuned + Early Stopping)", True),
        (axes[0, 1], lstm_overfit_history, "Sequence LSTM (Overfit Diagnostic — No Reg)", False),
        (axes[1, 0], mlp_tuned_history, "Tabular MLP (Tuned + Early Stopping)", True),
        (axes[1, 1], mlp_overfit_history, "Tabular MLP (Overfit Diagnostic — No Reg)", False),
    ]

    for axis, history, title, show_best_epoch in panels:
        train_losses = history["train_loss_history"]
        val_losses = history["val_loss_history"]
        epochs = np.arange(1, len(train_losses) + 1)

        axis.plot(epochs, train_losses, label="Train Log Loss", color="#2563EB", linewidth=2.0)
        axis.plot(epochs, val_losses, label="Val Log Loss", color="#DC2626", linewidth=2.0)
        axis.axhline(
            THEORETICAL_UNIFORM_LOG_LOSS,
            linestyle="--",
            color="#374151",
            linewidth=1.3,
            label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.4f})",
        )

        if show_best_epoch and history.get("best_epoch", 0) > 0:
            best_ep = int(history["best_epoch"])
            axis.axvline(
                best_ep,
                linestyle=":",
                color="#059669",
                linewidth=1.6,
                label=f"Best Epoch ({best_ep})",
            )

        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Binary Cross-Entropy (Log Loss)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8.5, loc="best")

    plt.suptitle(
        "Phase 3B (PyTorch CPU): Learning Curves — Regularized Tuned vs Overfit Diagnostic",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Thực thi toàn bộ Giai đoạn 3B: Tuning, huấn luyện đa seed và đối chứng quá khớp trên CPU."""
    start_time = time.perf_counter()
    config = load_config()
    seed = int(config["project"]["random_seed"])
    n_bootstrap = int(config["evaluation"]["bootstrap_samples"])
    min_history = int(config["features"]["min_history"])
    rolling_windows = tuple(int(window) for window in config["features"]["rolling_windows"])
    low_max_number = int(config["features"]["low_max_number"])

    dl_config = config["phase3b_dl"]
    multi_seeds = [int(seed_item) for seed_item in dl_config["seeds"]]

    output_dir = resolve_path("results/phase3b")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 3B: PyTorch Deep Learning on CPU (Sequence LSTM & Tabular MLP)")
    print("=" * 72)

    draws_df, y_all = load_processed_dataset()
    split = create_chronological_split(
        n_total=len(draws_df),
        train_ratio=float(config["split"]["train_ratio"]),
        val_ratio=float(config["split"]["val_ratio"]),
        test_ratio=float(config["split"]["test_ratio"]),
        min_history=min_history,
        df=draws_df,
    )
    split_info = split.summary(draws_df)

    # Trích xuất 228 đặc trưng nhân quả giống hệt Giai đoạn 3 cho Tabular MLP
    feature_dataset = build_causal_features(
        y_all=y_all,
        rolling_windows=rolling_windows,
        min_history=min_history,
        low_max_number=low_max_number,
    )
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = feature_dataset.get_ml_splits(
        y_all, split
    )

    all_results: list[dict[str, Any]] = []
    all_tuning_rows: list[dict[str, Any]] = []

    # --- 1. Sequence LSTM: Grid Search + Multi-Seed ---
    print("\n[1/4] Tuning Sequence LSTM (multi-label 45 logits, CPU)...")
    best_lstm_params, lstm_tuning_rows = tune_sequence_lstm(y_all, split, dl_config, seed=seed)
    all_tuning_rows.extend(lstm_tuning_rows)
    print(f"  -> Best LSTM params (by Val Log Loss): {best_lstm_params}")

    print(f"  -> Retraining winning Sequence LSTM across seeds {multi_seeds}...")
    (
        lstm_train_probs,
        lstm_val_probs,
        lstm_test_probs,
        lstm_seed_summary,
        lstm_tuned_history,
    ) = train_multiseed_lstm(best_lstm_params, y_all, split, dl_config, multi_seeds)

    all_results.append(
        evaluate_model_splits(
            model_name="Sequence LSTM (Tuned, 3-Seed Avg)",
            model_group="Deep Learning",
            y_all=y_all,
            split=split,
            p_train_ml=lstm_train_probs,
            p_val=lstm_val_probs,
            p_test=lstm_test_probs,
            hyperparams={**best_lstm_params, "seeds": multi_seeds},
            n_bootstrap=n_bootstrap,
            seed=seed,
            extra_info={"multi_seed_summary": lstm_seed_summary},
        )
    )
    save_prediction_artifact(
        output_dir, "lstm_tuned", lstm_train_probs, lstm_val_probs, lstm_test_probs, split
    )

    # --- 2. Tabular MLP: Grid Search + Multi-Seed ---
    print("\n[2/4] Tuning Tabular MLP (228 causal features, CPU)...")
    best_mlp_params, mlp_tuning_rows = tune_tabular_mlp(
        X_train, y_train, X_val, y_val, dl_config, seed=seed
    )
    all_tuning_rows.extend(mlp_tuning_rows)
    print(f"  -> Best MLP params (by Val Log Loss): {best_mlp_params}")

    print(f"  -> Retraining winning Tabular MLP across seeds {multi_seeds}...")
    (
        mlp_train_probs,
        mlp_val_probs,
        mlp_test_probs,
        mlp_seed_summary,
        mlp_tuned_history,
    ) = train_multiseed_mlp(
        best_mlp_params, X_train, y_train, X_val, y_val, X_test, y_test, dl_config, multi_seeds
    )

    all_results.append(
        evaluate_model_splits(
            model_name="Tabular MLP (Tuned, 3-Seed Avg)",
            model_group="Deep Learning",
            y_all=y_all,
            split=split,
            p_train_ml=mlp_train_probs,
            p_val=mlp_val_probs,
            p_test=mlp_test_probs,
            hyperparams={**best_mlp_params, "seeds": multi_seeds},
            n_bootstrap=n_bootstrap,
            seed=seed,
            extra_info={"multi_seed_summary": mlp_seed_summary},
        )
    )
    save_prediction_artifact(
        output_dir, "mlp_tuned", mlp_train_probs, mlp_val_probs, mlp_test_probs, split
    )

    # --- 3. Bản đối chứng Quá khớp (Overfit Diagnostic — không dùng cho Ensemble GĐ4) ---
    print("\n[3/4] Training Overfit Diagnostic models (dropout=0, weight_decay=0, no Early Stopping)...")
    overfit_cfg = dl_config["overfit_diagnostic"]

    lstm_ov_cfg = overfit_cfg["lstm"]
    X_tr_ov_seq, X_va_ov_seq, X_te_ov_seq = prepare_lstm_splits(
        y_all, split, int(lstm_ov_cfg["window_size"])
    )
    lstm_overfit_model = SequenceLSTMModel(
        window_size=int(lstm_ov_cfg["window_size"]),
        hidden_size=int(lstm_ov_cfg["hidden_size"]),
        dropout=float(lstm_ov_cfg["dropout"]),
        weight_decay=float(lstm_ov_cfg["weight_decay"]),
        lr=float(lstm_ov_cfg["lr"]),
        batch_size=int(dl_config["batch_size"]),
        max_epochs=int(lstm_ov_cfg["epochs"]),
        patience=int(lstm_ov_cfg["epochs"]),
        grad_clip_norm=float(dl_config["grad_clip_norm"]),
        use_early_stopping=False,
        seed=seed,
    ).fit(X_tr_ov_seq, y_train, X_va_ov_seq, y_val)

    all_results.append(
        evaluate_model_splits(
            model_name="Sequence LSTM (Overfit Diag)",
            model_group="Deep Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=lstm_overfit_model.predict_proba(X_tr_ov_seq),
            p_val=lstm_overfit_model.predict_proba(X_va_ov_seq),
            p_test=lstm_overfit_model.predict_proba(X_te_ov_seq),
            hyperparams=lstm_overfit_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    mlp_ov_cfg = overfit_cfg["mlp"]
    mlp_overfit_model = TabularMLPModel(
        hidden_size=int(mlp_ov_cfg["hidden_size"]),
        num_hidden_layers=int(mlp_ov_cfg["num_hidden_layers"]),
        dropout=float(mlp_ov_cfg["dropout"]),
        weight_decay=float(mlp_ov_cfg["weight_decay"]),
        lr=float(mlp_ov_cfg["lr"]),
        batch_size=int(dl_config["batch_size"]),
        max_epochs=int(mlp_ov_cfg["epochs"]),
        patience=int(mlp_ov_cfg["epochs"]),
        grad_clip_norm=float(dl_config["grad_clip_norm"]),
        use_early_stopping=False,
        seed=seed,
    ).fit(X_train, y_train, X_val, y_val)

    all_results.append(
        evaluate_model_splits(
            model_name="Tabular MLP (Overfit Diag)",
            model_group="Deep Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=mlp_overfit_model.predict_proba(X_train),
            p_val=mlp_overfit_model.predict_proba(X_val),
            p_test=mlp_overfit_model.predict_proba(X_test),
            hyperparams=mlp_overfit_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    # --- 4. Lưu kết quả, bảng tuning và biểu đồ đường cong học tập ---
    print("\n[4/4] Saving Phase 3B summary, tuning CSV, and learning curve plots...")
    tuning_df = pd.DataFrame(all_tuning_rows)
    tuning_csv_path = output_dir / "phase3b_tuning_results.csv"
    tuning_df.to_csv(tuning_csv_path, index=False, encoding="utf-8")

    total_runtime_sec = round(time.perf_counter() - start_time, 2)
    csv_path, json_path = persist_phase_results(
        output_dir=output_dir,
        results=all_results,
        split_summary=split_info,
        filename_prefix="phase3b_dl",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "best_hyperparams": {
                "sequence_lstm": best_lstm_params,
                "tabular_mlp": best_mlp_params,
            },
            "multi_seed_summaries": {
                "sequence_lstm": lstm_seed_summary,
                "tabular_mlp": mlp_seed_summary,
            },
            "learning_curves": {
                "lstm_tuned": lstm_tuned_history,
                "lstm_overfit_diag": lstm_overfit_model.history_,
                "mlp_tuned": mlp_tuned_history,
                "mlp_overfit_diag": mlp_overfit_model.history_,
            },
            "total_runtime_sec": total_runtime_sec,
        },
    )

    plot_learning_curves(
        lstm_tuned_history=lstm_tuned_history,
        lstm_overfit_history=lstm_overfit_model.history_,
        mlp_tuned_history=mlp_tuned_history,
        mlp_overfit_history=mlp_overfit_model.history_,
        output_path=output_dir / "phase3b_learning_curves.png",
    )

    summary_df = results_to_dataframe(all_results)
    display_columns = [
        "model_name",
        "train_log_loss",
        "val_log_loss",
        "test_log_loss",
        "overfit_gap_ll",
        "test_avg_hits6",
        "test_hit_rate_ge3_pct",
    ]
    print("\n--- Phase 3B Deep Learning Summary ---")
    print(summary_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(
        f"\nLSTM 3-Seed Test Log Loss: {lstm_seed_summary['test_log_loss_mean']:.6f} "
        f"± {lstm_seed_summary['test_log_loss_std']:.6f} | "
        f"Hits@6: {lstm_seed_summary['test_avg_hits6_mean']:.4f} "
        f"± {lstm_seed_summary['test_avg_hits6_std']:.4f}"
    )
    print(
        f"MLP  3-Seed Test Log Loss: {mlp_seed_summary['test_log_loss_mean']:.6f} "
        f"± {mlp_seed_summary['test_log_loss_std']:.6f} | "
        f"Hits@6: {mlp_seed_summary['test_avg_hits6_mean']:.4f} "
        f"± {mlp_seed_summary['test_avg_hits6_std']:.4f}"
    )
    print(
        f"\nTheoretical Uniform Reference: Avg Hits@6 = {THEORETICAL_AVG_HITS_AT_6:.4f} | "
        f"Hit Rate >= 3 = {THEORETICAL_HIT_RATE_GE_3*100:.2f}% | "
        f"Log Loss = {THEORETICAL_UNIFORM_LOG_LOSS:.6f}"
    )
    print(f"Total Phase 3B CPU runtime: {total_runtime_sec:.1f}s")
    print(f"Saved: {csv_path}")
    print(f"Saved: {tuning_csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
