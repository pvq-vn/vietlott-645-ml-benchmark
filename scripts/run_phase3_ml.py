"""Kịch bản chạy Giai đoạn 3: Trích xuất 228 đặc trưng nhân quả và huấn luyện các mô hình Học máy."""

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
from src.evaluation.metrics import compute_log_loss, theoretical_reference_metrics
from src.evaluation.pipeline import (
    evaluate_model_splits,
    persist_phase_results,
    results_to_dataframe,
    save_prediction_artifact,
)
from src.evaluation.split import create_chronological_split
from src.features.builder import FeatureDataset, build_causal_features
from src.models.ml_models import (
    MultiLabelLightGBMModel,
    OneVsRestLogisticModel,
    OneVsRestRandomForestModel,
)


def tune_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: list[float],
    max_iter: int,
    seed: int,
) -> tuple[OneVsRestLogisticModel, list[dict[str, Any]]]:
    """Chọn hệ số phạt L2 (tham số C) cho Logistic Regression theo Validation Log Loss."""
    tuning_logs: list[dict[str, Any]] = []
    best_model: OneVsRestLogisticModel | None = None
    best_val_log_loss = float("inf")

    for c_value in c_grid:
        model = OneVsRestLogisticModel(C=c_value, max_iter=max_iter, seed=seed)
        model.fit(X_train, y_train)

        train_log_loss = compute_log_loss(y_train, model.predict_proba(X_train))
        val_log_loss = compute_log_loss(y_val, model.predict_proba(X_val))

        tuning_logs.append(
            {
                "C": float(c_value),
                "train_log_loss": train_log_loss,
                "val_log_loss": val_log_loss,
                "overfit_gap_val_ll": val_log_loss - train_log_loss,
                "fit_time_sec": round(model.fit_time_sec_, 3),
            }
        )
        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_model = model

    assert best_model is not None
    return best_model, tuning_logs


def tune_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_estimators: int,
    max_depth_grid: list[int],
    min_samples_leaf_grid: list[int],
    max_features_grid: list[str | float],
    seed: int,
) -> tuple[OneVsRestRandomForestModel, list[dict[str, Any]]]:
    """Dò siêu tham số kiểm soát độ phức tạp cây của Random Forest theo Validation Log Loss."""
    tuning_logs: list[dict[str, Any]] = []
    best_model: OneVsRestRandomForestModel | None = None
    best_val_log_loss = float("inf")

    grid_combinations = itertools.product(
        max_depth_grid, min_samples_leaf_grid, max_features_grid
    )
    for max_depth, min_samples_leaf, max_features in grid_combinations:
        model = OneVsRestRandomForestModel(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            seed=seed,
        )
        model.fit(X_train, y_train)

        train_log_loss = compute_log_loss(y_train, model.predict_proba(X_train))
        val_log_loss = compute_log_loss(y_val, model.predict_proba(X_val))

        tuning_logs.append(
            {
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "max_features": str(max_features),
                "train_log_loss": train_log_loss,
                "val_log_loss": val_log_loss,
                "overfit_gap_val_ll": val_log_loss - train_log_loss,
                "fit_time_sec": round(model.fit_time_sec_, 3),
            }
        )
        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_model = model

    assert best_model is not None
    return best_model, tuning_logs


def tune_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lightgbm_config: dict[str, Any],
    seed: int,
) -> tuple[MultiLabelLightGBMModel, list[dict[str, Any]]]:
    """Dò siêu tham số điều chuẩn (regularization) của LightGBM theo Validation Log Loss."""
    tuning_logs: list[dict[str, Any]] = []
    best_model: MultiLabelLightGBMModel | None = None
    best_val_log_loss = float("inf")

    # Tập trung vào các cấu hình cây nông và phạt L2 mạnh vì dữ liệu xổ số có nhiễu rất cao
    candidate_configs: list[dict[str, Any]] = []
    depth_leaf_pairs = [(2, 4), (3, 7), (4, 15)]

    for learning_rate in lightgbm_config["learning_rate_grid"]:
        for max_depth, num_leaves in depth_leaf_pairs:
            for min_child_samples in lightgbm_config["min_child_samples_grid"]:
                for reg_lambda in lightgbm_config["reg_lambda_grid"]:
                    for n_estimators in lightgbm_config["n_estimators_grid"]:
                        # Loại bỏ cấu hình dễ quá khớp nhất (lr lớn + nhiều cây + cây sâu) để gọn lưới tìm
                        if learning_rate >= 0.03 and n_estimators == 200 and max_depth >= 4:
                            continue
                        candidate_configs.append(
                            {
                                "learning_rate": float(learning_rate),
                                "max_depth": int(max_depth),
                                "num_leaves": int(num_leaves),
                                "min_child_samples": int(min_child_samples),
                                "reg_lambda": float(reg_lambda),
                                "n_estimators": int(n_estimators),
                            }
                        )

    total_candidates = len(candidate_configs)
    print(f"  -> Evaluating {total_candidates} LightGBM hyperparameter configurations on Validation...")

    for step_index, params in enumerate(candidate_configs, start=1):
        model = MultiLabelLightGBMModel(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            reg_lambda=params["reg_lambda"],
            subsample=float(lightgbm_config["subsample"]),
            colsample_bytree=float(lightgbm_config["colsample_bytree"]),
            seed=seed,
        )
        model.fit(X_train, y_train)

        train_log_loss = compute_log_loss(y_train, model.predict_proba(X_train))
        val_log_loss = compute_log_loss(y_val, model.predict_proba(X_val))

        log_entry = dict(params)
        log_entry["train_log_loss"] = train_log_loss
        log_entry["val_log_loss"] = val_log_loss
        log_entry["overfit_gap_val_ll"] = val_log_loss - train_log_loss
        log_entry["fit_time_sec"] = round(model.fit_time_sec_, 3)
        tuning_logs.append(log_entry)

        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_model = model

        if step_index % 20 == 0 or step_index == total_candidates:
            print(f"     [{step_index}/{total_candidates}] Current best Val Log Loss = {best_val_log_loss:.6f}")

    assert best_model is not None
    return best_model, tuning_logs


def summarize_feature_group_importance(
    importances: np.ndarray,
    feature_dataset: FeatureDataset,
) -> dict[str, float]:
    """Cộng dồn và chuẩn hóa tỷ trọng đóng góp của từng nhóm đặc trưng (tổng = 1.0)."""
    importance_array = np.asarray(importances, dtype=np.float64)
    total_importance = float(importance_array.sum())

    group_shares: dict[str, float] = {}
    for group_name, column_indices in feature_dataset.feature_groups.items():
        if total_importance <= 0.0:
            group_shares[group_name] = 0.0
        else:
            group_shares[group_name] = float(importance_array[column_indices].sum() / total_importance)
    return group_shares


def _get_model_group_color(model_group: str) -> str:
    """Chọn màu biểu đồ nhất quán cho từng nhóm mô hình."""
    if "Baseline" in model_group:
        return "#6B7280"
    if "Probabilistic" in model_group:
        return "#0EA5E9"
    return "#10B981"


def plot_phase3_comparison(
    combined_df: pd.DataFrame,
    group_importance_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Vẽ bộ 3 biểu đồ so sánh Giai đoạn 2–3: tổng quan, phóng to nhóm Tuned và tầm quan trọng đặc trưng."""
    # Biểu đồ 1: Toàn bộ mô hình (bao gồm cả bản đối chứng quá khớp)
    figure_all, axes_all = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    model_names = combined_df["model_name"].tolist()
    y_positions = np.arange(len(model_names))
    bar_height = 0.26

    axis_left = axes_all[0]
    axis_left.barh(
        y_positions - bar_height,
        combined_df["train_log_loss"],
        height=bar_height,
        label="Train Log Loss",
        color="#3B82F6",
    )
    axis_left.barh(
        y_positions,
        combined_df["val_log_loss"],
        height=bar_height,
        label="Val Log Loss",
        color="#F59E0B",
    )
    axis_left.barh(
        y_positions + bar_height,
        combined_df["test_log_loss"],
        height=bar_height,
        label="Test Log Loss",
        color="#EF4444",
    )
    axis_left.axvline(
        THEORETICAL_UNIFORM_LOG_LOSS,
        linestyle="--",
        linewidth=1.5,
        color="#111827",
        label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.4f})",
    )
    axis_left.set_yticks(y_positions)
    axis_left.set_yticklabels(model_names, fontsize=9)
    axis_left.invert_yaxis()
    axis_left.set_xlabel("Binary Cross-Entropy (Log Loss) — Lower is Better")
    axis_left.set_title("Probability Calibration & Overfitting (Train vs Val vs Test)", fontweight="bold")
    axis_left.grid(axis="x", alpha=0.3)
    axis_left.legend(fontsize=8, loc="lower right")

    axis_right = axes_all[1]
    hit_means = combined_df["test_avg_hits6"].to_numpy()
    ci_error_low = hit_means - combined_df["test_hits6_ci_low"].to_numpy()
    ci_error_high = combined_df["test_hits6_ci_high"].to_numpy() - hit_means

    bar_colors: list[str] = []
    for group_label in combined_df["model_group"]:
        bar_colors.append(_get_model_group_color(group_label))

    axis_right.barh(
        y_positions,
        hit_means,
        xerr=[ci_error_low, ci_error_high],
        height=0.55,
        color=bar_colors,
        alpha=0.85,
        capsize=3,
    )
    axis_right.axvline(
        THEORETICAL_AVG_HITS_AT_6,
        linestyle="--",
        linewidth=1.5,
        color="#DC2626",
        label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f} hits/draw)",
    )
    axis_right.set_yticks(y_positions)
    axis_right.set_yticklabels([""] * len(model_names))
    axis_right.invert_yaxis()
    axis_right.set_xlabel("Test Average Hits@6 (with 95% Bootstrap CI)")
    axis_right.set_title("Out-of-Sample Top-6 Matching Performance (Test Set)", fontweight="bold")
    axis_right.grid(axis="x", alpha=0.3)
    axis_right.legend(fontsize=8.5, loc="lower right")

    plt.suptitle(
        "Phases 2 & 3 Unified Benchmark: Baseline vs Probabilistic vs ML Models",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    figure_all.savefig(output_dir / "phase3_unified_benchmark.png", bbox_inches="tight")
    plt.close(figure_all)

    # Biểu đồ 2: Phóng to riêng nhóm mô hình chính đã tinh chỉnh (loại bản Diag/Ablation)
    is_diagnostic_mask = combined_df["model_group"].str.contains("Diag|Ablation", case=False, na=False)
    primary_df = combined_df[~is_diagnostic_mask].reset_index(drop=True)

    if len(primary_df) > 0:
        figure_zoom, axes_zoom = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)
        primary_names = primary_df["model_name"].tolist()
        primary_y = np.arange(len(primary_names))
        zoom_bar_height = 0.25

        zoom_left = axes_zoom[0]
        zoom_left.barh(
            primary_y - zoom_bar_height,
            primary_df["train_log_loss"],
            height=zoom_bar_height,
            label="Train Log Loss",
            color="#3B82F6",
        )
        zoom_left.barh(
            primary_y,
            primary_df["val_log_loss"],
            height=zoom_bar_height,
            label="Val Log Loss",
            color="#F59E0B",
        )
        zoom_left.barh(
            primary_y + zoom_bar_height,
            primary_df["test_log_loss"],
            height=zoom_bar_height,
            label="Test Log Loss",
            color="#EF4444",
        )
        zoom_left.axvline(
            THEORETICAL_UNIFORM_LOG_LOSS,
            linestyle="--",
            linewidth=1.5,
            color="#111827",
            label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.5f})",
        )

        loss_columns = ["train_log_loss", "val_log_loss", "test_log_loss"]
        x_min = max(0.35, float(primary_df[loss_columns].min().min()) - 0.003)
        x_max = float(primary_df[loss_columns].max().max()) + 0.002
        zoom_left.set_xlim(x_min, x_max)
        zoom_left.set_yticks(primary_y)
        zoom_left.set_yticklabels(primary_names, fontsize=9)
        zoom_left.invert_yaxis()
        zoom_left.set_xlabel("Binary Cross-Entropy (Log Loss) — Zoomed Scale")
        zoom_left.set_title("Tuned Models Calibration & Residual Overfit Gap", fontweight="bold")
        zoom_left.grid(axis="x", alpha=0.3)
        zoom_left.legend(fontsize=8, loc="lower left")

        zoom_right = axes_zoom[1]
        primary_means = primary_df["test_avg_hits6"].to_numpy()
        primary_err_low = primary_means - primary_df["test_hits6_ci_low"].to_numpy()
        primary_err_high = primary_df["test_hits6_ci_high"].to_numpy() - primary_means

        primary_colors: list[str] = []
        for group_label in primary_df["model_group"]:
            primary_colors.append(_get_model_group_color(group_label))

        zoom_right.barh(
            primary_y,
            primary_means,
            xerr=[primary_err_low, primary_err_high],
            height=0.52,
            color=primary_colors,
            alpha=0.88,
            capsize=3,
        )
        zoom_right.axvline(
            THEORETICAL_AVG_HITS_AT_6,
            linestyle="--",
            linewidth=1.5,
            color="#DC2626",
            label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f})",
        )
        zoom_right.set_yticks(primary_y)
        zoom_right.set_yticklabels([""] * len(primary_names))
        zoom_right.invert_yaxis()
        zoom_right.set_xlabel("Test Average Hits@6 (with 95% Bootstrap CI)")
        zoom_right.set_title("Tuned Models Out-of-Sample Top-6 Matching (Test Set)", fontweight="bold")
        zoom_right.grid(axis="x", alpha=0.3)
        zoom_right.legend(fontsize=8.5, loc="lower right")

        plt.suptitle(
            "Phases 2 & 3 Primary Tuned Models (Zoomed Comparison)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        figure_zoom.savefig(output_dir / "phase3_tuned_models_zoomed.png", bbox_inches="tight")
        plt.close(figure_zoom)

    # Biểu đồ 3: Tỷ trọng tầm quan trọng của từng nhóm đặc trưng trên 3 mô hình ML
    figure_imp, axis_imp = plt.subplots(figsize=(9, 5), dpi=150)
    group_importance_df.plot(kind="bar", ax=axis_imp, width=0.72, colormap="viridis")
    axis_imp.set_ylabel("Normalized Share of Feature Importance / Weight")
    axis_imp.set_xlabel("Causal Feature Group")
    axis_imp.set_title(
        "Feature Group Contribution Across Tuned ML Models (45-Label Average)",
        fontweight="bold",
    )
    axis_imp.set_xticklabels(axis_imp.get_xticklabels(), rotation=20, ha="right")
    axis_imp.grid(axis="y", alpha=0.3)
    axis_imp.legend(title="Model")
    plt.tight_layout()
    figure_imp.savefig(output_dir / "phase3_feature_group_importance.png", bbox_inches="tight")
    plt.close(figure_imp)


def main() -> None:
    """Thực thi toàn bộ quy trình Giai đoạn 3: Trích xuất đặc trưng, tinh chỉnh và đánh giá ML."""
    start_time = time.perf_counter()
    config = load_config()
    seed = int(config["project"]["random_seed"])
    n_bootstrap = int(config["evaluation"]["bootstrap_samples"])
    min_history = int(config["features"]["min_history"])
    rolling_windows = tuple(int(window) for window in config["features"]["rolling_windows"])
    low_max_number = int(config["features"]["low_max_number"])

    output_dir = resolve_path("results/phase3")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 3: Leak-Free Feature Engineering & Standalone ML Models")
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

    print("\n[1/5] Building strictly causal (1..t-1) feature matrix...")
    feature_dataset = build_causal_features(
        y_all=y_all,
        rolling_windows=rolling_windows,
        min_history=min_history,
        low_max_number=low_max_number,
    )
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = feature_dataset.get_ml_splits(
        y_all, split
    )

    group_sizes: dict[str, int] = {}
    for group_name, column_indices in feature_dataset.feature_groups.items():
        group_sizes[group_name] = len(column_indices)
    print(f"  -> Feature count: {len(feature_dataset.feature_names)} ({group_sizes})")
    print(f"  -> X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    all_results: list[dict[str, Any]] = []
    tuning_logs: dict[str, Any] = {}

    # 2. Logistic Regression (One-vs-Rest)
    print("\n[2/5] Tuning & evaluating Logistic Regression (One-vs-Rest)...")
    lr_config = config["phase3_models"]["logistic_regression"]
    c_grid = [float(value) for value in lr_config["C_grid"]]

    best_logistic_model, lr_tuning_log = tune_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        c_grid=c_grid,
        max_iter=int(lr_config["max_iter"]),
        seed=seed,
    )
    tuning_logs["logistic_regression"] = lr_tuning_log
    print(
        f"  -> Best LR params: {best_logistic_model.get_params()} | "
        f"fit_time={best_logistic_model.fit_time_sec_:.2f}s"
    )

    lr_train_probs = best_logistic_model.predict_proba(X_train)
    lr_val_probs = best_logistic_model.predict_proba(X_val)
    lr_test_probs = best_logistic_model.predict_proba(X_test)
    all_results.append(
        evaluate_model_splits(
            model_name="Logistic Regression (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=lr_train_probs,
            p_val=lr_val_probs,
            p_test=lr_test_probs,
            hyperparams=best_logistic_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
            extra_info={"fit_time_sec": round(best_logistic_model.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(
        output_dir, "logistic_regression_tuned", lr_train_probs, lr_val_probs, lr_test_probs, split
    )

    # Bản đối chứng quá khớp Logistic Regression (phạt L2 yếu C = 1.0 trên 228 đặc trưng)
    lr_overfit_model = OneVsRestLogisticModel(C=1.0, max_iter=1000, seed=seed).fit(X_train, y_train)
    all_results.append(
        evaluate_model_splits(
            model_name="Logistic Regression (Weak Reg, C=1.0)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=lr_overfit_model.predict_proba(X_train),
            p_val=lr_overfit_model.predict_proba(X_val),
            p_test=lr_overfit_model.predict_proba(X_test),
            hyperparams=lr_overfit_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    # 3. Random Forest (One-vs-Rest)
    print("\n[3/5] Tuning & evaluating Random Forest (One-vs-Rest)...")
    rf_config = config["phase3_models"]["random_forest"]
    best_rf_model, rf_tuning_log = tune_random_forest(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_estimators=int(rf_config["n_estimators"]),
        max_depth_grid=[int(depth) for depth in rf_config["max_depth_grid"]],
        min_samples_leaf_grid=[int(leaf) for leaf in rf_config["min_samples_leaf_grid"]],
        max_features_grid=list(rf_config["max_features_grid"]),
        seed=seed,
    )
    tuning_logs["random_forest"] = rf_tuning_log
    print(
        f"  -> Best RF params: {best_rf_model.get_params()} | "
        f"fit_time={best_rf_model.fit_time_sec_:.2f}s"
    )

    rf_train_probs = best_rf_model.predict_proba(X_train)
    rf_val_probs = best_rf_model.predict_proba(X_val)
    rf_test_probs = best_rf_model.predict_proba(X_test)
    all_results.append(
        evaluate_model_splits(
            model_name="Random Forest (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=rf_train_probs,
            p_val=rf_val_probs,
            p_test=rf_test_probs,
            hyperparams=best_rf_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
            extra_info={"fit_time_sec": round(best_rf_model.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(
        output_dir, "random_forest_tuned", rf_train_probs, rf_val_probs, rf_test_probs, split
    )

    # Bản đối chứng quá khớp Random Forest (không giới hạn độ sâu cây)
    rf_overfit_model = OneVsRestRandomForestModel(
        n_estimators=int(rf_config["n_estimators"]),
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        seed=seed,
    ).fit(X_train, y_train)
    all_results.append(
        evaluate_model_splits(
            model_name="Random Forest (Unpruned Diag)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=rf_overfit_model.predict_proba(X_train),
            p_val=rf_overfit_model.predict_proba(X_val),
            p_test=rf_overfit_model.predict_proba(X_test),
            hyperparams=rf_overfit_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    # 4. LightGBM (One-vs-Rest)
    print("\n[4/5] Tuning & evaluating LightGBM (One-vs-Rest)...")
    lightgbm_config = config["phase3_models"]["lightgbm"]
    best_lgb_model, lgb_tuning_log = tune_lightgbm(
        X_train, y_train, X_val, y_val, lightgbm_config, seed=seed
    )
    tuning_logs["lightgbm"] = lgb_tuning_log
    print(
        f"  -> Best LightGBM params: {best_lgb_model.get_params()} | "
        f"fit_time={best_lgb_model.fit_time_sec_:.2f}s"
    )

    lgb_train_probs = best_lgb_model.predict_proba(X_train)
    lgb_val_probs = best_lgb_model.predict_proba(X_val)
    lgb_test_probs = best_lgb_model.predict_proba(X_test)
    all_results.append(
        evaluate_model_splits(
            model_name="LightGBM (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=lgb_train_probs,
            p_val=lgb_val_probs,
            p_test=lgb_test_probs,
            hyperparams=best_lgb_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
            extra_info={"fit_time_sec": round(best_lgb_model.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(
        output_dir, "lightgbm_tuned", lgb_train_probs, lgb_val_probs, lgb_test_probs, split
    )

    # Bản đối chứng quá khớp LightGBM (cấu hình mặc định không điều chuẩn)
    lgb_overfit_model = MultiLabelLightGBMModel(
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        reg_lambda=0.0,
        subsample=1.0,
        colsample_bytree=1.0,
        seed=seed,
    ).fit(X_train, y_train)
    all_results.append(
        evaluate_model_splits(
            model_name="LightGBM (Default Diag)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=lgb_overfit_model.predict_proba(X_train),
            p_val=lgb_overfit_model.predict_proba(X_val),
            p_test=lgb_overfit_model.predict_proba(X_test),
            hyperparams=lgb_overfit_model.get_params(),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    # 5. Phân tích tầm quan trọng đặc trưng & tổng hợp bảng Giai đoạn 2 + 3
    print("\n[5/5] Aggregating feature importances and building unified Phase 2 + Phase 3 report...")
    lr_group_importance = summarize_feature_group_importance(
        best_logistic_model.mean_abs_coefficients(), feature_dataset
    )
    rf_group_importance = summarize_feature_group_importance(
        best_rf_model.mean_feature_importances(), feature_dataset
    )
    lgb_group_importance = summarize_feature_group_importance(
        best_lgb_model.mean_feature_importances("gain"), feature_dataset
    )

    group_importance_df = pd.DataFrame(
        {
            "Logistic Regression (|coef|)": lr_group_importance,
            "Random Forest (Gini)": rf_group_importance,
            "LightGBM (Gain)": lgb_group_importance,
        }
    )
    group_importance_df.to_csv(output_dir / "phase3_feature_group_importance.csv")

    csv_path, json_path = persist_phase_results(
        output_dir=output_dir,
        results=all_results,
        split_summary=split_info,
        filename_prefix="phase3_ml",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "feature_metadata": {
                "total_features": len(feature_dataset.feature_names),
                "groups": group_sizes,
                "min_history": feature_dataset.min_history,
            },
            "feature_group_importance": group_importance_df.to_dict(),
            "tuning_logs": tuning_logs,
            "total_runtime_sec": round(time.perf_counter() - start_time, 2),
        },
    )

    phase2_csv_path = resolve_path("results/phase2/phase2_probabilistic_summary.csv")
    phase3_df = results_to_dataframe(all_results)
    if phase2_csv_path.exists():
        phase2_df = pd.read_csv(phase2_csv_path)
        combined_df = pd.concat([phase2_df, phase3_df], ignore_index=True)
    else:
        combined_df = phase3_df.copy()

    combined_df.to_csv(
        output_dir / "phases1_to_3_unified_benchmark.csv", index=False, encoding="utf-8"
    )
    plot_phase3_comparison(combined_df, group_importance_df, output_dir)

    display_columns = [
        "model_name",
        "train_log_loss",
        "val_log_loss",
        "test_log_loss",
        "overfit_gap_ll",
        "test_avg_hits6",
        "test_hit_rate_ge3_pct",
    ]
    print("\n--- Phase 3 ML Models Summary ---")
    print(phase3_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(
        f"\nTheoretical Uniform Reference: Avg Hits@6 = {THEORETICAL_AVG_HITS_AT_6:.4f} | "
        f"Hit Rate >= 3 = {THEORETICAL_HIT_RATE_GE_3*100:.2f}% | "
        f"Log Loss = {THEORETICAL_UNIFORM_LOG_LOSS:.6f}"
    )
    print(f"\nFeature Group Contribution:\n{group_importance_df.round(4).to_string()}")
    print(f"\nTotal Phase 3 runtime: {time.perf_counter() - start_time:.1f}s")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
