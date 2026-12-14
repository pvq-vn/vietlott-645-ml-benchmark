"""Kịch bản chạy Giai đoạn 4: Kết hợp mô hình (Soft Voting & Stacking trên tập Validation)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    THEORETICAL_AVG_HITS_AT_6,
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
from src.evaluation.split import ChronologicalSplit, create_chronological_split
from src.models.ensemble import (
    BallLevelStackingModel,
    compute_prediction_correlation_matrix,
    compute_weighted_average_probs,
    optimize_soft_voting_weights,
)

# Danh sách 9 mô hình nền ĐÃ TINH CHỈNH (Tuned) từ cả 3 trường phái (không chứa Overfit Diag)
BASE_MODEL_REGISTRY: list[dict[str, str]] = [
    {
        "slug": "smoothed_freq_static",
        "label": "Smoothed Freq (Static)",
        "family": "Probabilistic",
        "path": "results/phase2/predictions/smoothed_freq_static.npz",
    },
    {
        "slug": "smoothed_freq_expanding",
        "label": "Smoothed Freq (Expanding)",
        "family": "Probabilistic",
        "path": "results/phase2/predictions/smoothed_freq_expanding.npz",
    },
    {
        "slug": "markov_1st_static",
        "label": "Markov 1st (Static)",
        "family": "Probabilistic",
        "path": "results/phase2/predictions/markov_1st_static.npz",
    },
    {
        "slug": "markov_1st_expanding",
        "label": "Markov 1st (Expanding)",
        "family": "Probabilistic",
        "path": "results/phase2/predictions/markov_1st_expanding.npz",
    },
    {
        "slug": "logistic_regression_tuned",
        "label": "Logistic Reg (Tuned)",
        "family": "Machine Learning",
        "path": "results/phase3/predictions/logistic_regression_tuned.npz",
    },
    {
        "slug": "random_forest_tuned",
        "label": "Random Forest (Tuned)",
        "family": "Machine Learning",
        "path": "results/phase3/predictions/random_forest_tuned.npz",
    },
    {
        "slug": "lightgbm_tuned",
        "label": "LightGBM (Tuned)",
        "family": "Machine Learning",
        "path": "results/phase3/predictions/lightgbm_tuned.npz",
    },
    {
        "slug": "lstm_tuned",
        "label": "Sequence LSTM (Tuned)",
        "family": "Deep Learning",
        "path": "results/phase3b/predictions/lstm_tuned.npz",
    },
    {
        "slug": "mlp_tuned",
        "label": "Tabular MLP (Tuned)",
        "family": "Deep Learning",
        "path": "results/phase3b/predictions/mlp_tuned.npz",
    },
]


def load_base_predictions(split: ChronologicalSplit) -> list[dict[str, Any]]:
    """Nạp toàn bộ dự đoán .npz của các mô hình nền Tuned và kiểm tra khớp kích thước split."""
    loaded_models: list[dict[str, Any]] = []

    for entry in BASE_MODEL_REGISTRY:
        npz_path = resolve_path(entry["path"])
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Missing prediction artifact for {entry['label']}: {npz_path}. "
                f"Please run Phases 2, 3, and 3B first."
            )

        archive = np.load(npz_path)
        p_train_ml = archive["p_train_ml"].astype(np.float64)
        p_val = archive["p_val"].astype(np.float64)
        p_test = archive["p_test"].astype(np.float64)

        assert p_train_ml.shape == (split.n_train_ml, 45), f"Shape mismatch in {npz_path}"
        assert p_val.shape == (split.n_val, 45), f"Shape mismatch in {npz_path}"
        assert p_test.shape == (split.n_test, 45), f"Shape mismatch in {npz_path}"

        loaded_models.append(
            {
                **entry,
                "p_train_ml": p_train_ml,
                "p_val": p_val,
                "p_test": p_test,
            }
        )

    return loaded_models


def select_best_per_family_on_val(
    base_models: list[dict[str, Any]],
    y_val: np.ndarray,
) -> list[dict[str, Any]]:
    """Chọn đúng 1 mô hình đại diện tốt nhất ở mỗi trường phái (Probabilistic, ML, DL) theo Val Log Loss."""
    family_order = ["Probabilistic", "Machine Learning", "Deep Learning"]
    selected_models: list[dict[str, Any]] = []

    for family_name in family_order:
        best_model: dict[str, Any] | None = None
        best_val_loss = float("inf")

        for model_item in base_models:
            if model_item["family"] != family_name:
                continue
            val_loss = compute_log_loss(y_val, model_item["p_val"])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = model_item

        assert best_model is not None, f"No base model found for family {family_name}"
        selected_models.append(best_model)

    return selected_models


def plot_correlation_heatmap(
    model_labels: list[str],
    corr_matrix: np.ndarray,
    output_path: Path,
) -> None:
    """Vẽ heatmap ma trận tương quan dự đoán giữa các mô hình nền trên tập Validation."""
    figure, axis = plt.subplots(figsize=(9.5, 7.8), dpi=200)
    sns.heatmap(
        corr_matrix,
        xticklabels=model_labels,
        yticklabels=model_labels,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=axis,
    )
    axis.set_title(
        "Phase 4: Prediction Correlation Matrix Across 9 Tuned Base Models (Validation Set)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_weights_and_meta_coefficients(
    all_labels: list[str],
    soft_weights_all: np.ndarray,
    stack_logit_coefs_all: dict[str, float],
    output_path: Path,
) -> None:
    """Vẽ biểu đồ song song trọng số Soft Voting tối ưu và hệ số Stacking (Logit Space)."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=200)
    y_positions = np.arange(len(all_labels))

    # Bên trái: Trọng số Soft Voting (không âm, tổng = 1)
    axis_left = axes[0]
    axis_left.barh(y_positions, soft_weights_all, color="#2563EB", alpha=0.88)
    for idx, weight_val in enumerate(soft_weights_all):
        axis_left.text(
            weight_val + 0.015,
            idx,
            f"{weight_val:.3f}",
            va="center",
            fontsize=8.5,
        )
    axis_left.set_yticks(y_positions)
    axis_left.set_yticklabels(all_labels, fontsize=9)
    axis_left.invert_yaxis()
    axis_left.set_xlim(0.0, max(1.05, float(soft_weights_all.max()) + 0.15))
    axis_left.set_xlabel("Learned Weight (non-negative, sum = 1.0)")
    axis_left.set_title("Optimal Soft Voting Weights (SLSQP on Val)", fontweight="bold")
    axis_left.grid(axis="x", alpha=0.3)

    # Bên phải: Hệ số chuẩn hóa của Stacking Meta-Learner (Logit Space)
    axis_right = axes[1]
    coef_values = np.array([stack_logit_coefs_all[label] for label in all_labels], dtype=np.float64)
    coef_colors = ["#10B981" if value >= 0 else "#EF4444" for value in coef_values]
    axis_right.barh(y_positions, coef_values, color=coef_colors, alpha=0.88)
    axis_right.axvline(0.0, color="#111827", linewidth=1.0)
    axis_right.set_yticks(y_positions)
    axis_right.set_yticklabels([""] * len(all_labels))
    axis_right.invert_yaxis()
    axis_right.set_xlabel("Standardized L2 Logistic Coefficient (Meta-Learner on Val)")
    axis_right.set_title("Stacking Meta-Learner Coefficients (Logit Space)", fontweight="bold")
    axis_right.grid(axis="x", alpha=0.3)

    plt.suptitle(
        "Phase 4: Learned Ensemble Weights & Meta-Learner Coefficients (Zero Test Leakage)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_ensemble_vs_base_comparison(
    base_summary_rows: list[dict[str, Any]],
    ensemble_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """So sánh Test Log Loss và Test Avg Hits@6 giữa các mô hình đơn lẻ và mô hình Ensemble."""
    base_df = pd.DataFrame(base_summary_rows)
    combined_df = pd.concat([base_df, ensemble_df], ignore_index=True)

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.8), dpi=200)
    model_names = combined_df["model_name"].tolist()
    y_positions = np.arange(len(model_names))

    colors: list[str] = []
    for group_name in combined_df["model_group"]:
        if "Ensemble" in group_name:
            colors.append("#7C3AED")
        elif "Deep Learning" in group_name:
            colors.append("#F59E0B")
        elif "Machine Learning" in group_name:
            colors.append("#10B981")
        else:
            colors.append("#0EA5E9")

    # Biểu đồ trái: Test Log Loss
    axis_left = axes[0]
    axis_left.barh(y_positions, combined_df["test_log_loss"], color=colors, alpha=0.88)
    axis_left.axvline(
        THEORETICAL_UNIFORM_LOG_LOSS,
        linestyle="--",
        color="#111827",
        linewidth=1.5,
        label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.6f})",
    )
    x_min = min(THEORETICAL_UNIFORM_LOG_LOSS, float(combined_df["test_log_loss"].min())) - 0.0005
    x_max = float(combined_df["test_log_loss"].max()) + 0.0008
    axis_left.set_xlim(x_min, x_max)
    axis_left.set_yticks(y_positions)
    axis_left.set_yticklabels(model_names, fontsize=8.8)
    axis_left.invert_yaxis()
    axis_left.set_xlabel("Test Log Loss (Lower is Better)")
    axis_left.set_title("Out-of-Sample Calibration: Single Models vs Ensemble", fontweight="bold")
    axis_left.grid(axis="x", alpha=0.3)
    axis_left.legend(fontsize=8.5, loc="lower right")

    # Biểu đồ phải: Test Average Hits@6 + 95% Bootstrap CI
    axis_right = axes[1]
    hit_means = combined_df["test_avg_hits6"].to_numpy()
    err_low = hit_means - combined_df["test_hits6_ci_low"].to_numpy()
    err_high = combined_df["test_hits6_ci_high"].to_numpy() - hit_means

    axis_right.barh(
        y_positions,
        hit_means,
        xerr=[err_low, err_high],
        color=colors,
        alpha=0.88,
        capsize=3,
    )
    axis_right.axvline(
        THEORETICAL_AVG_HITS_AT_6,
        linestyle="--",
        color="#DC2626",
        linewidth=1.5,
        label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f})",
    )
    axis_right.set_yticks(y_positions)
    axis_right.set_yticklabels([""] * len(model_names))
    axis_right.invert_yaxis()
    axis_right.set_xlabel("Test Average Hits@6 (with 95% Bootstrap CI)")
    axis_right.set_title("Out-of-Sample Top-6 Hits: Single Models vs Ensemble", fontweight="bold")
    axis_right.grid(axis="x", alpha=0.3)
    axis_right.legend(fontsize=8.5, loc="lower right")

    plt.suptitle(
        "Phase 4: Standalone Tuned Models vs Ensemble (Soft Voting & Stacking)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Thực thi trọn gói Giai đoạn 4: Soft Voting, Stacking trên Validation và xuất biểu đồ."""
    start_time = time.perf_counter()
    config = load_config()
    seed = int(config["project"]["random_seed"])
    n_bootstrap = int(config["evaluation"]["bootstrap_samples"])
    min_history = int(config["features"]["min_history"])

    ens_config = config["phase4_ensemble"]
    stacking_c_grid = [float(value) for value in ens_config["stacking_c_grid"]]
    stacking_cv_splits = int(ens_config["stacking_cv_splits"])
    slsqp_restarts = int(ens_config["slsqp_restarts"])

    output_dir = resolve_path("results/phase4")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 4: Ensemble Learning (Soft Voting & Validation-Based Stacking)")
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
    y_val = y_all[split.val_slice]

    # 1. Nạp 9 mô hình nền Tuned và chọn bộ Top-3 Diverse (1 Prob + 1 ML + 1 DL) theo Val
    print("\n[1/4] Loading tuned base model predictions from Phases 2, 3, and 3B...")
    all_base_models = load_base_predictions(split)
    top3_models = select_best_per_family_on_val(all_base_models, y_val)

    all_labels = [item["label"] for item in all_base_models]
    top3_labels = [item["label"] for item in top3_models]
    print(f"  -> Loaded {len(all_base_models)} tuned base models: {all_labels}")
    print(f"  -> Selected Top-3 Diverse (strictly by Val Log Loss): {top3_labels}")

    # Tính ma trận tương quan dự đoán giữa các mô hình nền trên Val và Test
    val_corr_matrix = compute_prediction_correlation_matrix(
        all_labels, [item["p_val"] for item in all_base_models]
    )
    test_corr_matrix = compute_prediction_correlation_matrix(
        all_labels, [item["p_test"] for item in all_base_models]
    )

    ensemble_results: list[dict[str, Any]] = []
    weights_and_meta: dict[str, Any] = {
        "all_base_models": all_labels,
        "top3_diverse_models": top3_labels,
        "soft_voting": {},
        "stacking": {},
        "prediction_correlation_val": {
            "labels": all_labels,
            "matrix": val_corr_matrix.round(6).tolist(),
        },
        "prediction_correlation_test": {
            "labels": all_labels,
            "matrix": test_corr_matrix.round(6).tolist(),
        },
    }

    # Hàm tiện ích để chạy cả Equal-Weight & Weighted Soft Voting cho 1 nhóm mô hình nền
    model_groups_to_combine = [
        ("all9", "All 9 Base", all_base_models),
        ("top3", "Top-3 Diverse", top3_models),
    ]

    # 2. Nhóm 1 — Soft Voting (Trọng số đều & Trọng số tối ưu SLSQP trên Validation)
    print("\n[2/4] Building Soft Voting Ensembles (Equal-Weight & SLSQP Val-Optimized)...")
    soft_weights_all_for_plot = np.full(len(all_base_models), 1.0 / len(all_base_models))

    for group_slug, group_title, member_models in model_groups_to_combine:
        member_labels = [item["label"] for item in member_models]
        train_list = [item["p_train_ml"] for item in member_models]
        val_list = [item["p_val"] for item in member_models]
        test_list = [item["p_test"] for item in member_models]

        # 2a. Equal-Weight Soft Voting
        equal_weights = np.full(len(member_models), 1.0 / len(member_models), dtype=np.float64)
        eq_train = compute_weighted_average_probs(train_list, equal_weights)
        eq_val = compute_weighted_average_probs(val_list, equal_weights)
        eq_test = compute_weighted_average_probs(test_list, equal_weights)

        ensemble_results.append(
            evaluate_model_splits(
                model_name=f"Soft Voting Equal ({group_title})",
                model_group="Ensemble (Soft Voting)",
                y_all=y_all,
                split=split,
                p_train_ml=eq_train,
                p_val=eq_val,
                p_test=eq_test,
                hyperparams={"members": member_labels, "weights": equal_weights.round(6).tolist()},
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )
        save_prediction_artifact(
            output_dir, f"soft_voting_equal_{group_slug}", eq_train, eq_val, eq_test, split
        )

        # 2b. Val-Optimized Weighted Soft Voting (SLSQP đa điểm khởi tạo)
        opt_weights, opt_val_ll = optimize_soft_voting_weights(
            val_prob_matrices=val_list,
            y_val=y_val,
            n_restarts=slsqp_restarts,
            seed=seed,
        )
        if group_slug == "all9":
            soft_weights_all_for_plot = opt_weights

        wt_train = compute_weighted_average_probs(train_list, opt_weights)
        wt_val = compute_weighted_average_probs(val_list, opt_weights)
        wt_test = compute_weighted_average_probs(test_list, opt_weights)

        weight_map = {label: float(weight) for label, weight in zip(member_labels, opt_weights)}
        weights_and_meta["soft_voting"][group_slug] = {
            "members": member_labels,
            "optimized_val_log_loss": float(opt_val_ll),
            "weights": weight_map,
        }
        print(f"  -> Weighted Soft Voting ({group_title}) Val LL = {opt_val_ll:.6f}")
        for label, weight in weight_map.items():
            if weight >= 0.005:
                print(f"       {label:28s}: {weight:.4f}")

        ensemble_results.append(
            evaluate_model_splits(
                model_name=f"Soft Voting Weighted ({group_title})",
                model_group="Ensemble (Soft Voting)",
                y_all=y_all,
                split=split,
                p_train_ml=wt_train,
                p_val=wt_val,
                p_test=wt_test,
                hyperparams={"members": member_labels, "weights": weight_map},
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )
        save_prediction_artifact(
            output_dir, f"soft_voting_weighted_{group_slug}", wt_train, wt_val, wt_test, split
        )

    # 3. Nhóm 2 — Stacking trên Validation (Probability Space vs Logit Space)
    print("\n[3/4] Training Ball-Level Stacking Meta-Learners strictly on Validation (6,300 samples)...")
    stack_logit_coefs_all_for_plot: dict[str, float] = {}

    for group_slug, group_title, member_models in model_groups_to_combine:
        member_labels = [item["label"] for item in member_models]
        train_list = [item["p_train_ml"] for item in member_models]
        val_list = [item["p_val"] for item in member_models]
        test_list = [item["p_test"] for item in member_models]

        for space in ("probability", "logit"):
            stacker = BallLevelStackingModel(
                space=space,  # type: ignore[arg-type]
                c_grid=stacking_c_grid,
                n_cv_splits=stacking_cv_splits,
                seed=seed,
            )
            stacker.fit(val_list, y_val)

            st_train = stacker.predict_proba(train_list)
            st_val = stacker.predict_proba(val_list)
            st_test = stacker.predict_proba(test_list)

            meta_info = stacker.get_meta_coefficients(member_labels)
            meta_key = f"{group_slug}_{space}"
            weights_and_meta["stacking"][meta_key] = meta_info

            if group_slug == "all9" and space == "logit":
                stack_logit_coefs_all_for_plot = meta_info["standardized_coefficients"]

            space_label = "Prob Space" if space == "probability" else "Logit Space"
            model_display_name = f"Stacking LR ({space_label}, {group_title})"
            print(
                f"  -> {model_display_name:44s} | best_C={stacker.best_C_} | "
                f"Test LL={compute_log_loss(y_all[split.test_slice], st_test):.6f}"
            )

            ensemble_results.append(
                evaluate_model_splits(
                    model_name=model_display_name,
                    model_group="Ensemble (Stacking)",
                    y_all=y_all,
                    split=split,
                    p_train_ml=st_train,
                    p_val=st_val,
                    p_test=st_test,
                    hyperparams={
                        "members": member_labels,
                        "space": space,
                        "best_C": stacker.best_C_,
                        "trained_on": "validation_split_only",
                    },
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    extra_info=meta_info,
                )
            )
            save_prediction_artifact(
                output_dir, f"stacking_{space}_{group_slug}", st_train, st_val, st_test, split
            )

    # 4. Lưu toàn bộ báo cáo, trọng số và biểu đồ Giai đoạn 4
    print("\n[4/4] Saving Phase 4 summary, weights JSON, and comparison charts...")
    weights_json_path = output_dir / "phase4_weights_and_meta.json"
    weights_json_path.write_text(
        json.dumps(weights_and_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_runtime_sec = round(time.perf_counter() - start_time, 2)
    csv_path, json_path = persist_phase_results(
        output_dir=output_dir,
        results=ensemble_results,
        split_summary=split_info,
        filename_prefix="phase4_ensemble",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "weights_and_meta_file": "phase4_weights_and_meta.json",
            "total_runtime_sec": total_runtime_sec,
        },
    )

    # Tính nhanh bảng mô hình nền để vẽ biểu đồ đối chiếu trực tiếp với Ensemble
    base_eval_results: list[dict[str, Any]] = []
    for item in all_base_models:
        base_eval_results.append(
            evaluate_model_splits(
                model_name=item["label"],
                model_group=item["family"],
                y_all=y_all,
                split=split,
                p_train_ml=item["p_train_ml"],
                p_val=item["p_val"],
                p_test=item["p_test"],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )
    base_summary_rows = results_to_dataframe(base_eval_results).to_dict(orient="records")
    ensemble_df = results_to_dataframe(ensemble_results)

    plot_correlation_heatmap(
        all_labels, val_corr_matrix, output_dir / "phase4_prediction_correlation_heatmap.png"
    )
    plot_weights_and_meta_coefficients(
        all_labels,
        soft_weights_all_for_plot,
        stack_logit_coefs_all_for_plot,
        output_dir / "phase4_weights_and_coefficients.png",
    )
    plot_ensemble_vs_base_comparison(
        base_summary_rows, ensemble_df, output_dir / "phase4_ensemble_vs_base_comparison.png"
    )

    display_columns = [
        "model_name",
        "train_log_loss",
        "val_log_loss",
        "test_log_loss",
        "test_brier_score",
        "test_avg_hits6",
        "test_hit_rate_ge3_pct",
    ]
    print("\n--- Phase 4 Ensemble Results Summary ---")
    print(ensemble_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nTotal Phase 4 runtime: {total_runtime_sec:.2f}s")
    print(f"Saved: {csv_path}")
    print(f"Saved: {weights_json_path}")


if __name__ == "__main__":
    main()
