"""Kịch bản chạy Giai đoạn 2: Khung chia tập thời gian, mốc ngẫu nhiên đều và mô hình Xác suất."""

from __future__ import annotations

import sys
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
from src.evaluation.split import ChronologicalSplit, create_chronological_split
from src.models.baseline import UniformRandomBaseline
from src.models.probabilistic import FirstOrderMarkovModel, SmoothedFrequencyModel


def tune_smoothed_frequency(
    y_all: np.ndarray,
    split: ChronologicalSplit,
    alpha_grid: list[float],
    mode: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Chọn hệ số làm mượt Dirichlet alpha tốt nhất hoàn toàn theo Validation Log Loss."""
    y_train = y_all[split.train_slice]
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]

    tuning_log: list[dict[str, Any]] = []
    best_alpha = alpha_grid[0]
    best_val_log_loss = float("inf")

    for alpha_value in alpha_grid:
        model = SmoothedFrequencyModel(alpha=alpha_value, mode=mode)  # type: ignore[arg-type]
        model.fit(y_train)

        train_probs = model.predict_slice(y_all, split.min_history, split.train_end)
        val_probs = model.predict_slice(y_all, split.val_start, split.val_end)
        train_log_loss = compute_log_loss(y_train_ml, train_probs)
        val_log_loss = compute_log_loss(y_val, val_probs)

        tuning_log.append(
            {
                "alpha": float(alpha_value),
                "train_log_loss": train_log_loss,
                "val_log_loss": val_log_loss,
                "prob_std_val": float(val_probs.std()),
            }
        )
        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_alpha = float(alpha_value)

    return best_alpha, tuning_log


def tune_markov_chain(
    y_all: np.ndarray,
    split: ChronologicalSplit,
    alpha_grid: list[float],
    mode: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Chọn hệ số làm mượt alpha cho Xích Markov bậc 1 hoàn toàn theo Validation Log Loss."""
    y_train = y_all[split.train_slice]
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]

    tuning_log: list[dict[str, Any]] = []
    best_alpha = alpha_grid[0]
    best_val_log_loss = float("inf")

    for alpha_value in alpha_grid:
        model = FirstOrderMarkovModel(alpha=alpha_value, mode=mode)  # type: ignore[arg-type]
        model.fit(y_train)

        train_probs = model.predict_slice(y_all, split.min_history, split.train_end)
        val_probs = model.predict_slice(y_all, split.val_start, split.val_end)
        train_log_loss = compute_log_loss(y_train_ml, train_probs)
        val_log_loss = compute_log_loss(y_val, val_probs)

        tuning_log.append(
            {
                "alpha": float(alpha_value),
                "train_log_loss": train_log_loss,
                "val_log_loss": val_log_loss,
                "prob_std_val": float(val_probs.std()),
            }
        )
        if val_log_loss < best_val_log_loss:
            best_val_log_loss = val_log_loss
            best_alpha = float(alpha_value)

    return best_alpha, tuning_log


def plot_smoothing_curves(
    freq_log: list[dict[str, Any]],
    markov_log: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Vẽ đường cong Train vs Validation Log Loss theo độ mạnh làm mượt alpha."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    chart_specs = [
        (axes[0], freq_log, "Smoothed Historical Frequency (Static Fit)"),
        (axes[1], markov_log, "First-Order Markov Chain (45x45 Transition)"),
    ]
    for axis, tuning_records, chart_title in chart_specs:
        log_df = pd.DataFrame(tuning_records)
        # Đặt alpha = 0 tại vị trí 0.1 để vẽ được trên trục logarit
        x_values = log_df["alpha"].replace(0.0, 0.1)
        axis.plot(
            x_values,
            log_df["train_log_loss"],
            marker="o",
            label="Train Log Loss",
            color="#2563EB",
        )
        axis.plot(
            x_values,
            log_df["val_log_loss"],
            marker="s",
            label="Validation Log Loss",
            color="#DC2626",
        )
        axis.axhline(
            THEORETICAL_UNIFORM_LOG_LOSS,
            linestyle="--",
            color="#4B5563",
            label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.6f})",
        )
        axis.set_xscale("log")
        axis.set_title(chart_title, fontsize=11, fontweight="bold")
        axis.set_xlabel("Dirichlet Smoothing Strength (alpha, log scale; 0 shown at 0.1)")
        axis.set_ylabel("Binary Cross-Entropy (Log Loss)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8.5)

    plt.suptitle(
        "Phase 2: Bias-Variance & Overfitting Curve vs Smoothing Parameter",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _evaluate_and_save_probabilistic_model(
    model: SmoothedFrequencyModel | FirstOrderMarkovModel,
    model_name: str,
    model_group: str,
    model_slug: str | None,
    y_all: np.ndarray,
    split: ChronologicalSplit,
    output_dir: Path,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Dự đoán đồng nhất trên 3 tập Train/Val/Test, chấm điểm và lưu artifact .npz nếu cần."""
    train_probs = model.predict_slice(y_all, split.min_history, split.train_end)
    val_probs = model.predict_slice(y_all, split.val_start, split.val_end)
    test_probs = model.predict_slice(y_all, split.test_start, split.test_end)

    result = evaluate_model_splits(
        model_name=model_name,
        model_group=model_group,
        y_all=y_all,
        split=split,
        p_train_ml=train_probs,
        p_val=val_probs,
        p_test=test_probs,
        hyperparams=model.get_params(),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    if model_slug is not None:
        save_prediction_artifact(output_dir, model_slug, train_probs, val_probs, test_probs, split)
    return result


def main() -> None:
    """Thực thi toàn bộ quy trình Giai đoạn 2: Baseline và Mô hình Xác suất."""
    config = load_config()
    seed = int(config["project"]["random_seed"])
    n_bootstrap = int(config["evaluation"]["bootstrap_samples"])
    monte_carlo_trials = int(config["evaluation"]["monte_carlo_trials"])
    min_history = int(config["features"]["min_history"])

    output_dir = resolve_path("results/phase2")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 2: Chronological Evaluation Pipeline & Probabilistic Models")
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

    print("\n--- Chronological Split (75% / 10% / 15%) ---")
    for partition_name in ("train", "val", "test"):
        part = split_info[partition_name]
        print(
            f"  {partition_name.upper():5s}: {part['count']:4d} draws ({part['ratio']*100:5.2f}%) "
            f"| #{part['first_draw_id']} ({part['first_date']}) -> "
            f"#{part['last_draw_id']} ({part['last_date']})"
        )
    print(
        f"  Aligned Train eval slice (post-{min_history} burn-in): {split.n_train_ml} draws "
        f"(#{split_info['train']['ml_first_draw_id']} -> #{split_info['train']['last_draw_id']})"
    )

    all_results: list[dict[str, Any]] = []

    # 1. Mốc đối chứng ngẫu nhiên đều (Uniform Random Baseline) + Monte Carlo 1.000 lượt
    print("\n[1/4] Evaluating Uniform Random Baseline + Monte Carlo (1,000 trials)...")
    baseline_model = UniformRandomBaseline(seed=seed)
    base_train_probs = baseline_model.predict_proba(split.n_train_ml)
    base_val_probs = baseline_model.predict_proba(split.n_val)
    base_test_probs = baseline_model.predict_proba(split.n_test)

    monte_carlo_test = baseline_model.run_monte_carlo(
        y_all[split.test_slice], n_trials=monte_carlo_trials, seed=seed
    )
    monte_carlo_val = baseline_model.run_monte_carlo(
        y_all[split.val_slice], n_trials=monte_carlo_trials, seed=seed + 1
    )

    baseline_result = evaluate_model_splits(
        model_name="Uniform Random Baseline",
        model_group="Baseline",
        y_all=y_all,
        split=split,
        p_train_ml=base_train_probs,
        p_val=base_val_probs,
        p_test=base_test_probs,
        hyperparams=baseline_model.get_params(),
        n_bootstrap=n_bootstrap,
        seed=seed,
        extra_info={"monte_carlo_val": monte_carlo_val, "monte_carlo_test": monte_carlo_test},
    )
    all_results.append(baseline_result)
    save_prediction_artifact(
        output_dir, "uniform_baseline", base_train_probs, base_val_probs, base_test_probs, split
    )

    # 2. Mô hình Tần suất lịch sử có làm mượt Dirichlet (Static, Expanding, và đối chứng MLE alpha=0)
    print("\n[2/4] Tuning Smoothed Historical Frequency (Dirichlet Smoothing)...")
    freq_alpha_grid: list[float] = []
    for alpha_item in config["phase2_models"]["smoothed_frequency"]["alpha_grid"]:
        freq_alpha_grid.append(float(alpha_item))

    y_train_full = y_all[split.train_slice]

    best_alpha_freq_static, freq_static_log = tune_smoothed_frequency(
        y_all, split, freq_alpha_grid, mode="static"
    )
    freq_static_model = SmoothedFrequencyModel(alpha=best_alpha_freq_static, mode="static").fit(
        y_train_full
    )
    all_results.append(
        _evaluate_and_save_probabilistic_model(
            model=freq_static_model,
            model_name="Smoothed Frequency (Static)",
            model_group="Probabilistic",
            model_slug="smoothed_freq_static",
            y_all=y_all,
            split=split,
            output_dir=output_dir,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    best_alpha_freq_exp, freq_exp_log = tune_smoothed_frequency(
        y_all, split, freq_alpha_grid, mode="expanding"
    )
    freq_exp_model = SmoothedFrequencyModel(alpha=best_alpha_freq_exp, mode="expanding").fit(
        y_train_full
    )
    all_results.append(
        _evaluate_and_save_probabilistic_model(
            model=freq_exp_model,
            model_name="Smoothed Frequency (Expanding)",
            model_group="Probabilistic",
            model_slug="smoothed_freq_expanding",
            y_all=y_all,
            split=split,
            output_dir=output_dir,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )
    print(
        f"  -> Best alpha (Static): {best_alpha_freq_static} | "
        f"Best alpha (Expanding): {best_alpha_freq_exp}"
    )

    # Bản đối chứng không làm mượt (MLE, alpha=0) để minh họa hiện tượng quá khớp mẫu nhỏ
    freq_mle_model = SmoothedFrequencyModel(alpha=0.0, mode="static").fit(y_train_full)
    all_results.append(
        _evaluate_and_save_probabilistic_model(
            model=freq_mle_model,
            model_name="Unsmoothed Frequency (MLE, alpha=0)",
            model_group="Probabilistic (Ablation)",
            model_slug=None,
            y_all=y_all,
            split=split,
            output_dir=output_dir,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    # 3. Xích Markov bậc 1 (Static và Expanding)
    print("\n[3/4] Tuning First-Order Markov Chain (45x45 Transition Matrix)...")
    markov_alpha_grid: list[float] = []
    for alpha_item in config["phase2_models"]["markov_chain"]["alpha_grid"]:
        markov_alpha_grid.append(float(alpha_item))

    best_alpha_mk_static, markov_static_log = tune_markov_chain(
        y_all, split, markov_alpha_grid, mode="static"
    )
    markov_static_model = FirstOrderMarkovModel(alpha=best_alpha_mk_static, mode="static").fit(
        y_train_full
    )
    all_results.append(
        _evaluate_and_save_probabilistic_model(
            model=markov_static_model,
            model_name="Markov Chain 1st-Order (Static)",
            model_group="Probabilistic",
            model_slug="markov_1st_static",
            y_all=y_all,
            split=split,
            output_dir=output_dir,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )

    best_alpha_mk_exp, markov_exp_log = tune_markov_chain(
        y_all, split, markov_alpha_grid, mode="expanding"
    )
    markov_exp_model = FirstOrderMarkovModel(alpha=best_alpha_mk_exp, mode="expanding").fit(
        y_train_full
    )
    all_results.append(
        _evaluate_and_save_probabilistic_model(
            model=markov_exp_model,
            model_name="Markov Chain 1st-Order (Expanding)",
            model_group="Probabilistic",
            model_slug="markov_1st_expanding",
            y_all=y_all,
            split=split,
            output_dir=output_dir,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )
    print(
        f"  -> Best alpha (Static): {best_alpha_mk_static} | "
        f"Best alpha (Expanding): {best_alpha_mk_exp}"
    )

    # 4. Lưu bảng báo cáo và biểu đồ đường cong làm mượt
    print("\n[4/4] Saving Phase 2 summary, tuning logs, and smoothing diagnostic plot...")
    csv_path, json_path = persist_phase_results(
        output_dir=output_dir,
        results=all_results,
        split_summary=split_info,
        filename_prefix="phase2_probabilistic",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "tuning_logs": {
                "smoothed_freq_static": freq_static_log,
                "smoothed_freq_expanding": freq_exp_log,
                "markov_static": markov_static_log,
                "markov_expanding": markov_exp_log,
            },
        },
    )
    plot_smoothing_curves(
        freq_static_log, markov_static_log, output_dir / "phase2_smoothing_curves.png"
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
    print("\n--- Phase 2 Results Summary ---")
    print(summary_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(
        f"\nTheoretical Uniform Reference: Avg Hits@6 = {THEORETICAL_AVG_HITS_AT_6:.4f} | "
        f"Hit Rate >= 3 = {THEORETICAL_HIT_RATE_GE_3*100:.2f}% | "
        f"Log Loss = {THEORETICAL_UNIFORM_LOG_LOSS:.6f}"
    )
    print(
        f"Monte Carlo Test Baseline (1000 trials): Avg Hits@6 = {monte_carlo_test['avg_hits_mean']:.4f} "
        f"± {monte_carlo_test['avg_hits_std']:.4f} | Hit Rate >= 3 = "
        f"{monte_carlo_test['hit_rate_ge_3_mean_pct']:.2f}% ± "
        f"{monte_carlo_test['hit_rate_ge_3_std_pct']:.2f}%"
    )
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
