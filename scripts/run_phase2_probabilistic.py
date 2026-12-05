"""Phase 2 entrypoint: Build chronological evaluation pipeline and run Baseline & Probabilistic models."""

from __future__ import annotations

import json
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
    """Tune Dirichlet smoothing alpha strictly on Validation Log Loss."""
    y_train = y_all[split.train_slice]
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]

    tuning_log: list[dict[str, Any]] = []
    best_alpha = alpha_grid[0]
    best_val_ll = float("inf")

    for alpha in alpha_grid:
        model = SmoothedFrequencyModel(alpha=alpha, mode=mode)  # type: ignore[arg-type]
        model.fit(y_train)
        p_tr = model.predict_slice(y_all, split.min_history, split.train_end)
        p_va = model.predict_slice(y_all, split.val_start, split.val_end)
        tr_ll = compute_log_loss(y_train_ml, p_tr)
        va_ll = compute_log_loss(y_val, p_va)
        tuning_log.append(
            {
                "alpha": float(alpha),
                "train_log_loss": tr_ll,
                "val_log_loss": va_ll,
                "prob_std_val": float(p_va.std()),
            }
        )
        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_alpha = float(alpha)

    return best_alpha, tuning_log


def tune_markov_chain(
    y_all: np.ndarray,
    split: ChronologicalSplit,
    alpha_grid: list[float],
    mode: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Tune 1st-Order Markov transition smoothing alpha strictly on Validation Log Loss."""
    y_train = y_all[split.train_slice]
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]

    tuning_log: list[dict[str, Any]] = []
    best_alpha = alpha_grid[0]
    best_val_ll = float("inf")

    for alpha in alpha_grid:
        model = FirstOrderMarkovModel(alpha=alpha, mode=mode)  # type: ignore[arg-type]
        model.fit(y_train)
        p_tr = model.predict_slice(y_all, split.min_history, split.train_end)
        p_va = model.predict_slice(y_all, split.val_start, split.val_end)
        tr_ll = compute_log_loss(y_train_ml, p_tr)
        va_ll = compute_log_loss(y_val, p_va)
        tuning_log.append(
            {
                "alpha": float(alpha),
                "train_log_loss": tr_ll,
                "val_log_loss": va_ll,
                "prob_std_val": float(p_va.std()),
            }
        )
        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_alpha = float(alpha)

    return best_alpha, tuning_log


def plot_smoothing_curves(
    freq_log: list[dict[str, Any]],
    markov_log: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Train vs Validation Log Loss curves across Dirichlet smoothing alpha."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    for ax, log, title in [
        (axes[0], freq_log, "Smoothed Historical Frequency (Static Fit)"),
        (axes[1], markov_log, "First-Order Markov Chain (45x45 Transition)"),
    ]:
        df_log = pd.DataFrame(log)
        x_vals = df_log["alpha"].replace(0.0, 0.1)  # Plot alpha=0 at 0.1 on log axis
        ax.plot(x_vals, df_log["train_log_loss"], marker="o", label="Train Log Loss", color="#2563EB")
        ax.plot(x_vals, df_log["val_log_loss"], marker="s", label="Validation Log Loss", color="#DC2626")
        ax.axhline(
            THEORETICAL_UNIFORM_LOG_LOSS,
            linestyle="--",
            color="#4B5563",
            label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.6f})",
        )
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Dirichlet Smoothing Strength (alpha, log scale; 0 shown at 0.1)")
        ax.set_ylabel("Binary Cross-Entropy (Log Loss)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.suptitle("Phase 2: Bias-Variance & Overfitting Curve vs Smoothing Parameter", fontsize=12, fontweight="bold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    mc_trials = int(cfg["evaluation"]["monte_carlo_trials"])
    min_history = int(cfg["features"]["min_history"])
    out_dir = resolve_path("results/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 2: Chronological Evaluation Pipeline & Probabilistic Models")
    print("=" * 72)

    df, y_all = load_processed_dataset()
    split = create_chronological_split(
        n_total=len(df),
        train_ratio=float(cfg["split"]["train_ratio"]),
        val_ratio=float(cfg["split"]["val_ratio"]),
        test_ratio=float(cfg["split"]["test_ratio"]),
        min_history=min_history,
        df=df,
    )
    split_info = split.summary(df)
    print("\n--- Chronological Split (75% / 10% / 15%) ---")
    for name in ("train", "val", "test"):
        s = split_info[name]
        print(
            f"  {name.upper():5s}: {s['count']:4d} draws ({s['ratio']*100:5.2f}%) "
            f"| #{s['first_draw_id']} ({s['first_date']}) -> #{s['last_draw_id']} ({s['last_date']})"
        )
    print(
        f"  Aligned Train eval slice (post-{min_history} burn-in): {split.n_train_ml} draws "
        f"(#{split_info['train']['ml_first_draw_id']} -> #{split_info['train']['last_draw_id']})"
    )

    results: list[dict[str, Any]] = []

    # 1. Uniform Random Baseline
    print("\n[1/4] Evaluating Uniform Random Baseline + Monte Carlo (1,000 trials)...")
    baseline = UniformRandomBaseline(seed=seed)
    p_tr_base = baseline.predict_proba(split.n_train_ml)
    p_va_base = baseline.predict_proba(split.n_val)
    p_te_base = baseline.predict_proba(split.n_test)
    mc_test = baseline.run_monte_carlo(y_all[split.test_slice], n_trials=mc_trials, seed=seed)
    mc_val = baseline.run_monte_carlo(y_all[split.val_slice], n_trials=mc_trials, seed=seed + 1)

    res_base = evaluate_model_splits(
        model_name="Uniform Random Baseline",
        model_group="Baseline",
        y_all=y_all,
        split=split,
        p_train_ml=p_tr_base,
        p_val=p_va_base,
        p_test=p_te_base,
        hyperparams=baseline.get_params(),
        n_bootstrap=n_boot,
        seed=seed,
        extra_info={"monte_carlo_val": mc_val, "monte_carlo_test": mc_test},
    )
    results.append(res_base)
    save_prediction_artifact(out_dir, "uniform_baseline", p_tr_base, p_va_base, p_te_base, split)

    # 2. Smoothed Historical Frequency (Static Fit on Train + Expanding Causal Ablation)
    print("\n[2/4] Tuning Smoothed Historical Frequency (Dirichlet Smoothing)...")
    freq_grid = [float(a) for a in cfg["phase2_models"]["smoothed_frequency"]["alpha_grid"]]

    # 2a. Static fit (clean Train vs Test overfitting comparison)
    best_alpha_freq_static, freq_static_log = tune_smoothed_frequency(y_all, split, freq_grid, mode="static")
    freq_static = SmoothedFrequencyModel(alpha=best_alpha_freq_static, mode="static").fit(y_all[split.train_slice])
    p_tr_fs = freq_static.predict_slice(y_all, split.min_history, split.train_end)
    p_va_fs = freq_static.predict_slice(y_all, split.val_start, split.val_end)
    p_te_fs = freq_static.predict_slice(y_all, split.test_start, split.test_end)
    results.append(
        evaluate_model_splits(
            model_name="Smoothed Frequency (Static)",
            model_group="Probabilistic",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_fs,
            p_val=p_va_fs,
            p_test=p_te_fs,
            hyperparams=freq_static.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )
    save_prediction_artifact(out_dir, "smoothed_freq_static", p_tr_fs, p_va_fs, p_te_fs, split)

    # 2b. Expanding causal fit (updates counts 1..t-1 online)
    best_alpha_freq_exp, freq_exp_log = tune_smoothed_frequency(y_all, split, freq_grid, mode="expanding")
    freq_exp = SmoothedFrequencyModel(alpha=best_alpha_freq_exp, mode="expanding").fit(y_all[split.train_slice])
    p_tr_fe = freq_exp.predict_slice(y_all, split.min_history, split.train_end)
    p_va_fe = freq_exp.predict_slice(y_all, split.val_start, split.val_end)
    p_te_fe = freq_exp.predict_slice(y_all, split.test_start, split.test_end)
    results.append(
        evaluate_model_splits(
            model_name="Smoothed Frequency (Expanding)",
            model_group="Probabilistic",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_fe,
            p_val=p_va_fe,
            p_test=p_te_fe,
            hyperparams=freq_exp.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )
    save_prediction_artifact(out_dir, "smoothed_freq_expanding", p_tr_fe, p_va_fe, p_te_fe, split)
    print(f"  -> Best alpha (Static): {best_alpha_freq_static} | Best alpha (Expanding): {best_alpha_freq_exp}")

    # Also log raw unsmoothed MLE (alpha=0) to showcase in-sample overfitting clearly
    freq_mle = SmoothedFrequencyModel(alpha=0.0, mode="static").fit(y_all[split.train_slice])
    p_tr_mle = freq_mle.predict_slice(y_all, split.min_history, split.train_end)
    p_va_mle = freq_mle.predict_slice(y_all, split.val_start, split.val_end)
    p_te_mle = freq_mle.predict_slice(y_all, split.test_start, split.test_end)
    results.append(
        evaluate_model_splits(
            model_name="Unsmoothed Frequency (MLE, alpha=0)",
            model_group="Probabilistic (Ablation)",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_mle,
            p_val=p_va_mle,
            p_test=p_te_mle,
            hyperparams=freq_mle.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )

    # 3. First-Order Markov Chain (Static & Expanding)
    print("\n[3/4] Tuning First-Order Markov Chain (45x45 Transition Matrix)...")
    markov_grid = [float(a) for a in cfg["phase2_models"]["markov_chain"]["alpha_grid"]]

    best_alpha_mk_static, mk_static_log = tune_markov_chain(y_all, split, markov_grid, mode="static")
    mk_static = FirstOrderMarkovModel(alpha=best_alpha_mk_static, mode="static").fit(y_all[split.train_slice])
    p_tr_ms = mk_static.predict_slice(y_all, split.min_history, split.train_end)
    p_va_ms = mk_static.predict_slice(y_all, split.val_start, split.val_end)
    p_te_ms = mk_static.predict_slice(y_all, split.test_start, split.test_end)
    results.append(
        evaluate_model_splits(
            model_name="Markov Chain 1st-Order (Static)",
            model_group="Probabilistic",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_ms,
            p_val=p_va_ms,
            p_test=p_te_ms,
            hyperparams=mk_static.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )
    save_prediction_artifact(out_dir, "markov_1st_static", p_tr_ms, p_va_ms, p_te_ms, split)

    best_alpha_mk_exp, mk_exp_log = tune_markov_chain(y_all, split, markov_grid, mode="expanding")
    mk_exp = FirstOrderMarkovModel(alpha=best_alpha_mk_exp, mode="expanding").fit(y_all[split.train_slice])
    p_tr_me = mk_exp.predict_slice(y_all, split.min_history, split.train_end)
    p_va_me = mk_exp.predict_slice(y_all, split.val_start, split.val_end)
    p_te_me = mk_exp.predict_slice(y_all, split.test_start, split.test_end)
    results.append(
        evaluate_model_splits(
            model_name="Markov Chain 1st-Order (Expanding)",
            model_group="Probabilistic",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_me,
            p_val=p_va_me,
            p_test=p_te_me,
            hyperparams=mk_exp.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )
    save_prediction_artifact(out_dir, "markov_1st_expanding", p_tr_me, p_va_me, p_te_me, split)
    print(f"  -> Best alpha (Static): {best_alpha_mk_static} | Best alpha (Expanding): {best_alpha_mk_exp}")

    # 4. Save reports and plots
    print("\n[4/4] Saving Phase 2 summary, tuning logs, and smoothing diagnostic plot...")
    csv_path, json_path = persist_phase_results(
        output_dir=out_dir,
        results=results,
        split_summary=split_info,
        filename_prefix="phase2_probabilistic",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "tuning_logs": {
                "smoothed_freq_static": freq_static_log,
                "smoothed_freq_expanding": freq_exp_log,
                "markov_static": mk_static_log,
                "markov_expanding": mk_exp_log,
            },
        },
    )
    plot_smoothing_curves(freq_static_log, mk_static_log, out_dir / "phase2_smoothing_curves.png")

    summary_df = results_to_dataframe(results)
    print("\n--- Phase 2 Results Summary ---")
    print(
        summary_df[
            [
                "model_name",
                "train_log_loss",
                "val_log_loss",
                "test_log_loss",
                "overfit_gap_ll",
                "test_avg_hits6",
                "test_hit_rate_ge3_pct",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )
    print(
        f"\nTheoretical Uniform Reference: Avg Hits@6 = {THEORETICAL_AVG_HITS_AT_6:.4f} | "
        f"Hit Rate >= 3 = {THEORETICAL_HIT_RATE_GE_3*100:.2f}% | "
        f"Log Loss = {THEORETICAL_UNIFORM_LOG_LOSS:.6f}"
    )
    print(
        f"Monte Carlo Test Baseline (1000 trials): Avg Hits@6 = {mc_test['avg_hits_mean']:.4f} "
        f"± {mc_test['avg_hits_std']:.4f} | Hit Rate >= 3 = {mc_test['hit_rate_ge_3_mean_pct']:.2f}% "
        f"± {mc_test['hit_rate_ge_3_std_pct']:.2f}%"
    )
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
