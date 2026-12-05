"""Phase 3 entrypoint: Build leak-free features, tune & train ML models, and benchmark vs Phase 2."""

from __future__ import annotations

import itertools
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
    """Tune Logistic Regression L2 regularization C on Validation Log Loss."""
    logs: list[dict[str, Any]] = []
    best_model: OneVsRestLogisticModel | None = None
    best_val_ll = float("inf")

    for c_val in c_grid:
        model = OneVsRestLogisticModel(C=c_val, max_iter=max_iter, seed=seed).fit(X_train, y_train)
        tr_ll = compute_log_loss(y_train, model.predict_proba(X_train))
        va_ll = compute_log_loss(y_val, model.predict_proba(X_val))
        logs.append(
            {
                "C": float(c_val),
                "train_log_loss": tr_ll,
                "val_log_loss": va_ll,
                "overfit_gap_val_ll": va_ll - tr_ll,
                "fit_time_sec": round(model.fit_time_sec_, 3),
            }
        )
        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_model = model

    assert best_model is not None
    return best_model, logs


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
    """Tune Random Forest complexity hyperparameters strictly on Validation Log Loss."""
    logs: list[dict[str, Any]] = []
    best_model: OneVsRestRandomForestModel | None = None
    best_val_ll = float("inf")

    for max_depth, min_leaf, max_feat in itertools.product(
        max_depth_grid, min_samples_leaf_grid, max_features_grid
    ):
        model = OneVsRestRandomForestModel(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features=max_feat,
            seed=seed,
        ).fit(X_train, y_train)
        tr_ll = compute_log_loss(y_train, model.predict_proba(X_train))
        va_ll = compute_log_loss(y_val, model.predict_proba(X_val))
        logs.append(
            {
                "max_depth": max_depth,
                "min_samples_leaf": min_leaf,
                "max_features": str(max_feat),
                "train_log_loss": tr_ll,
                "val_log_loss": va_ll,
                "overfit_gap_val_ll": va_ll - tr_ll,
                "fit_time_sec": round(model.fit_time_sec_, 3),
            }
        )
        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_model = model

    assert best_model is not None
    return best_model, logs


def tune_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg_lgb: dict[str, Any],
    seed: int,
) -> tuple[MultiLabelLightGBMModel, list[dict[str, Any]]]:
    """Tune LightGBM regularization & tree complexity strictly on Validation Log Loss."""
    logs: list[dict[str, Any]] = []
    best_model: MultiLabelLightGBMModel | None = None
    best_val_ll = float("inf")

    # Structured search focused on high-noise regularization spectrum
    candidates: list[dict[str, Any]] = []
    for lr in cfg_lgb["learning_rate_grid"]:
        for max_depth, num_leaves in [(2, 4), (3, 7), (4, 15)]:
            for min_child in cfg_lgb["min_child_samples_grid"]:
                for reg_lambda in cfg_lgb["reg_lambda_grid"]:
                    for n_est in cfg_lgb["n_estimators_grid"]:
                        # Keep grid compact & purposeful: pair higher lr with fewer trees and lower lr with all
                        if lr >= 0.03 and n_est == 200 and max_depth >= 4:
                            continue
                        candidates.append(
                            {
                                "learning_rate": float(lr),
                                "max_depth": int(max_depth),
                                "num_leaves": int(num_leaves),
                                "min_child_samples": int(min_child),
                                "reg_lambda": float(reg_lambda),
                                "n_estimators": int(n_est),
                            }
                        )

    print(f"  -> Evaluating {len(candidates)} LightGBM hyperparameter configurations on Validation...")
    for idx, params in enumerate(candidates, start=1):
        model = MultiLabelLightGBMModel(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            reg_lambda=params["reg_lambda"],
            subsample=float(cfg_lgb["subsample"]),
            colsample_bytree=float(cfg_lgb["colsample_bytree"]),
            seed=seed,
        ).fit(X_train, y_train)
        tr_ll = compute_log_loss(y_train, model.predict_proba(X_train))
        va_ll = compute_log_loss(y_val, model.predict_proba(X_val))
        logs.append(
            {
                **params,
                "train_log_loss": tr_ll,
                "val_log_loss": va_ll,
                "overfit_gap_val_ll": va_ll - tr_ll,
                "fit_time_sec": round(model.fit_time_sec_, 3),
            }
        )
        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_model = model
        if idx % 20 == 0 or idx == len(candidates):
            print(f"     [{idx}/{len(candidates)}] Current best Val Log Loss = {best_val_ll:.6f}")

    assert best_model is not None
    return best_model, logs


def summarize_feature_group_importance(
    importances: np.ndarray,
    feat_ds: FeatureDataset,
) -> dict[str, float]:
    """Aggregate normalized feature importance by feature group."""
    arr = np.asarray(importances, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0:
        return {g: 0.0 for g in feat_ds.feature_groups}
    return {
        group: float(arr[cols].sum() / total)
        for group, cols in feat_ds.feature_groups.items()
    }


def plot_phase3_comparison(
    combined_df: pd.DataFrame,
    group_imp_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create publication-grade comparison charts for Log Loss overfitting, Hits@6, and feature groups."""
    # Plot 1: Train vs Val vs Test Log Loss (Overfitting Analysis)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    models = combined_df["model_name"].tolist()
    y_pos = np.arange(len(models))
    h = 0.26

    ax0 = axes[0]
    ax0.barh(y_pos - h, combined_df["train_log_loss"], height=h, label="Train Log Loss", color="#3B82F6")
    ax0.barh(y_pos, combined_df["val_log_loss"], height=h, label="Val Log Loss", color="#F59E0B")
    ax0.barh(y_pos + h, combined_df["test_log_loss"], height=h, label="Test Log Loss", color="#EF4444")
    ax0.axvline(
        THEORETICAL_UNIFORM_LOG_LOSS,
        linestyle="--",
        linewidth=1.5,
        color="#111827",
        label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.4f})",
    )
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(models, fontsize=9)
    ax0.invert_yaxis()
    ax0.set_xlabel("Binary Cross-Entropy (Log Loss) — Lower is Better")
    ax0.set_title("Probability Calibration & Overfitting (Train vs Val vs Test)", fontweight="bold")
    ax0.grid(axis="x", alpha=0.3)
    ax0.legend(fontsize=8, loc="lower right")

    # Plot 2: Test Average Hits@6 with 95% Bootstrap CI
    ax1 = axes[1]
    means = combined_df["test_avg_hits6"].to_numpy()
    ci_low = means - combined_df["test_hits6_ci_low"].to_numpy()
    ci_high = combined_df["test_hits6_ci_high"].to_numpy() - means
    colors = [
        "#6B7280" if "Baseline" in g else ("#0EA5E9" if "Probabilistic" in g else "#10B981")
        for g in combined_df["model_group"]
    ]
    ax1.barh(y_pos, means, xerr=[ci_low, ci_high], height=0.55, color=colors, alpha=0.85, capsize=3)
    ax1.axvline(
        THEORETICAL_AVG_HITS_AT_6,
        linestyle="--",
        linewidth=1.5,
        color="#DC2626",
        label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f} hits/draw)",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([""] * len(models))
    ax1.invert_yaxis()
    ax1.set_xlabel("Test Average Hits@6 (with 95% Bootstrap CI)")
    ax1.set_title("Out-of-Sample Top-6 Matching Performance (Test Set)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Phases 2 & 3 Unified Benchmark: Baseline vs Probabilistic vs ML Models", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "phase3_unified_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 1b: Zoomed-in view for primary tuned models (excluding unregularized overfit diagnostics)
    primary_df = combined_df[
        ~combined_df["model_group"].str.contains("Diag|Ablation", case=False, na=False)
    ].reset_index(drop=True)
    if len(primary_df) > 0:
        fig_z, axes_z = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)
        p_models = primary_df["model_name"].tolist()
        py = np.arange(len(p_models))
        h = 0.25

        ax_l = axes_z[0]
        ax_l.barh(py - h, primary_df["train_log_loss"], height=h, label="Train Log Loss", color="#3B82F6")
        ax_l.barh(py, primary_df["val_log_loss"], height=h, label="Val Log Loss", color="#F59E0B")
        ax_l.barh(py + h, primary_df["test_log_loss"], height=h, label="Test Log Loss", color="#EF4444")
        ax_l.axvline(
            THEORETICAL_UNIFORM_LOG_LOSS,
            linestyle="--",
            linewidth=1.5,
            color="#111827",
            label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.5f})",
        )
        x_min = max(0.35, float(primary_df[["train_log_loss", "val_log_loss", "test_log_loss"]].min().min()) - 0.003)
        x_max = float(primary_df[["train_log_loss", "val_log_loss", "test_log_loss"]].max().max()) + 0.002
        ax_l.set_xlim(x_min, x_max)
        ax_l.set_yticks(py)
        ax_l.set_yticklabels(p_models, fontsize=9)
        ax_l.invert_yaxis()
        ax_l.set_xlabel("Binary Cross-Entropy (Log Loss) — Zoomed Scale")
        ax_l.set_title("Tuned Models Calibration & Residual Overfit Gap", fontweight="bold")
        ax_l.grid(axis="x", alpha=0.3)
        ax_l.legend(fontsize=8, loc="lower left")

        ax_r = axes_z[1]
        p_means = primary_df["test_avg_hits6"].to_numpy()
        p_lo = p_means - primary_df["test_hits6_ci_low"].to_numpy()
        p_hi = primary_df["test_hits6_ci_high"].to_numpy() - p_means
        p_colors = [
            "#6B7280" if "Baseline" in g else ("#0EA5E9" if "Probabilistic" in g else "#10B981")
            for g in primary_df["model_group"]
        ]
        ax_r.barh(py, p_means, xerr=[p_lo, p_hi], height=0.52, color=p_colors, alpha=0.88, capsize=3)
        ax_r.axvline(
            THEORETICAL_AVG_HITS_AT_6,
            linestyle="--",
            linewidth=1.5,
            color="#DC2626",
            label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f})",
        )
        ax_r.set_yticks(py)
        ax_r.set_yticklabels([""] * len(p_models))
        ax_r.invert_yaxis()
        ax_r.set_xlabel("Test Average Hits@6 (with 95% Bootstrap CI)")
        ax_r.set_title("Tuned Models Out-of-Sample Top-6 Matching (Test Set)", fontweight="bold")
        ax_r.grid(axis="x", alpha=0.3)
        ax_r.legend(fontsize=8.5, loc="lower right")

        plt.suptitle("Phases 2 & 3 Primary Tuned Models (Zoomed Comparison)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig_z.savefig(output_dir / "phase3_tuned_models_zoomed.png", bbox_inches="tight")
        plt.close(fig_z)

    # Plot 3: Feature Group Importance across the 3 ML models
    fig2, ax = plt.subplots(figsize=(9, 5), dpi=150)
    group_imp_df.plot(kind="bar", ax=ax, width=0.72, colormap="viridis")
    ax.set_ylabel("Normalized Share of Feature Importance / Weight")
    ax.set_xlabel("Causal Feature Group")
    ax.set_title("Feature Group Contribution Across Tuned ML Models (45-Label Average)", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Model")
    plt.tight_layout()
    fig2.savefig(output_dir / "phase3_feature_group_importance.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    t_start = time.perf_counter()
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    min_history = int(cfg["features"]["min_history"])
    windows = tuple(int(w) for w in cfg["features"]["rolling_windows"])
    low_max = int(cfg["features"]["low_max_number"])

    out_dir = resolve_path("results/phase3")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 3: Leak-Free Feature Engineering & Standalone ML Models")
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

    print("\n[1/5] Building strictly causal (1..t-1) feature matrix...")
    feat_ds = build_causal_features(
        y_all=y_all,
        rolling_windows=windows,
        min_history=min_history,
        low_max_number=low_max,
    )
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = feat_ds.get_ml_splits(y_all, split)
    print(f"  -> Feature count: {len(feat_ds.feature_names)} ({ {k: len(v) for k, v in feat_ds.feature_groups.items()} })")
    print(f"  -> X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    results: list[dict[str, Any]] = []
    tuning_logs: dict[str, Any] = {}

    # 2. Logistic Regression (One-vs-Rest)
    print("\n[2/5] Tuning & evaluating Logistic Regression (One-vs-Rest)...")
    best_lr, lr_log = tune_logistic_regression(
        X_train,
        y_train,
        X_val,
        y_val,
        c_grid=[float(c) for c in cfg["phase3_models"]["logistic_regression"]["C_grid"]],
        max_iter=int(cfg["phase3_models"]["logistic_regression"]["max_iter"]),
        seed=seed,
    )
    tuning_logs["logistic_regression"] = lr_log
    print(f"  -> Best LR params: {best_lr.get_params()} | fit_time={best_lr.fit_time_sec_:.2f}s")

    p_tr_lr = best_lr.predict_proba(X_train)
    p_va_lr = best_lr.predict_proba(X_val)
    p_te_lr = best_lr.predict_proba(X_test)
    results.append(
        evaluate_model_splits(
            model_name="Logistic Regression (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_lr,
            p_val=p_va_lr,
            p_test=p_te_lr,
            hyperparams=best_lr.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
            extra_info={"fit_time_sec": round(best_lr.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(out_dir, "logistic_regression_tuned", p_tr_lr, p_va_lr, p_te_lr, split)

    # Diagnostic weakly-regularized LR (C=1.0) to explicitly demonstrate overfitting on 228 features
    lr_unreg = OneVsRestLogisticModel(C=1.0, max_iter=1000, seed=seed).fit(X_train, y_train)
    results.append(
        evaluate_model_splits(
            model_name="Logistic Regression (Weak Reg, C=1.0)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=lr_unreg.predict_proba(X_train),
            p_val=lr_unreg.predict_proba(X_val),
            p_test=lr_unreg.predict_proba(X_test),
            hyperparams=lr_unreg.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )

    # 3. Random Forest (One-vs-Rest)
    print("\n[3/5] Tuning & evaluating Random Forest (One-vs-Rest)...")
    rf_cfg = cfg["phase3_models"]["random_forest"]
    best_rf, rf_log = tune_random_forest(
        X_train,
        y_train,
        X_val,
        y_val,
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth_grid=[int(d) for d in rf_cfg["max_depth_grid"]],
        min_samples_leaf_grid=[int(m) for m in rf_cfg["min_samples_leaf_grid"]],
        max_features_grid=list(rf_cfg["max_features_grid"]),
        seed=seed,
    )
    tuning_logs["random_forest"] = rf_log
    print(f"  -> Best RF params: {best_rf.get_params()} | fit_time={best_rf.fit_time_sec_:.2f}s")

    p_tr_rf = best_rf.predict_proba(X_train)
    p_va_rf = best_rf.predict_proba(X_val)
    p_te_rf = best_rf.predict_proba(X_test)
    results.append(
        evaluate_model_splits(
            model_name="Random Forest (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_rf,
            p_val=p_va_rf,
            p_test=p_te_rf,
            hyperparams=best_rf.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
            extra_info={"fit_time_sec": round(best_rf.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(out_dir, "random_forest_tuned", p_tr_rf, p_va_rf, p_te_rf, split)

    # Diagnostic unpruned RF (max_depth=None, min_samples_leaf=1)
    rf_deep = OneVsRestRandomForestModel(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        seed=seed,
    ).fit(X_train, y_train)
    results.append(
        evaluate_model_splits(
            model_name="Random Forest (Unpruned Diag)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=rf_deep.predict_proba(X_train),
            p_val=rf_deep.predict_proba(X_val),
            p_test=rf_deep.predict_proba(X_test),
            hyperparams=rf_deep.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )

    # 4. LightGBM (One-vs-Rest)
    print("\n[4/5] Tuning & evaluating LightGBM (One-vs-Rest)...")
    lgb_cfg = cfg["phase3_models"]["lightgbm"]
    best_lgb, lgb_log = tune_lightgbm(X_train, y_train, X_val, y_val, lgb_cfg, seed=seed)
    tuning_logs["lightgbm"] = lgb_log
    print(f"  -> Best LightGBM params: {best_lgb.get_params()} | fit_time={best_lgb.fit_time_sec_:.2f}s")

    p_tr_lgb = best_lgb.predict_proba(X_train)
    p_va_lgb = best_lgb.predict_proba(X_val)
    p_te_lgb = best_lgb.predict_proba(X_test)
    results.append(
        evaluate_model_splits(
            model_name="LightGBM (Tuned)",
            model_group="Machine Learning",
            y_all=y_all,
            split=split,
            p_train_ml=p_tr_lgb,
            p_val=p_va_lgb,
            p_test=p_te_lgb,
            hyperparams=best_lgb.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
            extra_info={"fit_time_sec": round(best_lgb.fit_time_sec_, 3)},
        )
    )
    save_prediction_artifact(out_dir, "lightgbm_tuned", p_tr_lgb, p_va_lgb, p_te_lgb, split)

    # Diagnostic default/unregularized LightGBM
    lgb_default = MultiLabelLightGBMModel(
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
    results.append(
        evaluate_model_splits(
            model_name="LightGBM (Default Diag)",
            model_group="Machine Learning (Overfit Diag)",
            y_all=y_all,
            split=split,
            p_train_ml=lgb_default.predict_proba(X_train),
            p_val=lgb_default.predict_proba(X_val),
            p_test=lgb_default.predict_proba(X_test),
            hyperparams=lgb_default.get_params(),
            n_bootstrap=n_boot,
            seed=seed,
        )
    )

    # 5. Feature importance analysis & Unified Phase 2 + Phase 3 comparison
    print("\n[5/5] Aggregating feature importances and building unified Phase 2 + Phase 3 report...")
    lr_group_imp = summarize_feature_group_importance(best_lr.mean_abs_coefficients(), feat_ds)
    rf_group_imp = summarize_feature_group_importance(best_rf.mean_feature_importances(), feat_ds)
    lgb_group_imp = summarize_feature_group_importance(best_lgb.mean_feature_importances("gain"), feat_ds)

    group_imp_df = pd.DataFrame(
        {
            "Logistic Regression (|coef|)": lr_group_imp,
            "Random Forest (Gini)": rf_group_imp,
            "LightGBM (Gain)": lgb_group_imp,
        }
    )
    group_imp_df.to_csv(out_dir / "phase3_feature_group_importance.csv")

    csv_path, json_path = persist_phase_results(
        output_dir=out_dir,
        results=results,
        split_summary=split_info,
        filename_prefix="phase3_ml",
        extra_payload={
            "theoretical_reference": theoretical_reference_metrics(),
            "feature_metadata": {
                "total_features": len(feat_ds.feature_names),
                "groups": {k: len(v) for k, v in feat_ds.feature_groups.items()},
                "min_history": feat_ds.min_history,
            },
            "feature_group_importance": group_imp_df.to_dict(),
            "tuning_logs": tuning_logs,
            "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        },
    )

    # Combine primary Phase 2 + Phase 3 models into one unified table for comparison plot
    p2_csv = resolve_path("results/phase2/phase2_probabilistic_summary.csv")
    p3_df = results_to_dataframe(results)
    if p2_csv.exists():
        p2_df = pd.read_csv(p2_csv)
        combined_df = pd.concat([p2_df, p3_df], ignore_index=True)
    else:
        combined_df = p3_df.copy()

    combined_df.to_csv(out_dir / "phases1_to_3_unified_benchmark.csv", index=False, encoding="utf-8")
    plot_phase3_comparison(combined_df, group_imp_df, out_dir)

    print("\n--- Phase 3 ML Models Summary ---")
    print(
        p3_df[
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
    print(f"\nFeature Group Contribution:\n{group_imp_df.round(4).to_string()}")
    print(f"\nTotal Phase 3 runtime: {time.perf_counter() - t_start:.1f}s")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
