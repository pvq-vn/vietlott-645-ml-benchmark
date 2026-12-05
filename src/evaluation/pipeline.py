"""Unified evaluation pipeline runner and prediction artifact persistence (Phase 4 ready)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.split import ChronologicalSplit


def evaluate_model_splits(
    model_name: str,
    model_group: str,
    y_all: np.ndarray,
    split: ChronologicalSplit,
    p_train_ml: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    hyperparams: dict[str, Any] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a model consistently on aligned Train (post-burn-in), Val, and Test splits."""
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]
    y_test = y_all[split.test_slice]

    train_metrics = evaluate_predictions(y_train_ml, p_train_ml, n_bootstrap=n_bootstrap, seed=seed)
    val_metrics = evaluate_predictions(y_val, p_val, n_bootstrap=n_bootstrap, seed=seed + 10)
    test_metrics = evaluate_predictions(y_test, p_test, n_bootstrap=n_bootstrap, seed=seed + 20)

    overfit_gap_ll = test_metrics["log_loss"] - train_metrics["log_loss"]
    val_overfit_gap_ll = val_metrics["log_loss"] - train_metrics["log_loss"]

    result = {
        "model_name": model_name,
        "model_group": model_group,
        "hyperparams": hyperparams or {},
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "overfit_gap_test_minus_train_ll": float(overfit_gap_ll),
        "overfit_gap_val_minus_train_ll": float(val_overfit_gap_ll),
    }
    if extra_info:
        result["extra"] = extra_info
    return result


def save_prediction_artifact(
    output_dir: str | Path,
    model_slug: str,
    p_train_ml: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    split: ChronologicalSplit,
) -> Path:
    """Save predicted probability matrices for downstream Phase 4 Ensemble (Soft Voting / Stacking)."""
    out_dir = resolve_path(output_dir) / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_slug}.npz"
    np.savez_compressed(
        path,
        p_train_ml=np.asarray(p_train_ml, dtype=np.float64),
        p_val=np.asarray(p_val, dtype=np.float64),
        p_test=np.asarray(p_test, dtype=np.float64),
        train_ml_start=np.int64(split.min_history),
        train_end=np.int64(split.train_end),
        val_start=np.int64(split.val_start),
        val_end=np.int64(split.val_end),
        test_start=np.int64(split.test_start),
        test_end=np.int64(split.test_end),
    )
    return path


def results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten structured evaluation results into a clean summary DataFrame."""
    rows: list[dict[str, Any]] = []
    for r in results:
        row = {
            "model_name": r["model_name"],
            "model_group": r["model_group"],
            "train_avg_hits6": r["train"]["avg_hits_at_6"],
            "train_hit_rate_ge3_pct": r["train"]["hit_rate_ge_3_pct"],
            "train_log_loss": r["train"]["log_loss"],
            "val_avg_hits6": r["val"]["avg_hits_at_6"],
            "val_hit_rate_ge3_pct": r["val"]["hit_rate_ge_3_pct"],
            "val_log_loss": r["val"]["log_loss"],
            "test_avg_hits6": r["test"]["avg_hits_at_6"],
            "test_hits6_ci_low": r["test"]["avg_hits_ci_95"][0],
            "test_hits6_ci_high": r["test"]["avg_hits_ci_95"][1],
            "test_hit_rate_ge3_pct": r["test"]["hit_rate_ge_3_pct"],
            "test_log_loss": r["test"]["log_loss"],
            "test_brier_score": r["test"]["brier_score"],
            "test_prob_std": r["test"]["prob_std"],
            "overfit_gap_ll": r["overfit_gap_test_minus_train_ll"],
        }
        rows.append(row)
    return pd.DataFrame(rows)


def persist_phase_results(
    output_dir: str | Path,
    results: list[dict[str, Any]],
    split_summary: dict[str, Any],
    filename_prefix: str,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save phase metrics to CSV and detailed JSON report."""
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = results_to_dataframe(results)
    csv_path = out_dir / f"{filename_prefix}_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    payload: dict[str, Any] = {
        "split": split_summary,
        "results": results,
    }
    if extra_payload:
        payload.update(extra_payload)

    json_path = out_dir / f"{filename_prefix}_report.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path
