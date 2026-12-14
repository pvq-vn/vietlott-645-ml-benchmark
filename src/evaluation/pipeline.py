"""Khung đánh giá thống nhất trên 3 tập Train / Val / Test và lưu kết quả dự đoán cho GĐ4."""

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
    """Đánh giá đồng bộ một mô hình trên 3 tập Train (949 kỳ), Val (140 kỳ) và Test (210 kỳ)."""
    y_train_ml = y_all[split.train_ml_slice]
    y_val = y_all[split.val_slice]
    y_test = y_all[split.test_slice]

    train_metrics = evaluate_predictions(y_train_ml, p_train_ml, n_bootstrap=n_bootstrap, seed=seed)
    val_metrics = evaluate_predictions(y_val, p_val, n_bootstrap=n_bootstrap, seed=seed + 10)
    test_metrics = evaluate_predictions(y_test, p_test, n_bootstrap=n_bootstrap, seed=seed + 20)

    # Độ chênh lệch quá khớp: nếu Test Log Loss cao hơn nhiều so với Train Log Loss -> mô hình học vẹt
    test_minus_train_gap = test_metrics["log_loss"] - train_metrics["log_loss"]
    val_minus_train_gap = val_metrics["log_loss"] - train_metrics["log_loss"]

    evaluation_result: dict[str, Any] = {
        "model_name": model_name,
        "model_group": model_group,
        "hyperparams": hyperparams if hyperparams is not None else {},
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "overfit_gap_test_minus_train_ll": float(test_minus_train_gap),
        "overfit_gap_val_minus_train_ll": float(val_minus_train_gap),
    }
    if extra_info:
        evaluation_result["extra"] = extra_info
    return evaluation_result


def save_prediction_artifact(
    output_dir: str | Path,
    model_slug: str,
    p_train_ml: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    split: ChronologicalSplit,
) -> Path:
    """Lưu ma trận xác suất dự đoán (Train/Val/Test) dạng .npz để dùng cho GĐ4 Ensemble và GĐ5."""
    predictions_dir = resolve_path(output_dir) / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = predictions_dir / f"{model_slug}.npz"

    np.savez_compressed(
        artifact_path,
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
    return artifact_path


def results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Chuyển danh sách kết quả đánh giá chi tiết thành bảng DataFrame tổng hợp gọn gàng."""
    summary_rows: list[dict[str, Any]] = []

    for model_result in results:
        row = {
            "model_name": model_result["model_name"],
            "model_group": model_result["model_group"],
            "train_avg_hits6": model_result["train"]["avg_hits_at_6"],
            "train_hit_rate_ge3_pct": model_result["train"]["hit_rate_ge_3_pct"],
            "train_log_loss": model_result["train"]["log_loss"],
            "val_avg_hits6": model_result["val"]["avg_hits_at_6"],
            "val_hit_rate_ge3_pct": model_result["val"]["hit_rate_ge_3_pct"],
            "val_log_loss": model_result["val"]["log_loss"],
            "test_avg_hits6": model_result["test"]["avg_hits_at_6"],
            "test_hits6_ci_low": model_result["test"]["avg_hits_ci_95"][0],
            "test_hits6_ci_high": model_result["test"]["avg_hits_ci_95"][1],
            "test_hit_rate_ge3_pct": model_result["test"]["hit_rate_ge_3_pct"],
            "test_log_loss": model_result["test"]["log_loss"],
            "test_brier_score": model_result["test"]["brier_score"],
            "test_prob_std": model_result["test"]["prob_std"],
            "overfit_gap_ll": model_result["overfit_gap_test_minus_train_ll"],
        }
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def persist_phase_results(
    output_dir: str | Path,
    results: list[dict[str, Any]],
    split_summary: dict[str, Any],
    filename_prefix: str,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Lưu bảng tóm tắt CSV và báo cáo chi tiết JSON của một giai đoạn thực nghiệm."""
    output_directory = resolve_path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    summary_df = results_to_dataframe(results)
    csv_path = output_directory / f"{filename_prefix}_summary.csv"
    summary_df.to_csv(csv_path, index=False, encoding="utf-8")

    report_payload: dict[str, Any] = {
        "split": split_summary,
        "results": results,
    }
    if extra_payload:
        report_payload.update(extra_payload)

    json_path = output_directory / f"{filename_prefix}_report.json"
    json_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path, json_path
