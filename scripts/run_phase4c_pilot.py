"""Giai đoạn 4C — Bước 0 & Bước 1: Benchmark tốc độ CPU (3 họ GBDT) & Thí nghiệm Pilot (1–20 vs 20–60).

Mục tiêu của script này:
1. Đo chính xác tốc độ chạy 1 mô hình × 45 bóng trên CPU cho XGBoost, LightGBM, CatBoost
   theo cả hai kiến trúc (`ovr45` vs `pooled_ball`) để ước lượng tổng thời gian cho 105 mô hình × 160 kỳ.
2. Chạy thí nghiệm thăm dò (Pilot Bước 1) trên 50 kỳ warm-up (`#01452 -> #01501`, hoàn toàn tách biệt
   với 100 kỳ đánh giá chính `#01502 -> #01601` để chống rò rỉ chọn thiết kế) so sánh:
   - Cách hiểu A: Cửa sổ đặc trưng (Feature Lookback Window W)
   - Cách hiểu B: Cửa sổ huấn luyện trượt (Sliding Training Window W)
   - Dải cửa sổ `1–20` (`W in [2, 5, 8, 10, 15, 20]`) vs dải `20–60` (`W in [25, 30, 35, 40, 50, 60]`)
     và đối chứng `Expanding` (toàn lịch sử quá khứ).
3. Xuất kết quả ra `results/phase4c/phase4c_pilot_results.csv` và `phase4c_pilot_summary.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import K_DRAWN, N_NUMBERS, resolve_path
from src.data.preprocess import load_processed_dataset
from src.evaluation.metrics import compute_log_loss, select_top_k
from src.models.phase4c_gbdt_pool import (
    GBDT_FAMILIES,
    fit_predict_single_gbdt_window_step,
)


def run_speed_benchmark(y_all: np.ndarray, target_draw_idx: int = 1304, seed: int = 42) -> list[dict[str, Any]]:
    """Đo tốc độ 1 mô hình × 45 bóng trên CPU cho 3 họ GBDT ở cả `ovr45` và `pooled_ball`."""
    y_hist = y_all[:target_draw_idx]
    cpu_cores = os.cpu_count() or 4
    eff_workers = max(1, cpu_cores - 2)  # Giữ biên dự phòng cho hệ điều hành

    benchmark_specs = [
        # (interpretation, architecture, window_size, max_train_a, label)
        ("B", "ovr45", 30, 400, "Interp-B (Sliding Train W=30) | 45-OvR"),
        ("B", "pooled_ball", 30, 400, "Interp-B (Sliding Train W=30) | Pooled-Ball"),
        ("A", "ovr45", 30, 400, "Interp-A (Feature Lookback W=30, N=400) | 45-OvR"),
        ("A", "pooled_ball", 30, 400, "Interp-A (Feature Lookback W=30, N=400) | Pooled-Ball"),
        ("A", "pooled_ball", 30, 200, "Interp-A (Feature Lookback W=30, N=200) | Pooled-Ball"),
    ]

    results: list[dict[str, Any]] = []
    for interp, arch, win, max_tr, label in benchmark_specs:
        for family in GBDT_FAMILIES:
            t0 = time.perf_counter()
            probs = fit_predict_single_gbdt_window_step(
                history_labels=y_hist,
                family=family,
                window_size=win,
                interpretation=interp,
                architecture=arch,
                reg_mode="moderate",
                max_train_draws_interp_a=max_tr,
                min_history=100,
                seed=seed,
                n_threads=1,
            )
            dt = time.perf_counter() - t0
            assert probs.shape == (N_NUMBERS,)
            # Ước lượng thời gian cho 35 cửa sổ × 160 kỳ của riêng họ này trên eff_workers nhân
            est_family_160_sec = (dt * 35.0 * 160.0) / float(eff_workers)
            results.append(
                {
                    "config_label": label,
                    "interpretation": interp,
                    "architecture": arch,
                    "family": family,
                    "single_fit_predict_sec": round(dt, 4),
                    "est_35w_x_160d_parallel_sec": round(est_family_160_sec, 1),
                    "cpu_cores_detected": int(cpu_cores),
                    "parallel_workers_assumed": int(eff_workers),
                }
            )
    return results


def _evaluate_one_pilot_cell(
    y_all: np.ndarray,
    pilot_indices: list[int],
    interpretation: str,
    family: str,
    window_size: int,
    window_band: str,
    max_train_draws_a: int,
    seed: int,
) -> dict[str, Any]:
    """Chạy cuốn chiếu 1 tổ hợp `(interpretation, family, window_size)` trên tập kỳ Pilot."""
    n_pilot = len(pilot_indices)
    probs_mat = np.empty((n_pilot, N_NUMBERS), dtype=np.float64)
    y_true = y_all[pilot_indices].astype(np.int8)

    t0 = time.perf_counter()
    for pos, draw_idx in enumerate(pilot_indices):
        if window_band == "Expanding":
            # Đối chứng mở rộng toàn bộ lịch sử (từ 100..draw_idx-1)
            probs_mat[pos] = fit_predict_single_gbdt_window_step(
                history_labels=y_all[:draw_idx],
                family=family,
                window_size=draw_idx - 100,
                interpretation="B",
                architecture="pooled_ball",
                reg_mode="moderate",
                min_history=100,
                seed=seed,
                n_threads=1,
            )
        else:
            probs_mat[pos] = fit_predict_single_gbdt_window_step(
                history_labels=y_all[:draw_idx],
                family=family,
                window_size=window_size,
                interpretation=interpretation,
                architecture="pooled_ball",
                reg_mode="moderate",
                max_train_draws_interp_a=max_train_draws_a,
                min_history=100,
                seed=seed,
                n_threads=1,
            )
    elapsed = time.perf_counter() - t0

    top12 = select_top_k(probs_mat, k=12, seed=seed)
    top6 = top12[:, :K_DRAWN]

    row_grid = np.arange(n_pilot)[:, None]
    hits_top6 = int(y_true[row_grid, top6].sum())
    hits_top12 = int(y_true[row_grid, top12].sum())

    top6_precision_pct = (hits_top6 / float(n_pilot * K_DRAWN)) * 100.0
    top12_precision_pct = (hits_top12 / float(n_pilot * 12)) * 100.0
    top12_recall_pct = (hits_top12 / float(n_pilot * K_DRAWN)) * 100.0
    ll_val = compute_log_loss(y_true, probs_mat)

    return {
        "interpretation": interpretation,
        "family": family,
        "window_size": int(window_size),
        "window_band": window_band,
        "n_pilot_draws": int(n_pilot),
        "hits_top6": hits_top6,
        "hits_top12": hits_top12,
        "top6_precision_pct": top6_precision_pct,
        "top12_precision_pct": top12_precision_pct,
        "top12_recall_pct": top12_recall_pct,
        "log_loss": ll_val,
        "runtime_sec": round(elapsed, 2),
    }


def main() -> None:
    """Chạy Benchmark tốc độ + Pilot Bước 1 (1–20 vs 20–60, Cách hiểu A vs B)."""
    out_dir = resolve_path("results/phase4c")
    out_dir.mkdir(parents=True, exist_ok=True)

    draws_df, y_all = load_processed_dataset()
    print("=" * 78)
    print("PHASE 4C — STEP 0 (SPEED BENCHMARK) & STEP 1 (PILOT: 1–20 vs 20–60, A vs B)")
    print("=" * 78)
    print(f"Dataset: {len(draws_df)} draws (#{draws_df['draw_id'].iloc[0]} -> #{draws_df['draw_id'].iloc[-1]})")

    # 1. Benchmark tốc độ 1 mô hình × 45 bóng
    print("\n[1/2] Benchmarking 1 model x 45 balls runtime across XGBoost / LightGBM / CatBoost...")
    bench_rows = run_speed_benchmark(y_all, target_draw_idx=1304, seed=42)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out_dir / "phase4c_speed_benchmark.csv", index=False)

    print(
        bench_df[
            ["config_label", "family", "single_fit_predict_sec", "est_35w_x_160d_parallel_sec"]
        ].to_string(index=False)
    )
    print("\nEstimated TOTAL 105-model x 160-draw wall-clock time (all 3 families combined):")
    for cfg_label, grp in bench_df.groupby("config_label", sort=False):
        total_est = float(grp["est_35w_x_160d_parallel_sec"].sum())
        print(f"  - {cfg_label:55s}: ~{total_est:6.1f}s ({total_est / 60.0:.2f} min)")

    # 2. Pilot Bước 1 trên 50 kỳ warm-up (#01452 -> #01501, index 1254..1303) — không chạm 100 kỳ đánh giá chính!
    pilot_start = 1254
    pilot_end = 1304
    pilot_indices = list(range(pilot_start, pilot_end))
    print(
        f"\n[2/2] Running Pilot Step 1 on {len(pilot_indices)} strictly causal warm-up draws "
        f"(#{draws_df['draw_id'].iloc[pilot_start]} -> #{draws_df['draw_id'].iloc[pilot_end - 1]})..."
    )

    band_1_20 = [2, 5, 8, 10, 15, 20]
    band_20_60 = [25, 30, 35, 40, 50, 60]

    tasks = []
    for interp in ("A", "B"):
        for family in GBDT_FAMILIES:
            for w in band_1_20:
                tasks.append(
                    delayed(_evaluate_one_pilot_cell)(
                        y_all=y_all,
                        pilot_indices=pilot_indices,
                        interpretation=interp,
                        family=family,
                        window_size=w,
                        window_band="1-20",
                        max_train_draws_a=200,
                        seed=42,
                    )
                )
            for w in band_20_60:
                tasks.append(
                    delayed(_evaluate_one_pilot_cell)(
                        y_all=y_all,
                        pilot_indices=pilot_indices,
                        interpretation=interp,
                        family=family,
                        window_size=w,
                        window_band="20-60",
                        max_train_draws_a=200,
                        seed=42,
                    )
                )
    # Đối chứng Expanding cho cả 3 họ GBDT
    for family in GBDT_FAMILIES:
        tasks.append(
            delayed(_evaluate_one_pilot_cell)(
                y_all=y_all,
                pilot_indices=pilot_indices,
                interpretation="Expanding",
                family=family,
                window_size=1154,
                window_band="Expanding",
                max_train_draws_a=0,
                seed=42,
            )
        )

    t_pilot = time.perf_counter()
    pilot_rows = Parallel(n_jobs=-1, verbose=0)(tasks)
    pilot_elapsed = time.perf_counter() - t_pilot
    pilot_df = pd.DataFrame(pilot_rows)
    pilot_df.to_csv(out_dir / "phase4c_pilot_results.csv", index=False)

    # Tổng hợp so sánh Dải 1–20 vs Dải 20–60 theo từng Cách hiểu (A vs B) & từng họ GBDT
    band_summary = (
        pilot_df.groupby(["interpretation", "window_band"], as_index=False)
        .agg(
            n_models=("window_size", "count"),
            mean_top6_prec_pct=("top6_precision_pct", "mean"),
            max_top6_prec_pct=("top6_precision_pct", "max"),
            mean_top12_prec_pct=("top12_precision_pct", "mean"),
            mean_top12_recall_pct=("top12_recall_pct", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
        .sort_values(["interpretation", "window_band"])
    )
    family_band_summary = (
        pilot_df.groupby(["interpretation", "family", "window_band"], as_index=False)
        .agg(
            mean_top6_prec_pct=("top6_precision_pct", "mean"),
            mean_top12_recall_pct=("top12_recall_pct", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
    )

    print(f"\nPilot finished in {pilot_elapsed:.1f}s! Band Summary (Uniform Top-6 = 13.33%, Top-12 Recall = 26.67%, LL = 0.39267):")
    print(band_summary.to_string(index=False))
    print("\nBreakdown by Interpretation x Family x Band:")
    print(family_band_summary.to_string(index=False))

    summary_payload = {
        "pilot_window": {
            "n_draws": len(pilot_indices),
            "first_draw_id": str(draws_df["draw_id"].iloc[pilot_start]),
            "last_draw_id": str(draws_df["draw_id"].iloc[pilot_end - 1]),
        },
        "pilot_runtime_sec": round(pilot_elapsed, 2),
        "speed_benchmark": bench_rows,
        "band_summary": band_summary.to_dict(orient="records"),
        "family_band_summary": family_band_summary.to_dict(orient="records"),
    }
    (out_dir / "phase4c_pilot_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved pilot artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
