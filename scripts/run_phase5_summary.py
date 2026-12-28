"""Kịch bản chạy Giai đoạn 5: Bảng tổng sắp 5 giai đoạn (+ GĐ 4B & 4C), kiểm định thống kê & 6 biểu đồ 300 DPI."""

from __future__ import annotations

import json
import shutil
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
    K_DRAWN,
    N_NUMBERS,
    THEORETICAL_AVG_HITS_AT_6,
    THEORETICAL_HIT_RATE_GE_3,
    THEORETICAL_UNIFORM_BRIER,
    THEORETICAL_UNIFORM_LOG_LOSS,
    UNIFORM_PROB,
    load_config,
    resolve_path,
)
from src.data.preprocess import load_processed_dataset
from src.evaluation.split import create_chronological_split
from src.evaluation.statistics import run_significance_suite
from src.models.baseline import UniformRandomBaseline

# Danh sách các mô hình chính (Tuned & Ensemble) kèm file dự đoán .npz để kiểm định thống kê & vẽ calibration
PREDICTION_ARTIFACT_MAP: list[dict[str, str]] = [
    {
        "model_name": "Smoothed Frequency (Static)",
        "model_group": "Probabilistic",
        "path": "results/phase2/predictions/smoothed_freq_static.npz",
    },
    {
        "model_name": "Smoothed Frequency (Expanding)",
        "model_group": "Probabilistic",
        "path": "results/phase2/predictions/smoothed_freq_expanding.npz",
    },
    {
        "model_name": "Markov Chain 1st-Order (Static)",
        "model_group": "Probabilistic",
        "path": "results/phase2/predictions/markov_1st_static.npz",
    },
    {
        "model_name": "Markov Chain 1st-Order (Expanding)",
        "model_group": "Probabilistic",
        "path": "results/phase2/predictions/markov_1st_expanding.npz",
    },
    {
        "model_name": "Logistic Regression (Tuned)",
        "model_group": "Machine Learning",
        "path": "results/phase3/predictions/logistic_regression_tuned.npz",
    },
    {
        "model_name": "Random Forest (Tuned)",
        "model_group": "Machine Learning",
        "path": "results/phase3/predictions/random_forest_tuned.npz",
    },
    {
        "model_name": "LightGBM (Tuned)",
        "model_group": "Machine Learning",
        "path": "results/phase3/predictions/lightgbm_tuned.npz",
    },
    {
        "model_name": "Sequence LSTM (Tuned, 3-Seed Avg)",
        "model_group": "Deep Learning",
        "path": "results/phase3b/predictions/lstm_tuned.npz",
    },
    {
        "model_name": "Tabular MLP (Tuned, 3-Seed Avg)",
        "model_group": "Deep Learning",
        "path": "results/phase3b/predictions/mlp_tuned.npz",
    },
    {
        "model_name": "Soft Voting Equal (All 9 Base)",
        "model_group": "Ensemble (Soft Voting)",
        "path": "results/phase4/predictions/soft_voting_equal_all9.npz",
    },
    {
        "model_name": "Soft Voting Weighted (All 9 Base)",
        "model_group": "Ensemble (Soft Voting)",
        "path": "results/phase4/predictions/soft_voting_weighted_all9.npz",
    },
    {
        "model_name": "Soft Voting Equal (Top-3 Diverse)",
        "model_group": "Ensemble (Soft Voting)",
        "path": "results/phase4/predictions/soft_voting_equal_top3.npz",
    },
    {
        "model_name": "Soft Voting Weighted (Top-3 Diverse)",
        "model_group": "Ensemble (Soft Voting)",
        "path": "results/phase4/predictions/soft_voting_weighted_top3.npz",
    },
    {
        "model_name": "Stacking LR (Prob Space, All 9 Base)",
        "model_group": "Ensemble (Stacking)",
        "path": "results/phase4/predictions/stacking_probability_all9.npz",
    },
    {
        "model_name": "Stacking LR (Logit Space, All 9 Base)",
        "model_group": "Ensemble (Stacking)",
        "path": "results/phase4/predictions/stacking_logit_all9.npz",
    },
    {
        "model_name": "Stacking LR (Prob Space, Top-3 Diverse)",
        "model_group": "Ensemble (Stacking)",
        "path": "results/phase4/predictions/stacking_probability_top3.npz",
    },
    {
        "model_name": "Stacking LR (Logit Space, Top-3 Diverse)",
        "model_group": "Ensemble (Stacking)",
        "path": "results/phase4/predictions/stacking_logit_top3.npz",
    },
]


def compute_monte_carlo_95_band(
    y_test: np.ndarray,
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Tính dải dao động phân vị 95% ([2.5%, 97.5%]) của Monte Carlo trên 210 kỳ Test."""
    true_labels = np.asarray(y_test, dtype=np.int8)
    n_draws = true_labels.shape[0]
    rng = np.random.default_rng(seed)
    row_indices = np.arange(n_draws)[:, None]

    trial_hits = np.empty(n_trials, dtype=np.float64)
    trial_hr3 = np.empty(n_trials, dtype=np.float64)
    for trial_index in range(n_trials):
        scores = rng.random((n_draws, N_NUMBERS))
        top_k = np.argpartition(-scores, K_DRAWN - 1, axis=1)[:, :K_DRAWN]
        hits = true_labels[row_indices, top_k].sum(axis=1)
        trial_hits[trial_index] = hits.mean()
        trial_hr3[trial_index] = (hits >= 3).mean() * 100.0

    return {
        "n_trials": int(n_trials),
        "avg_hits_mean": float(trial_hits.mean()),
        "avg_hits_std": float(trial_hits.std(ddof=1)),
        "avg_hits_p025": float(np.quantile(trial_hits, 0.025)),
        "avg_hits_p975": float(np.quantile(trial_hits, 0.975)),
        "hit_rate_ge3_mean_pct": float(trial_hr3.mean()),
        "hit_rate_ge3_std_pct": float(trial_hr3.std(ddof=1)),
    }


def build_master_benchmark_dataframe(mc_band: dict[str, float]) -> pd.DataFrame:
    """Tổng hợp toàn bộ các mô hình từ Mốc lý thuyết, Monte Carlo và GĐ 2 -> GĐ 4 thành 1 bảng duy nhất."""
    phase_csv_specs = [
        ("Phase 2", "results/phase2/phase2_probabilistic_summary.csv"),
        ("Phase 3", "results/phase3/phase3_ml_summary.csv"),
        ("Phase 3B", "results/phase3b/phase3b_dl_summary.csv"),
        ("Phase 4", "results/phase4/phase4_ensemble_summary.csv"),
    ]

    # Hàng 1: Mốc lý thuyết giải tích (Hypergeometric + Entropy)
    reference_rows = [
        {
            "phase": "Reference",
            "model_name": "Theoretical Uniform Reference (p = 6/45)",
            "model_group": "Theory",
            "is_diagnostic": False,
            "train_avg_hits6": THEORETICAL_AVG_HITS_AT_6,
            "train_hit_rate_ge3_pct": THEORETICAL_HIT_RATE_GE_3 * 100.0,
            "train_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "val_avg_hits6": THEORETICAL_AVG_HITS_AT_6,
            "val_hit_rate_ge3_pct": THEORETICAL_HIT_RATE_GE_3 * 100.0,
            "val_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "test_avg_hits6": THEORETICAL_AVG_HITS_AT_6,
            "test_hits6_ci_low": THEORETICAL_AVG_HITS_AT_6,
            "test_hits6_ci_high": THEORETICAL_AVG_HITS_AT_6,
            "test_hit_rate_ge3_pct": THEORETICAL_HIT_RATE_GE_3 * 100.0,
            "test_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "test_brier_score": THEORETICAL_UNIFORM_BRIER,
            "test_prob_std": 0.0,
            "overfit_gap_ll": 0.0,
        },
        {
            "phase": "Reference",
            "model_name": "Monte Carlo Uniform Simulation (1,000 trials)",
            "model_group": "Monte Carlo",
            "is_diagnostic": False,
            "train_avg_hits6": np.nan,
            "train_hit_rate_ge3_pct": np.nan,
            "train_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "val_avg_hits6": np.nan,
            "val_hit_rate_ge3_pct": np.nan,
            "val_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "test_avg_hits6": mc_band["avg_hits_mean"],
            "test_hits6_ci_low": mc_band["avg_hits_p025"],
            "test_hits6_ci_high": mc_band["avg_hits_p975"],
            "test_hit_rate_ge3_pct": mc_band["hit_rate_ge3_mean_pct"],
            "test_log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
            "test_brier_score": THEORETICAL_UNIFORM_BRIER,
            "test_prob_std": 0.0,
            "overfit_gap_ll": 0.0,
        },
    ]

    frames: list[pd.DataFrame] = [pd.DataFrame(reference_rows)]
    for phase_label, csv_rel_path in phase_csv_specs:
        csv_path = resolve_path(csv_rel_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing phase summary file: {csv_path}")
        phase_df = pd.read_csv(csv_path)
        phase_df.insert(0, "phase", phase_label)
        is_diag = phase_df["model_group"].str.contains("Diag|Ablation", case=False, na=False)
        phase_df.insert(3, "is_diagnostic", is_diag)
        frames.append(phase_df)

    master_df = pd.concat(frames, ignore_index=True)
    return master_df


def write_master_markdown(
    master_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    output_path: Path,
    n_train_ml: int,
    n_val: int,
    n_test: int,
    min_history: int = 100,
    phase4b_report: dict[str, Any] | None = None,
    phase4b_voting_df: pd.DataFrame | None = None,
    phase4c_report: dict[str, Any] | None = None,
    phase4c_pilot_summary: dict[str, Any] | None = None,
) -> None:
    """Xuất bảng tổng sắp master_benchmark.md sạch đẹp (gồm Mục 1–4 đầy đủ cả Phase 4B & 4C)."""
    lines: list[str] = [
        "# Master Benchmark — Vietlott Mega 6/45 (Phases 1–5, 4B & 4C)",
        "",
        f"Đánh giá đồng bộ trên **{n_train_ml} kỳ Train (sau {min_history} kỳ khởi động) / {n_val} kỳ Validation / {n_test} kỳ Test**.",
        f"Mốc lý thuyết đều (`p = 6/45`): `Log Loss = {THEORETICAL_UNIFORM_LOG_LOSS:.6f}`, "
        f"`Brier = {THEORETICAL_UNIFORM_BRIER:.6f}`, `Avg Hits@6 = {THEORETICAL_AVG_HITS_AT_6:.4f}`, "
        f"`Hit Rate >= 3 = {THEORETICAL_HIT_RATE_GE_3*100:.2f}%`.",
        "",
        "## 1. Bảng tổng sắp toàn bộ các mô hình",
        "",
        "| Giai đoạn | Mô hình | Nhóm | Train LL | Val LL | Test LL | Test Brier | Gap (Test-Train) | Test Hits@6 | Test HR>=3 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in master_df.iterrows():
        tr_ll = "-" if pd.isna(row["train_log_loss"]) else f"{row['train_log_loss']:.5f}"
        va_ll = "-" if pd.isna(row["val_log_loss"]) else f"{row['val_log_loss']:.5f}"
        te_ll = f"{row['test_log_loss']:.5f}"
        brier = f"{row['test_brier_score']:.5f}"
        gap = f"{row['overfit_gap_ll']:+.5f}"
        hits6 = f"{row['test_avg_hits6']:.4f}"
        hr3 = f"{row['test_hit_rate_ge3_pct']:.2f}%"
        lines.append(
            f"| {row['phase']} | {row['model_name']} | {row['model_group']} | "
            f"{tr_ll} | {va_ll} | {te_ll} | {brier} | {gap} | {hits6} | {hr3} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Kiểm định ý nghĩa thống kê trên {n_test} kỳ Test (đối chiếu mốc đều `p = 6/45`)",
            "",
            "| Mô hình | Δ Log Loss (vs Uniform) | 95% Paired Boot CI | p (Wilcoxon, Holm) | Test Hits@6 | p (Hits@6 vs 0.80, Holm) | Vượt mốc đều? |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )

    for _, row in sig_df.iterrows():
        ci_text = f"[{row['ll_diff_ci_low']:+.5f}, {row['ll_diff_ci_high']:+.5f}]"
        beats = (
            "Có"
            if (row["ll_significantly_better_than_uniform"] or row["hits6_significantly_better_than_theory"])
            else "Không"
        )
        lines.append(
            f"| {row['model_name']} | {row['ll_diff_vs_uniform']:+.6f} | {ci_text} | "
            f"{row['ll_p_wilcoxon_holm']:.4f} | {row['test_avg_hits6']:.4f} | "
            f"{row['hits6_p_ttest_holm']:.4f} | {beats} |"
        )

    # Mục 3: Bổ sung kết quả Kiểm thử cuốn chiếu 100 lượt (Phase 4B) và đối chiếu với Phase 4A
    if phase4b_report is not None and phase4b_voting_df is not None:
        wf_win = phase4b_report["walkforward_window"]
        split50 = phase4b_report["split50_generalization"]
        highlights = phase4b_report["highlights"]
        uniform_pct = UNIFORM_PROB * 100.0

        lines.extend(
            [
                "",
                "## 3. Đối chuẩn kiểm thử cuốn chiếu 100 lượt (Phase 4B: Mô hình đơn lẻ vs. Votes vs. Votes + Tập số đặc biệt)",
                "",
                f"Cửa sổ đánh giá: **{wf_win['n_draws']} kỳ quay gần nhất** "
                f"(`#{wf_win['first_draw_id']}` ngày `{wf_win['first_date']}` → "
                f"`#{wf_win['last_draw_id']}` ngày `{wf_win['last_date']}`), huấn luyện lại hoàn toàn 7 mô hình đại diện "
                f"tại từng kỳ `t` chỉ bằng lịch sử `0..t-1`. Thước đo chính: `Tỷ lệ trúng = Tổng số bóng trúng / Tổng số bóng dự báo` "
                f"(mốc lý thuyết đều: `{uniform_pct:.2f}%`).",
                "",
                "### 3.1. Bảng kết quả toàn bộ chiến lược trên 100 lượt Walk-Forward",
                "",
                "| Nhóm | Chiến lược | Trúng / Dự báo | Tỷ lệ trúng (%) | 95% Bootstrap CI (%) | TB bóng/kỳ | HR >= 3 | p (Binom) | p (Boot, Holm) | Vượt mốc đều? |",
                "|---|---|---:|---:|:---:|---:|---:|---:|---:|:---:|",
            ]
        )

        for _, row in phase4b_voting_df.iterrows():
            preds = int(row["total_predictions"])
            hits = int(row["total_hits"])
            if preds > 0:
                prec_text = f"{row['hit_precision_pct']:.2f}%"
                ci_text = f"[{row['precision_ci_low_pct']:.2f}%, {row['precision_ci_high_pct']:.2f}%]"
            else:
                prec_text = "—"
                ci_text = "—"
            beats_text = "Có" if bool(row["significantly_beats_uniform"]) else "Không"
            lines.append(
                f"| {row['group']} | {row['strategy_name']} | {hits}/{preds} | {prec_text} | "
                f"{ci_text} | {row['avg_preds_per_draw']:.2f} | {row['hit_rate_ge_3_pct']:.2f}% | "
                f"{row['p_value_binom']:.4f} | {row['p_value_bootstrap_holm']:.4f} | {beats_text} |"
            )

        lines.extend(
            [
                "",
                "### 3.2. Kiểm chứng tách đôi 50/50 chống Data Snooping (50 lượt đầu chọn luật → 50 lượt sau chấm độc lập)",
                "",
                "| Hạng mục khóa cứng trên 50 lượt đầu | Chiến lược được chọn | 50 lượt đầu (%) | 50 lượt sau độc lập (%) | p (Binom, 50 lượt sau) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for key, label in (
            ("locked_best_single_model", "Mô hình đơn lẻ tốt nhất"),
            ("locked_votes_top6", "Combine cố định Votes Top-6"),
            ("locked_best_pure_votes", "Pure Votes tốt nhất (>=100 bóng)"),
            ("locked_best_votes_plus_sets", "Votes + Tập đặc biệt tốt nhất (>=100 bóng)"),
        ):
            entry = split50[key]
            lines.append(
                f"| {label} | {entry['strategy_name']} | "
                f"{entry['first50_precision_pct']:.2f}% ({entry['first50_hits']}/{entry['first50_preds']}) | "
                f"{entry['last50_precision_pct']:.2f}% ({entry['last50_hits']}/{entry['last50_preds']}) | "
                f"{entry['last50_p_binom']:.4f} |"
            )

        best_single_100 = highlights["best_single_model_100"]
        votes_top6_100 = highlights["votes_top6_100"]
        locked_set = split50["locked_best_votes_plus_sets"]

        lines.extend(
            [
                "",
                "### 3.3. Đối chiếu hai hướng kết hợp mô hình: Phase 4A vs. Phase 4B",
                "",
                "| Tiêu chí so sánh | Phase 4A (Soft Voting & Stacking) | Phase 4B (Walk-Forward 100 lượt + Votes & Tập đặc biệt) |",
                "|---|---|---|",
                f"| Quy trình huấn luyện | Huấn luyện cố định 1 lần trên {n_train_ml} kỳ Train, học trọng số/meta trên {n_val} kỳ Val | Cuốn chiếu refit toàn bộ 7 mô hình tại từng kỳ (lùi 100 → 1) chỉ từ `0..t-1` |",
                "| Cơ chế kết hợp | Tổ hợp xác suất liên tục (SLSQP Soft Voting & L2 Logistic Stacking) | Đếm phiếu bầu rời rạc (`Votes`) kết hợp lọc / phá đồng hạng / cộng điểm theo tập `Hot / Recent / Cold / Gan` |",
                "| Thước đo trọng tâm | Log Loss, Brier Score (hiệu chuẩn xác suất) & Avg Hits@6 trên 211 kỳ Test | Tỷ lệ `Tổng số trúng / Tổng số dự báo (%)` đối chiếu mốc `13.33%` (kèm 95% Bootstrap CI & Holm-Bonferroni) |",
                "| Chống quá khớp / Data Snooping | Tách kín tập Test + `TimeSeriesSplit(5)` nội bộ trên Val + phạt L2 mạnh | Tách đôi thời gian 50/50: khóa cứng luật thắng trên 50 lượt đầu, chấm độc lập 50 lượt sau |",
                f"| Kết luận thực nghiệm chính | 0/17 mô hình vượt mốc đều; Stacking LR đạt `Test LL = 0.39268` (hậu hiệu chuẩn tối ưu) | {highlights['strategies_significantly_beating_uniform']}/{highlights['total_strategies_evaluated']} chiến lược vượt mốc `13.33%` có ý nghĩa thống kê; Best Single = `{best_single_100['hit_precision_pct']:.2f}%`, `Votes Top-6` = `{votes_top6_100['hit_precision_pct']:.2f}%`, luật Votes+Set khóa cứng đạt `{locked_set['last50_precision_pct']:.2f}%` ở 50 lượt sau |",
            ]
        )

    # Mục 4: Bổ sung kết quả Phase 4C (105 GBDT x cửa sổ trượt -> Top-15 -> C(15,3) Voting & giải mã Selection Bias)
    if phase4c_report is not None:
        exp_cfg = phase4c_report["experiment_config"]
        band_rows = phase4c_report["eval100_band_comparison"]
        mod_1_20 = next(r for r in band_rows if r["reg_mode"] == "moderate" and r["window_band"] == "1-20")
        mod_21_60 = next(r for r in band_rows if r["reg_mode"] == "moderate" and r["window_band"] == "21-60")
        str_1_20 = next(r for r in band_rows if r["reg_mode"] == "strong" and r["window_band"] == "1-20")
        str_21_60 = next(r for r in band_rows if r["reg_mode"] == "strong" and r["window_band"] == "21-60")

        causal_hl = phase4c_report["causal_strategies_highlights"]
        best_causal = causal_hl["best_causal_strategy"]
        best_ll_4c = causal_hl["best_causal_logloss"]
        split50_4c = phase4c_report["split50_causal_check"]
        locked_4c = split50_4c["locked_best_overall_first50"]
        null_ctrl = phase4c_report["selection_bias_null_control"]
        real_causal_455 = phase4c_report["distribution_455_real"]["moderate_105_causal_top15"]
        real_insample_455 = phase4c_report["distribution_455_real"]["moderate_105_insample_top15_bias"]
        jac_mod = phase4c_report["jaccard_diagnostics"]["moderate_105"]
        jac_str = phase4c_report["jaccard_diagnostics"]["strong_105"]

        pilot_a_1_20 = pilot_a_20_60 = pilot_b_1_20 = pilot_b_20_60 = pilot_exp = None
        if phase4c_pilot_summary is not None:
            for item in phase4c_pilot_summary["band_summary"]:
                if item["interpretation"] == "A" and item["window_band"] == "1-20":
                    pilot_a_1_20 = item
                elif item["interpretation"] == "A" and item["window_band"] == "20-60":
                    pilot_a_20_60 = item
                elif item["interpretation"] == "B" and item["window_band"] == "1-20":
                    pilot_b_1_20 = item
                elif item["interpretation"] == "B" and item["window_band"] == "20-60":
                    pilot_b_20_60 = item
                elif item["interpretation"] == "Expanding":
                    pilot_exp = item

        lines.extend(
            [
                "",
                "## 4. Nghiên cứu mở rộng Phase 4C: 105 Mô hình GBDT × Cửa sổ trượt → Top-15 → Tổ hợp C(15,3) → Top-12 Voting",
                "",
                f"Kho mô hình: **105 mô hình GBDT** (`XGBoost`, `LightGBM`, `CatBoost` × 35 cửa sổ trượt `full_1_60`: 10 cửa sổ `[2, 20]` + 25 cửa sổ `[21, 60]`) "
                f"kèm 3 mô hình đối chứng `Expanding`, kiến trúc `pooled_ball` (14 đặc trưng nhân quả/bóng, `N_train = 200`), "
                f"chạy cuốn chiếu trên 60 kỳ warm-up (`#{exp_cfg['warmup_range'][0]}`–`#{exp_cfg['warmup_range'][1]}`) và "
                f"**{exp_cfg['n_eval_draws']} kỳ đánh giá chính** (`#{exp_cfg['eval_range'][0]}`–`#{exp_cfg['eval_range'][1]}`, trùng khung Phase 4B).",
                "",
                "### 4.1. Tổng hợp Pilot (1–20 vs. 20–60), 100 kỳ chính & Kiểm chứng ngoại cửa sổ 200 kỳ độc lập",
                "",
                "| Giai đoạn khảo sát | Phân nhóm | Mean Top-6 Prec (%) | Max Top-6 Prec (%) | Mean Top-12 Recall (%) | Mean Log Loss | Kết luận ngắn |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        if pilot_a_1_20 and pilot_a_20_60 and pilot_b_1_20 and pilot_b_20_60 and pilot_exp:
            lines.extend(
                [
                    f"| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu A (Lookback `1–20`) | {pilot_a_1_20['mean_top6_prec_pct']:.2f}% | {pilot_a_1_20['max_top6_prec_pct']:.2f}% | {pilot_a_1_20['mean_top12_recall_pct']:.2f}% | {pilot_a_1_20['mean_log_loss']:.5f} | Sát mốc đều 13.33% |",
                    f"| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu A (Lookback `20–60`) | {pilot_a_20_60['mean_top6_prec_pct']:.2f}% | {pilot_a_20_60['max_top6_prec_pct']:.2f}% | {pilot_a_20_60['mean_top12_recall_pct']:.2f}% | {pilot_a_20_60['mean_log_loss']:.5f} | Hơn `1–20` (+1.04 pp) ở Pilot |",
                    f"| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu B (Sliding Train `1–20` / `20–60`) | {pilot_b_1_20['mean_top6_prec_pct']:.2f}% / {pilot_b_20_60['mean_top6_prec_pct']:.2f}% | {pilot_b_20_60['max_top6_prec_pct']:.2f}% | {pilot_b_20_60['mean_top12_recall_pct']:.2f}% | {pilot_b_1_20['mean_log_loss']:.5f} / {pilot_b_20_60['mean_log_loss']:.5f} | Quá khớp mạnh → loại B |",
                    f"| Pilot 50 kỳ (`#01452–#01501`) | Đối chứng `Expanding` (3 họ) | {pilot_exp['mean_top6_prec_pct']:.2f}% | {pilot_exp['max_top6_prec_pct']:.2f}% | {pilot_exp['mean_top12_recall_pct']:.2f}% | {pilot_exp['mean_log_loss']:.5f} | Cao hơn TB `20–60` ở Pilot |",
                ]
            )
        lines.extend(
            [
                f"| Chính 100 kỳ (`#01502–#01601`) | 105-Pool Mod: `1–20` (30) vs `21–60` (75) | {mod_1_20['mean_top6_prec_pct']:.2f}% vs {mod_21_60['mean_top6_prec_pct']:.2f}% | {mod_21_60['max_top6_prec_pct']:.2f}% | {mod_21_60['mean_top12_recall_pct']:.2f}% | {mod_21_60['mean_log_loss']:.5f} | Khoảng cách co còn +0.30 pp |",
                f"| Chính 100 kỳ (`#01502–#01601`) | 105-Pool Strong: `1–20` (30) vs `21–60` (75) | {str_1_20['mean_top6_prec_pct']:.2f}% vs {str_21_60['mean_top6_prec_pct']:.2f}% | {str_21_60['max_top6_prec_pct']:.2f}% | {str_21_60['mean_top12_recall_pct']:.2f}% | {str_21_60['mean_log_loss']:.5f} | Đảo chiều (`1–20` > `21–60`) |",
                "| Stress-test 200 kỳ (`#01242–#01441`) | `XGB/LGBM/CB_W30` (Mod, 3.600 dự báo) | **12.92%** (12.50% / 12.92% / 13.33%) | 13.33% | 25.44% | — | **Không có tín hiệu ngoài cửa sổ** |",
                "",
                "### 4.2. Kết luận kiểm chứng 3 lớp & Giải mã Selection Bias (40 thế giới Nhiễu thuần)",
                "",
                f"- **Kiểm chứng 30 chiến lược nhân quả trên 100 kỳ chính:** **{causal_hl['n_significantly_beating_uniform']}/{causal_hl['n_strategies_tested']} chiến lược vượt mốc `13.33%` sau hiệu chỉnh Holm-Bonferroni** (`p_binom_holm = 1.0000`, `p_boot_holm = 1.0000`). Chiến lược có điểm ước lượng cao nhất là `{best_causal['strategy_name']}` (`{best_causal['hit_precision_pct']:.2f}%`, `Log Loss = {best_causal['log_loss']:.5f}`, `p_Holm = 1.0000`); Log Loss tốt nhất thuộc `{best_ll_4c['strategy_name']}` (`{best_ll_4c['log_loss']:.5f}` > Entropy `0.39267`).",
                f"- **Độ trùng lặp cửa sổ liền kề & tách đôi 50/50:** Cặp cửa sổ sát nhau cùng họ (`|ΔW| <= 2`) có Jaccard Top-12 đạt `{jac_mod['mean_jaccard_same_family_neighbor_dW_le_2']:.3f}` (`moderate`) và `{jac_str['mean_jaccard_same_family_neighbor_dW_le_2']:.3f}` (`strong`), cao hơn rõ rệt so với ghép khác họ (`{jac_mod['mean_jaccard_cross_family']:.3f}` / `{jac_str['mean_jaccard_cross_family']:.3f}`). Chiến lược khóa cứng trên 50 kỳ đầu (`{locked_4c['strategy_name']}`, `{locked_4c['first50_precision_pct']:.2f}%`) giảm `{locked_4c['drop_pct_points']:+.2f}` pp xuống `{locked_4c['last50_precision_pct']:.2f}%` (`p = {locked_4c['last50_p_binom']:.4f}`) trên 50 kỳ sau độc lập; 455 bộ ba cố định từ Warm-up Top-15 có tương quan 50 đầu vs 50 sau chỉ là **`r = {real_causal_455['split50_triplet_check']['pearson_r_first50_vs_last50']:+.3f}`**.",
                "",
                "| Chân trời (`T`) | Mega 6/45 thật `Max(455)` (Causal Top-15) | Nhiễu thuần `Mean Max(455)` (Causal Top-15) | Mega 6/45 thật `Max(455)` (In-Sample Top-15) | Nhiễu thuần `Mean Max(455)` (In-Sample Top-15) | Nhiễu thuần `P(Max >= 16% / >= 20%)` (In-Sample) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )

        for slice_key, horizon_key, label_t in (
            ("last_100", "T_100", "`T = 100` kỳ (600 dự báo)"),
            ("last_50", "T_50", "`T = 50` kỳ (300 dự báo)"),
            ("last_30", "T_30", "`T = 30` kỳ (180 dự báo)"),
        ):
            r_c = real_causal_455["slices"][slice_key]
            r_i = real_insample_455["slices"][slice_key]
            n_h = null_ctrl["horizons"][horizon_key]
            lines.append(
                f"| {label_t} | {r_c['max_pct']:.2f}% (TB {r_c['mean_pct']:.2f}%) | "
                f"**{n_h['causal_top15_max_455_mean_pct']:.2f}%** (TB {n_h['causal_top15_mean_455_pct']:.2f}%) | "
                f"{r_i['max_pct']:.2f}% (TB {r_i['mean_pct']:.2f}%) | "
                f"**{n_h['insample_top15_max_455_mean_pct']:.2f}%** (TB {n_h['insample_top15_mean_455_pct']:.2f}%) | "
                f"{n_h['insample_top15_prob_max_ge_16_pct']:.1f}% / {n_h['insample_top15_prob_max_ge_20_pct']:.1f}% |"
            )

        lines.extend(
            [
                "",
                "### 4.3. Đối chiếu tổng thể 3 nhánh kết hợp mô hình: Phase 4A vs. Phase 4B vs. Phase 4C",
                "",
                "| Tiêu chí so sánh | Phase 4A (Soft Voting & Stacking) | Phase 4B (Walk-Forward 100 lượt + Votes & Tập đặc biệt) | Phase 4C (105 GBDT × Cửa sổ trượt → Top-15 → C(15,3) Voting) |",
                "|---|---|---|---|",
                f"| Quy mô & kiến trúc | 9 mô hình Tuned (Xác suất, 45-OvR ML, PyTorch DL), fit 1 lần trên {n_train_ml} kỳ | 7 mô hình đại diện (45-OvR + Xác suất + DL), refit cuốn chiếu 100 kỳ | 105 mô hình GBDT (`XGB/LGBM/CB` × 35 cửa sổ) + 3 `Expanding`, kiến trúc `pooled_ball` refit 160 kỳ |",
                "| Cơ chế kết hợp | Tổ hợp xác suất liên tục (SLSQP Soft Voting & L2 Stacking trên Val) | Bỏ phiếu Top-6 (`Votes`) kết hợp lọc / phá hòa / cộng điểm theo `Hot/Recent/Cold/Gan` | Ma trận điểm quá khứ (`< t`) chọn Top-15 (`Pure` / `5/5/5` / `MMR`) → 455 bộ ba `Top-12 → Top-6` |",
                "| Chống quá khớp & snooping | Khóa kín 211 kỳ Test + `TimeSeriesSplit(5)` trên Val | Tách đôi 50/50 + Cluster Bootstrap 5.000 lần + Holm-Bonferroni | Tách đôi 50/50 + Holm-Bonferroni + Stress-test 200 kỳ `#01242–#01441` + 40 thế giới Nhiễu thuần |",
                "| Tỷ lệ vượt mốc đều (Holm α=0.05) | **0/17 mô hình** (`Test LL = 0.39268`, hậu hiệu chuẩn tối ưu) | **0/26 chiến lược** (Best Single `12.83%`, `Votes Top-6 = 11.33%`) | **0/30 chiến lược** (`Top-1 Single = 16.33%`, `Cross-Family = 16.17%`, tất cả `p_Holm = 1.0000`; 200 kỳ trước = `12.92%`) |",
                "| Phát hiện khoa học đặc thù | Stacking LR trên Val là lớp hậu hiệu chuẩn sát Entropy `0.392674` nhất | Cộng hưởng `Votes >= 4 × Hot` rơi về `4.89%` do tương quan lỗi mô hình | **Giải mã `16%–20%+`:** Nhiễu thuần tạo `Max(455) = 16.95%–23.94%`, cao hơn cả dữ liệu thật ở mọi chân trời |",
            ]
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _get_group_palette_color(model_group: str) -> str:
    """Bảng màu thống nhất cho 4 biểu đồ tổng kết GĐ 5."""
    if model_group in ("Theory", "Monte Carlo", "Baseline"):
        return "#6B7280"
    if "Probabilistic" in model_group:
        return "#0284C7"
    if "Machine Learning" in model_group:
        return "#059669"
    if "Deep Learning" in model_group:
        return "#D97706"
    if "Soft Voting" in model_group:
        return "#7C3AED"
    return "#DB2777"


def plot_01_master_logloss(
    master_df: pd.DataFrame,
    output_path: Path,
    n_train_ml: int,
    n_val: int,
    n_test: int,
) -> None:
    """Biểu đồ 01 (300 DPI): Train / Val / Test Log Loss của toàn bộ mô hình Tuned & Ensemble."""
    mask = (~master_df["is_diagnostic"]) & (~master_df["model_group"].isin(["Theory", "Monte Carlo"]))
    tuned_df = master_df[mask].reset_index(drop=True)

    figure, axis = plt.subplots(figsize=(12.5, 8.2), dpi=300)
    y_positions = np.arange(len(tuned_df))
    bar_height = 0.25

    axis.barh(
        y_positions - bar_height,
        tuned_df["train_log_loss"],
        height=bar_height,
        color="#3B82F6",
        label=f"Train Log Loss ({n_train_ml} draws)",
    )
    axis.barh(
        y_positions,
        tuned_df["val_log_loss"],
        height=bar_height,
        color="#F59E0B",
        label=f"Validation Log Loss ({n_val} draws)",
    )
    axis.barh(
        y_positions + bar_height,
        tuned_df["test_log_loss"],
        height=bar_height,
        color="#EF4444",
        label=f"Test Log Loss ({n_test} draws)",
    )
    axis.axvline(
        THEORETICAL_UNIFORM_LOG_LOSS,
        linestyle="--",
        linewidth=1.8,
        color="#111827",
        label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.6f})",
    )

    loss_cols = ["train_log_loss", "val_log_loss", "test_log_loss"]
    x_min = max(0.365, float(tuned_df[loss_cols].min().min()) - 0.0025)
    x_max = float(tuned_df[loss_cols].max().max()) + 0.0025
    axis.set_xlim(x_min, x_max)

    axis.set_yticks(y_positions)
    axis.set_yticklabels(tuned_df["model_name"], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel("Binary Cross-Entropy (Log Loss) — Lower is Better", fontsize=10.5)
    axis.set_title(
        "Master Log Loss Comparison Across All Tuned & Ensemble Models (Train / Val / Test)",
        fontsize=12.5,
        fontweight="bold",
        pad=32,
    )
    axis.grid(axis="x", alpha=0.3)
    axis.legend(
        fontsize=8.8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=True,
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_02_master_hits_forest(
    master_df: pd.DataFrame,
    mc_band: dict[str, float],
    output_path: Path,
    n_test: int,
) -> None:
    """Biểu đồ 02 (300 DPI): Forest plot Test Avg Hits@6 kèm 95% Bootstrap CI & dải Monte Carlo 95%."""
    mask = (~master_df["is_diagnostic"]) & (~master_df["model_group"].isin(["Theory", "Monte Carlo"]))
    tuned_df = master_df[mask].reset_index(drop=True)

    figure, axis = plt.subplots(figsize=(11.8, 8.0), dpi=300)
    y_positions = np.arange(len(tuned_df))

    # Vẽ dải dao động tự nhiên 95% của Monte Carlo 1.000 lượt trên 210 kỳ Test
    axis.axvspan(
        mc_band["avg_hits_p025"],
        mc_band["avg_hits_p975"],
        color="#E5E7EB",
        alpha=0.75,
        label=(
            f"Monte Carlo 95% Sampling Band "
            f"[{mc_band['avg_hits_p025']:.3f}, {mc_band['avg_hits_p975']:.3f}]"
        ),
    )
    axis.axvline(
        THEORETICAL_AVG_HITS_AT_6,
        linestyle="--",
        linewidth=1.8,
        color="#DC2626",
        label=f"Hypergeometric Theory ({THEORETICAL_AVG_HITS_AT_6:.2f} hits/draw)",
    )

    for idx, row in tuned_df.iterrows():
        mean_val = float(row["test_avg_hits6"])
        err_lo = mean_val - float(row["test_hits6_ci_low"])
        err_hi = float(row["test_hits6_ci_high"]) - mean_val
        color = _get_group_palette_color(str(row["model_group"]))

        axis.errorbar(
            mean_val,
            idx,
            xerr=[[err_lo], [err_hi]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
        )
        axis.text(
            float(row["test_hits6_ci_high"]) + 0.008,
            idx,
            f"{mean_val:.3f}",
            va="center",
            fontsize=8.2,
            color="#1F2937",
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(tuned_df["model_name"], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0.58, 1.06)
    axis.set_xlabel("Test Average Hits@6 (with 95% Bootstrap Confidence Interval)", fontsize=10.5)
    axis.set_title(
        f"Out-of-Sample Top-6 Matching Forest Plot ({n_test} Test Draws vs Hypergeometric Theory)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    axis.grid(axis="x", alpha=0.3)
    axis.legend(fontsize=9, loc="lower right", frameon=True)
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_03_overfitting_spectrum(master_df: pd.DataFrame, output_path: Path) -> None:
    """Biểu đồ 03 (300 DPI): Đối chiếu trực diện bản Tuned và bản Thả lỏng (ML & DL)."""
    pair_specs = [
        ("Logistic Reg.", "Logistic Regression (Tuned)", "Logistic Regression (Weak Reg, C=1.0)"),
        ("Random Forest", "Random Forest (Tuned)", "Random Forest (Unpruned Diag)"),
        ("LightGBM", "LightGBM (Tuned)", "LightGBM (Default Diag)"),
        ("Seq. LSTM", "Sequence LSTM (Tuned, 3-Seed Avg)", "Sequence LSTM (Overfit Diag)"),
        ("Tabular MLP", "Tabular MLP (Tuned, 3-Seed Avg)", "Tabular MLP (Overfit Diag)"),
    ]

    lookup = master_df.set_index("model_name")
    labels: list[str] = []
    train_vals: list[float] = []
    test_vals: list[float] = []
    is_tuned_flags: list[bool] = []

    for family_name, tuned_name, overfit_name in pair_specs:
        labels.append(f"{family_name}\n[Tuned]")
        train_vals.append(float(lookup.loc[tuned_name, "train_log_loss"]))
        test_vals.append(float(lookup.loc[tuned_name, "test_log_loss"]))
        is_tuned_flags.append(True)

        labels.append(f"{family_name}\n[Overfit Diag]")
        train_vals.append(float(lookup.loc[overfit_name, "train_log_loss"]))
        test_vals.append(float(lookup.loc[overfit_name, "test_log_loss"]))
        is_tuned_flags.append(False)

    figure, axis = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    x_positions = np.arange(len(labels))
    bar_width = 0.36

    bars_train = axis.bar(
        x_positions - bar_width / 2,
        train_vals,
        width=bar_width,
        color="#2563EB",
        alpha=0.88,
        label="Train Log Loss",
    )
    bars_test = axis.bar(
        x_positions + bar_width / 2,
        test_vals,
        width=bar_width,
        color="#DC2626",
        alpha=0.88,
        label="Test Log Loss",
    )
    axis.axhline(
        THEORETICAL_UNIFORM_LOG_LOSS,
        linestyle="--",
        linewidth=1.6,
        color="#111827",
        label=f"Uniform Theory ({THEORETICAL_UNIFORM_LOG_LOSS:.4f})",
    )

    for bar_group in (bars_train, bars_test):
        for rect in bar_group:
            height = rect.get_height()
            axis.text(
                rect.get_x() + rect.get_width() / 2.0,
                height + 0.025,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=0,
            )

    # Vẽ đường phân cách mờ giữa các cặp mô hình
    for sep_idx in range(1, len(pair_specs)):
        axis.axvline(sep_idx * 2 - 0.5, color="#9CA3AF", linestyle=":", linewidth=1.0)

    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, fontsize=8.5)
    axis.set_ylabel("Binary Cross-Entropy (Log Loss)", fontsize=10.5)
    axis.set_ylim(0.0, max(test_vals) * 1.13)
    axis.set_title(
        "Overfitting Spectrum on White-Noise Lottery Data: Regularized (Tuned) vs Unregularized (Diag)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=9.5, loc="upper right", frameon=True)
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_04_calibration_and_prob_distribution(
    loaded_artifacts: list[dict[str, Any]],
    output_path: Path,
    n_test: int,
) -> None:
    """Biểu đồ 04 (300 DPI): Phân bố xác suất dự đoán trên Test & tổng xác suất trung bình 45 bóng."""
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.4), dpi=300)

    # Biểu đồ trái: Phân bố xác suất p_test của các đại diện tiêu biểu quanh đường p = 6/45
    representative_names = [
        "Smoothed Frequency (Static)",
        "Markov Chain 1st-Order (Expanding)",
        "Logistic Regression (Tuned)",
        "Random Forest (Tuned)",
        "LightGBM (Tuned)",
        "Sequence LSTM (Tuned, 3-Seed Avg)",
        "Tabular MLP (Tuned, 3-Seed Avg)",
        "Soft Voting Equal (All 9 Base)",
        "Stacking LR (Logit Space, All 9 Base)",
    ]
    artifact_lookup = {item["model_name"]: item for item in loaded_artifacts}

    box_data: list[np.ndarray] = []
    box_labels: list[str] = []
    box_colors: list[str] = []
    for name in representative_names:
        if name in artifact_lookup:
            item = artifact_lookup[name]
            box_data.append(item["p_test"].ravel())
            box_labels.append(name)
            box_colors.append(_get_group_palette_color(item["model_group"]))

    axis_left = axes[0]
    boxplot = axis_left.boxplot(
        box_data,
        orientation="horizontal",
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.6},
    )
    for patch, color in zip(boxplot["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    axis_left.axvline(
        UNIFORM_PROB,
        linestyle="--",
        linewidth=1.6,
        color="#DC2626",
        label=f"Uniform Prior p = 6/45 ({UNIFORM_PROB:.4f})",
    )
    axis_left.set_yticklabels(box_labels, fontsize=8.5)
    axis_left.invert_yaxis()
    axis_left.set_xlabel(f"Predicted Ball Probability on Test Set ({n_test} × 45 entries)", fontsize=10)
    axis_left.set_title("Test Probability Spread Around Uniform Prior 6/45", fontweight="bold")
    axis_left.grid(axis="x", alpha=0.3)
    axis_left.legend(fontsize=8.5, loc="lower right")

    # Biểu đồ phải: Tổng xác suất trung bình 45 bóng mỗi kỳ so với chuẩn 6.0
    axis_right = axes[1]
    all_names = [item["model_name"] for item in loaded_artifacts]
    mean_sums = [float(item["p_test"].sum(axis=1).mean()) for item in loaded_artifacts]
    bar_colors = [_get_group_palette_color(item["model_group"]) for item in loaded_artifacts]
    y_pos = np.arange(len(all_names))

    axis_right.barh(y_pos, mean_sums, color=bar_colors, alpha=0.85)
    axis_right.axvline(
        float(K_DRAWN),
        linestyle="--",
        linewidth=1.6,
        color="#111827",
        label="Exact Lottery Expectation (Sum = 6.00)",
    )
    min_sum = min(5.85, min(mean_sums) - 0.05)
    max_sum = max(6.15, max(mean_sums) + 0.05)
    axis_right.set_xlim(min_sum, max_sum)
    axis_right.set_yticks(y_pos)
    axis_right.set_yticklabels(all_names, fontsize=8.0)
    axis_right.invert_yaxis()
    axis_right.set_xlabel("Mean Sum of 45 Predicted Probabilities per Test Draw", fontsize=10)
    axis_right.set_title("Probability Sum Calibration (Target = 6.00 Balls/Draw)", fontweight="bold")
    axis_right.grid(axis="x", alpha=0.3)
    axis_right.legend(fontsize=8.5, loc="lower right")

    plt.suptitle(
        "Calibration & Predicted Probability Distribution Across All Model Families (Test Set)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_05_phase4b_walkforward_summary(
    phase4b_report: dict[str, Any],
    phase4b_voting_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Biểu đồ 05 (300 DPI): Tổng kết Phase 4B (Tỷ lệ trúng 100 lượt & Kiểm chứng tách đôi 50/50)."""
    uniform_pct = UNIFORM_PROB * 100.0
    split50 = phase4b_report["split50_generalization"]
    n_draws = int(phase4b_report["walkforward_window"]["n_draws"])

    # Chọn các đại diện tiêu biểu cho panel trái: 7 mô hình đơn lẻ + Votes Top-6 + Votes>=2/3 + top 4 Votes+Sets
    tier1 = phase4b_voting_df[phase4b_voting_df["tier"] == "Tier 1: Single Model"]
    tier2 = phase4b_voting_df[
        phase4b_voting_df["strategy_name"].isin(["Votes Top-6", "Votes >= 2", "Votes >= 3", "Votes >= 4"])
    ]
    tier4 = (
        phase4b_voting_df[
            (phase4b_voting_df["tier"] == "Tier 4: Votes + Special Sets")
            & (phase4b_voting_df["total_predictions"] >= 100)
        ]
        .sort_values("hit_precision_pct", ascending=False)
        .head(5)
    )
    compact_df = pd.concat([tier1, tier2, tier4], ignore_index=True)

    figure, axes = plt.subplots(1, 2, figsize=(15.2, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel trái: Hit Precision + 95% CI trên 100 lượt
    axis_left = axes[0]
    y_pos = np.arange(len(compact_df))
    axis_left.axvline(
        uniform_pct,
        linestyle="--",
        linewidth=1.7,
        color="#DC2626",
        label=f"Uniform Theory ({uniform_pct:.2f}%)",
    )

    for idx, row in compact_df.iterrows():
        group_name = str(row["group"])
        if group_name == "Single Model":
            color = "#0284C7"
        elif group_name == "Pure Votes":
            color = "#7C3AED"
        else:
            color = "#059669"

        mean_pct = float(row["hit_precision_pct"])
        err_lo = max(0.0, mean_pct - float(row["precision_ci_low_pct"]))
        err_hi = max(0.0, float(row["precision_ci_high_pct"]) - mean_pct)
        axis_left.errorbar(
            mean_pct,
            idx,
            xerr=[[err_lo], [err_hi]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.0,
        )
        axis_left.text(
            float(row["precision_ci_high_pct"]) + 0.35,
            idx,
            f"{mean_pct:.2f}%",
            va="center",
            fontsize=8.0,
            color="#1F2937",
        )

    axis_left.axhline(len(tier1) - 0.5, color="#9CA3AF", linestyle=":", linewidth=1.0)
    axis_left.axhline(len(tier1) + len(tier2) - 0.5, color="#9CA3AF", linestyle=":", linewidth=1.0)
    axis_left.set_yticks(y_pos)
    axis_left.set_yticklabels(compact_df["strategy_name"], fontsize=8.4)
    axis_left.invert_yaxis()
    axis_left.set_xlim(
        max(0.0, float(compact_df["precision_ci_low_pct"].min()) - 1.5),
        float(compact_df["precision_ci_high_pct"].max()) + 4.0,
    )
    axis_left.set_xlabel("Hit Precision = Total Hits / Total Predictions (%)", fontsize=9.8)
    axis_left.set_title(f"{n_draws}-Draw Walk-Forward Hit Precision (95% Boot CI)", fontweight="bold")
    axis_left.grid(axis="x", alpha=0.3)
    axis_left.legend(fontsize=8.5, loc="lower right")

    # Panel phải: Đối chiếu 4 hạng mục khóa cứng trên 50 lượt đầu vs 50 lượt sau
    axis_right = axes[1]
    locked_specs = [
        ("Best Single\n(First 50)", split50["locked_best_single_model"]),
        ("Votes Top-6\n(Fixed)", split50["locked_votes_top6"]),
        ("Best Pure Votes\n(First 50)", split50["locked_best_pure_votes"]),
        ("Best Votes+Set\n(First 50)", split50["locked_best_votes_plus_sets"]),
    ]
    x_pos = np.arange(len(locked_specs))
    bar_w = 0.34
    first_vals = [float(item[1]["first50_precision_pct"]) for item in locked_specs]
    last_vals = [float(item[1]["last50_precision_pct"]) for item in locked_specs]
    x_labels: list[str] = []
    for title_label, spec_dict in locked_specs:
        raw_name = str(spec_dict["strategy_name"])
        short_name = raw_name.replace("Markov Chain 1st-Order", "Markov 1st-Order").replace(" AND ", " & ")
        x_labels.append(f"{title_label}\n({short_name})")

    bars_first = axis_right.bar(
        x_pos - bar_w / 2,
        first_vals,
        width=bar_w,
        color="#2563EB",
        alpha=0.88,
        label="First 50 Draws (Selection)",
    )
    bars_last = axis_right.bar(
        x_pos + bar_w / 2,
        last_vals,
        width=bar_w,
        color="#F59E0B",
        alpha=0.90,
        label="Last 50 Draws (Independent)",
    )
    axis_right.axhline(
        uniform_pct,
        linestyle="--",
        linewidth=1.6,
        color="#DC2626",
        label=f"Uniform ({uniform_pct:.2f}%)",
    )
    for bar_group in (bars_first, bars_last):
        for rect in bar_group:
            height = rect.get_height()
            axis_right.text(
                rect.get_x() + rect.get_width() / 2.0,
                height + 0.35,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    axis_right.set_xticks(x_pos)
    axis_right.set_xticklabels(x_labels, fontsize=7.8)
    axis_right.set_ylim(0.0, max(max(first_vals), max(last_vals), uniform_pct) + 4.5)
    axis_right.set_ylabel("Hit Precision (%)", fontsize=9.8)
    axis_right.set_title("50/50 Anti-Data-Snooping Generalization Check", fontweight="bold")
    axis_right.grid(axis="y", alpha=0.3)
    axis_right.legend(fontsize=8.2, loc="upper right")

    plt.suptitle(
        "Phase 4B Summary: 100-Draw Walk-Forward Voting & Special Number Sets",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def main() -> None:
    """Thực thi trọn gói Giai đoạn 5: Tổng hợp benchmark, kiểm định thống kê & xuất 4 biểu đồ."""
    start_time = time.perf_counter()
    config = load_config()
    seed = int(config["project"]["random_seed"])
    min_history = int(config["features"]["min_history"])
    mc_trials = int(config["evaluation"]["monte_carlo_trials"])

    stats_config = config.get("phase5_stats", {})
    n_paired_bootstrap = int(stats_config.get("paired_bootstrap_samples", 5000))
    significance_alpha = float(stats_config.get("significance_alpha", 0.05))

    output_dir = resolve_path("results/phase5")
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 5: Master Benchmark, Statistical Significance & Final Figures")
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
    y_test = y_all[split.test_slice]

    # 1. Tính dải Monte Carlo 95% trên 210 kỳ Test và tổng hợp bảng Master Benchmark
    print("\n[1/3] Consolidating Master Benchmark across Phases 1–4...")
    mc_band = compute_monte_carlo_95_band(y_test, n_trials=mc_trials, seed=seed)
    master_df = build_master_benchmark_dataframe(mc_band)
    master_csv_path = output_dir / "master_benchmark.csv"
    master_df.to_csv(master_csv_path, index=False, encoding="utf-8")
    print(f"  -> Consolidated {len(master_df)} rows into {master_csv_path}")

    # 2. Chạy bộ kiểm định ý nghĩa thống kê trên 210 kỳ Test
    print(
        f"\n[2/3] Running Paired Bootstrap ({n_paired_bootstrap} resamples), Wilcoxon & t-tests "
        f"with Holm-Bonferroni correction..."
    )
    loaded_artifacts: list[dict[str, Any]] = []
    for entry in PREDICTION_ARTIFACT_MAP:
        npz_path = resolve_path(entry["path"])
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing prediction artifact: {npz_path}")
        archive = np.load(npz_path)
        loaded_artifacts.append(
            {
                "model_name": entry["model_name"],
                "model_group": entry["model_group"],
                "p_test": archive["p_test"].astype(np.float64),
            }
        )

    # Dùng seed + 20 để khớp 100% với hàm evaluate_model_splits (phá đồng hạng trên tập Test)
    significance_records = run_significance_suite(
        model_entries=loaded_artifacts,
        y_test=y_test,
        n_bootstrap=n_paired_bootstrap,
        alpha=significance_alpha,
        seed=seed + 20,
    )
    sig_df = pd.DataFrame(significance_records)
    sig_csv_path = output_dir / "statistical_significance.csv"
    sig_json_path = output_dir / "statistical_significance.json"
    sig_df.to_csv(sig_csv_path, index=False, encoding="utf-8")

    n_beats_ll = int(sig_df["ll_significantly_better_than_uniform"].sum())
    n_worse_ll = int(sig_df["ll_significantly_worse_than_uniform"].sum())
    n_beats_hits = int(sig_df["hits6_significantly_better_than_theory"].sum())

    sig_payload = {
        "n_test_draws": int(len(y_test)),
        "paired_bootstrap_samples": n_paired_bootstrap,
        "significance_alpha": significance_alpha,
        "monte_carlo_95_band": mc_band,
        "summary_counts": {
            "total_models_tested": len(significance_records),
            "ll_significantly_better_than_uniform": n_beats_ll,
            "ll_significantly_worse_than_uniform": n_worse_ll,
            "hits6_significantly_better_than_theory": n_beats_hits,
        },
        "models": significance_records,
    }

    # Nạp thêm kết quả Phase 4B (nếu đã chạy) để tích hợp vào báo cáo & bộ biểu đồ tổng kết GĐ 5
    phase4b_report_path = resolve_path("results/phase4b/phase4b_report.json")
    phase4b_voting_path = resolve_path("results/phase4b/phase4b_voting_summary.csv")
    phase4b_report: dict[str, Any] | None = None
    phase4b_voting_df: pd.DataFrame | None = None
    if phase4b_report_path.exists() and phase4b_voting_path.exists():
        phase4b_report = json.loads(phase4b_report_path.read_text(encoding="utf-8"))
        phase4b_voting_df = pd.read_csv(phase4b_voting_path)
        sig_payload["phase4b_walkforward_summary"] = {
            "walkforward_window": phase4b_report["walkforward_window"],
            "highlights": phase4b_report["highlights"],
            "split50_locked": {
                "best_single_model": phase4b_report["split50_generalization"]["locked_best_single_model"],
                "votes_top6": phase4b_report["split50_generalization"]["locked_votes_top6"],
                "best_pure_votes": phase4b_report["split50_generalization"]["locked_best_pure_votes"],
                "best_votes_plus_sets": phase4b_report["split50_generalization"]["locked_best_votes_plus_sets"],
            },
        }

    # Nạp thêm kết quả Phase 4C (nếu đã chạy) để tích hợp Mục 4 & biểu đồ 06 vào GĐ 5
    phase4c_report_path = resolve_path("results/phase4c/phase4c_full_report.json")
    phase4c_pilot_path = resolve_path("results/phase4c/phase4c_pilot_summary.json")
    phase4c_report: dict[str, Any] | None = None
    phase4c_pilot_summary: dict[str, Any] | None = None
    if phase4c_report_path.exists():
        phase4c_report = json.loads(phase4c_report_path.read_text(encoding="utf-8"))
        if phase4c_pilot_path.exists():
            phase4c_pilot_summary = json.loads(phase4c_pilot_path.read_text(encoding="utf-8"))
        sig_payload["phase4c_research_summary"] = {
            "experiment_config": phase4c_report["experiment_config"],
            "eval100_band_comparison": phase4c_report["eval100_band_comparison"],
            "causal_strategies_highlights": phase4c_report["causal_strategies_highlights"],
            "split50_locked": phase4c_report["split50_causal_check"]["locked_best_overall_first50"],
            "selection_bias_null_control": phase4c_report["selection_bias_null_control"],
        }

    sig_json_path.write_text(
        json.dumps(sig_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    n_train_ml = split.train_end - split.min_history
    n_val = split.val_end - split.train_end
    n_test = int(len(y_test))

    master_md_path = output_dir / "master_benchmark.md"
    write_master_markdown(
        master_df,
        sig_df,
        master_md_path,
        n_train_ml=n_train_ml,
        n_val=n_val,
        n_test=n_test,
        min_history=min_history,
        phase4b_report=phase4b_report,
        phase4b_voting_df=phase4b_voting_df,
        phase4c_report=phase4c_report,
        phase4c_pilot_summary=phase4c_pilot_summary,
    )

    # 3. Xuất bộ biểu đồ tổng kết 300 DPI (4 hình cũ + hình 05 Phase 4B + hình 06 Phase 4C)
    print("\n[3/3] Generating publication-grade summary figures (300 DPI)...")
    plot_01_master_logloss(
        master_df,
        figures_dir / "01_master_logloss_comparison.png",
        n_train_ml=n_train_ml,
        n_val=n_val,
        n_test=n_test,
    )
    plot_02_master_hits_forest(
        master_df,
        mc_band,
        figures_dir / "02_master_hits_at_6_ci.png",
        n_test=n_test,
    )
    plot_03_overfitting_spectrum(master_df, figures_dir / "03_overfitting_spectrum.png")
    plot_04_calibration_and_prob_distribution(
        loaded_artifacts,
        figures_dir / "04_calibration_and_prob_distribution.png",
        n_test=n_test,
    )
    if phase4b_report is not None and phase4b_voting_df is not None:
        plot_05_phase4b_walkforward_summary(
            phase4b_report,
            phase4b_voting_df,
            figures_dir / "05_phase4b_walkforward_summary.png",
        )
    phase4c_fig_src = resolve_path("results/phase4c/phase4c_03_selection_bias_decoding.png")
    if phase4c_fig_src.exists():
        shutil.copy2(phase4c_fig_src, figures_dir / "06_phase4c_selection_bias_summary.png")

    total_runtime_sec = round(time.perf_counter() - start_time, 2)
    print(f"\n--- Statistical Significance Summary ({n_test} Test Draws, Holm-Bonferroni alpha=0.05) ---")
    print(f"  Models tested vs Uniform (p=6/45):         {len(significance_records)}")
    print(f"  Significantly BETTER Log Loss than Uniform:{n_beats_ll}")
    print(f"  Significantly WORSE  Log Loss than Uniform:{n_worse_ll}")
    print(f"  Significantly BETTER Hits@6 than 0.80:     {n_beats_hits}")
    print(f"\nTotal Phase 5 runtime: {total_runtime_sec:.2f}s")
    print(f"Saved: {master_csv_path}")
    print(f"Saved: {master_md_path}")
    print(f"Saved: {sig_csv_path}")
    print(f"Saved figures in: {figures_dir}")


if __name__ == "__main__":
    main()
