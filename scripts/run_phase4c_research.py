"""Giai đoạn 4C — Nghiên cứu đầy đủ: 105 GBDT × Cửa sổ trượt -> Top-15 -> C(15,3)=455 -> Top-12 Voting -> Top-6.

Thực thi trọn gói Bước 2 -> Bước 5 (có hỗ trợ cờ `--use-cache` để chạy lại toàn bộ phân tích & vẽ hình
trong vài giây sau khi đã huấn luyện và lưu cache 105 mô hình × 160 kỳ):
  - Bước 2: Huấn luyện cuốn chiếu 105 mô hình (3 họ GBDT × 35 cửa sổ) trên 160 kỳ (60 warm-up + 100 eval)
    cho cả 2 chế độ điều chuẩn (`moderate` và `strong`), lưu cache `.npz`.
  - Bước 3: Khảo sát hệ thống Ma trận điểm lịch sử (`top6_hits`, `top12_hits`, `neg_log_loss`, `neg_brier`,
    `exp_decay`), độ dài nhìn lùi `L_eval in {10, 20, 30, 50, Expanding}` và 3 chế độ chọn Top-15
    (`pure_score`, `diversity_mmr`, `cross_family_quota`).
  - Bước 4: Khảo sát 5 cơ chế phá đồng hạng (`mean_probs`, `weighted_probs`, `borda_rank`,
    `weighted_borda_rank`, `historical_ball_matrix`) và đánh giá 455 tổ hợp theo đúng 3 góc nhìn:
    (1) True Causal Walk-Forward, (2) Phân phối 455 tổ hợp (100/50/30 kỳ), (3) Đối chứng Selection Bias
    trên dữ liệu nhiễu thuần (Monte Carlo 40 thế giới ngẫu nhiên).
  - Bước 5: Cải tiến Cross-Family / Diversity-Filtered Triplet & Kiểm chứng 3 lớp (Cluster Bootstrap +
    Holm-Bonferroni, tách đôi 50/50, đồng bộ 4 độ đo Hit Precision / Hits@6 / Top-12 Recall / Log Loss).
"""

from __future__ import annotations

import argparse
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
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import K_DRAWN, N_NUMBERS, THEORETICAL_UNIFORM_LOG_LOSS, UNIFORM_PROB, resolve_path
from src.data.preprocess import load_processed_dataset
from src.evaluation.metrics import compute_log_loss
from src.models.phase4c_gbdt_pool import (
    filter_pool_by_windows,
    load_phase4c_cache,
    run_105_model_walkforward,
    run_expanding_reference_models,
    save_phase4c_cache,
)
from src.models.phase4c_voting_c15_3 import (
    UNIFORM_TOP6_PRECISION_PCT,
    UNIFORM_TOP12_RECALL_PCT,
    apply_holm_to_strategy_rows,
    compute_causal_jaccard_matrix,
    evaluate_all_455_triplets_distribution,
    evaluate_strategy_3_layers,
    run_causal_c15_3_pipeline,
    run_null_selection_bias_experiment,
    top12_picks_to_masks_and_borda,
)

# 2 bộ 35 cửa sổ trượt chuẩn
WINDOWS_35_BAND_20_60: list[int] = [
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 46, 48, 50, 52, 54,
    55, 56, 57, 58, 60,
]

WINDOWS_35_FULL_1_60: list[int] = [
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20,
    21, 22, 23, 24, 25, 26, 28, 30, 32, 34,
    36, 38, 40, 42, 44, 46, 48, 50, 52, 54,
    55, 56, 58, 59, 60,
]


def summarize_105_individual_models(pool_data: dict[str, Any], reg_label: str) -> pd.DataFrame:
    """Tổng hợp hiệu năng từng mô hình trong 105 mô hình trên đúng 100 kỳ đánh giá chính."""
    eval_offset = int(pool_data["n_warmup_draws"])
    n_eval = int(pool_data["n_eval_draws"])
    probs = pool_data["probs"][eval_offset : eval_offset + n_eval].astype(np.float64)
    top12 = pool_data["top12_picks"][eval_offset : eval_offset + n_eval]
    top6 = pool_data["top6_picks"][eval_offset : eval_offset + n_eval]
    y_eval = pool_data["y_true"][eval_offset : eval_offset + n_eval]
    y_bool = y_eval > 0

    rows: list[dict[str, Any]] = []
    n_models = probs.shape[1]
    row_grid = np.arange(n_eval)[:, None]

    for m_idx in range(n_models):
        hits6 = int(y_bool[row_grid, top6[:, m_idx, :] - 1].sum())
        hits12 = int(y_bool[row_grid, top12[:, m_idx, :] - 1].sum())
        ll_val = compute_log_loss(y_eval, probs[:, m_idx, :])
        rows.append(
            {
                "reg_mode": reg_label,
                "model_name": str(pool_data["model_names"][m_idx]),
                "family": str(pool_data["model_families"][m_idx]),
                "window": int(pool_data["model_windows"][m_idx]),
                "window_band": "1-20" if int(pool_data["model_windows"][m_idx]) <= 20 else "21-60",
                "hits_top6": hits6,
                "top6_precision_pct": (hits6 / float(n_eval * K_DRAWN)) * 100.0,
                "avg_hits_at_6": hits6 / float(n_eval),
                "hits_top12": hits12,
                "top12_precision_pct": (hits12 / float(n_eval * 12)) * 100.0,
                "top12_recall_pct": (hits12 / float(n_eval * K_DRAWN)) * 100.0,
                "log_loss": ll_val,
            }
        )
    return pd.DataFrame(rows)


def run_step3_ablation(pool_data: dict[str, Any], y_all: np.ndarray) -> pd.DataFrame:
    """Bước 3: Quét có hệ thống tiêu chí Ma trận điểm lịch sử, cửa sổ L_eval và chế độ chọn Top-15."""
    criteria_specs = [
        ("top6_hits", 1.0, "Top-6 Hits"),
        ("top12_hits", 1.0, "Top-12 Hits"),
        ("neg_log_loss", 1.0, "Neg Log Loss"),
        ("neg_brier", 1.0, "Neg Brier"),
        ("top12_hits", 0.92, "Top-12 Hits (ExpDecay 0.92)"),
        ("top6_hits", 0.92, "Top-6 Hits (ExpDecay 0.92)"),
    ]
    lookbacks: list[int | None] = [10, 20, 30, 50, None]
    top15_modes = ["pure_score", "diversity_mmr", "cross_family_quota"]

    rows: list[dict[str, Any]] = []
    for crit, decay, crit_label in criteria_specs:
        for lb in lookbacks:
            lb_label = "Expanding" if lb is None else f"L={lb}"
            # Với các tiêu chí phụ, chạy đầy đủ pure_score; với top12_hits & neg_log_loss chạy cả 3 top15_modes
            modes_to_run = top15_modes if (crit in ("top12_hits", "neg_log_loss") and decay == 1.0) else ["pure_score"]
            for t15_mode in modes_to_run:
                out = run_causal_c15_3_pipeline(
                    pool_data=pool_data,
                    y_all_full=y_all,
                    scoring_criterion=crit,
                    eval_lookback=lb,
                    exp_decay=decay,
                    top15_mode=t15_mode,
                    diversity_lambda=0.5,
                    tie_break_mode="mean_probs",
                    triplet_eval_lookback=lb,
                )
                y_eval = out["y_eval"]
                row_entry: dict[str, Any] = {
                    "criterion_label": crit_label,
                    "criterion": crit,
                    "exp_decay": decay,
                    "eval_lookback": lb_label,
                    "top15_mode": t15_mode,
                }
                for key_short, strat_key in (
                    ("top1_triplet", "causal_top1_triplet"),
                    ("top5_triplets", "causal_top5_triplets"),
                    ("all455", "causal_all455_triplets"),
                    ("cross_family", "causal_best_cross_family_triplet"),
                    ("diverse_triplet", "causal_best_diverse_triplet"),
                    ("top1_single", "causal_top1_single_model"),
                ):
                    hits = int((out["selected_masks"][strat_key] & (y_eval > 0)).sum())
                    row_entry[f"{key_short}_prec_pct"] = (hits / float(len(y_eval) * K_DRAWN)) * 100.0
                row_entry["all455_log_loss"] = compute_log_loss(y_eval, out["pred_probs"]["causal_all455_triplets"])
                row_entry["top1_log_loss"] = compute_log_loss(y_eval, out["pred_probs"]["causal_top1_triplet"])
                total_slots = max(1, out["band_counts_in_top15"]["1-20"] + out["band_counts_in_top15"]["21-60"])
                row_entry["top15_pct_band_1_20"] = (out["band_counts_in_top15"]["1-20"] / float(total_slots)) * 100.0
                row_entry["top15_pct_band_21_60"] = (out["band_counts_in_top15"]["21-60"] / float(total_slots)) * 100.0
                row_entry["top15_mean_jaccard"] = out["mean_top15_jaccard"]
                rows.append(row_entry)

    return pd.DataFrame(rows)


def compute_pool_jaccard_diagnostics(pool_data: dict[str, Any]) -> dict[str, float]:
    """Đo độ trùng lặp Jaccard Top-12 giữa cửa sổ liền kề cùng họ vs khác họ trên 60 kỳ warm-up."""
    top12_masks, _ = top12_picks_to_masks_and_borda(pool_data["top12_picks"])
    eval_offset = int(pool_data["n_warmup_draws"])
    j_mat = compute_causal_jaccard_matrix(top12_masks, current_draw_pos=eval_offset, eval_lookback=eval_offset)
    fams = [str(f) for f in pool_data["model_families"]]
    wins = [int(w) for w in pool_data["model_windows"]]
    n_m = len(fams)

    same_fam_neighbor: list[float] = []
    same_fam_far: list[float] = []
    cross_fam_all: list[float] = []
    all_pairs: list[float] = []

    for i in range(n_m):
        for j in range(i + 1, n_m):
            val = float(j_mat[i, j])
            all_pairs.append(val)
            if fams[i] == fams[j]:
                if abs(wins[i] - wins[j]) <= 2:
                    same_fam_neighbor.append(val)
                elif abs(wins[i] - wins[j]) >= 20:
                    same_fam_far.append(val)
            else:
                cross_fam_all.append(val)

    return {
        "mean_jaccard_all_pairs": float(np.mean(all_pairs)),
        "mean_jaccard_same_family_neighbor_dW_le_2": float(np.mean(same_fam_neighbor)) if same_fam_neighbor else float("nan"),
        "mean_jaccard_same_family_far_dW_ge_20": float(np.mean(same_fam_far)) if same_fam_far else float("nan"),
        "mean_jaccard_cross_family": float(np.mean(cross_fam_all)) if cross_fam_all else float("nan"),
    }


def run_step4_tiebreak_comparison(
    pool_data: dict[str, Any],
    y_all: np.ndarray,
    best_criterion: str = "top12_hits",
    best_lookback: int | None = 30,
) -> pd.DataFrame:
    """Bước 4: So sánh 5 công thức phá đồng hạng (tie-breaking) trên cùng pipeline nhân quả."""
    tie_modes = [
        ("mean_probs", "Mean Probs (3 models)"),
        ("weighted_probs", "History-Weighted Probs"),
        ("borda_rank", "Borda Rank (12..1)"),
        ("weighted_borda_rank", "Weighted Borda Rank"),
        ("historical_ball_matrix", "Historical Ball Matrix + Probs"),
    ]
    rows: list[dict[str, Any]] = []
    for tb_key, tb_label in tie_modes:
        out = run_causal_c15_3_pipeline(
            pool_data=pool_data,
            y_all_full=y_all,
            scoring_criterion=best_criterion,
            eval_lookback=best_lookback,
            exp_decay=1.0,
            top15_mode="pure_score",
            tie_break_mode=tb_key,
            triplet_eval_lookback=best_lookback,
        )
        y_eval = out["y_eval"]
        for strat_key, strat_label in (
            ("causal_top1_triplet", "Causal Top-1 Triplet"),
            ("causal_top5_triplets", "Causal Top-5 Triplets"),
            ("causal_all455_triplets", "Causal All-455 Ensemble"),
            ("causal_best_cross_family_triplet", "Causal Cross-Family Triplet"),
            ("causal_best_diverse_triplet", "Causal Diverse Triplet"),
        ):
            ev = evaluate_strategy_3_layers(
                strategy_name=f"{tb_label} | {strat_label}",
                group_name=tb_label,
                selected_mask=out["selected_masks"][strat_key],
                y_true=y_eval,
                predicted_probs=out["pred_probs"][strat_key],
                n_bootstrap=5000,
                seed=42,
            )
            ev["tie_break_mode"] = tb_key
            ev["strategy_key"] = strat_key
            rows.append(ev)

    return pd.DataFrame(rows)


def evaluate_50_50_split_for_strategies(
    strategy_masks: dict[str, np.ndarray],
    strategy_groups: dict[str, str],
    y_eval: np.ndarray,
) -> dict[str, Any]:
    """Kiểm chứng tách đôi 50/50 chống Data Snooping cho toàn bộ chiến lược nhân quả Phase 4C."""
    n_eval = len(y_eval)
    half = n_eval // 2
    y_first = y_eval[:half] > 0
    y_last = y_eval[half:] > 0

    rows: list[dict[str, Any]] = []
    for name, mask in strategy_masks.items():
        m_first = mask[:half]
        m_last = mask[half:]
        h_first = int((m_first & y_first).sum())
        p_first = int(m_first.sum())
        h_last = int((m_last & y_last).sum())
        p_last = int(m_last.sum())

        prec_first = (h_first / float(p_first)) * 100.0
        prec_last = (h_last / float(p_last)) * 100.0
        p_binom_last = float(stats.binomtest(h_last, p_last, p=UNIFORM_PROB, alternative="two-sided").pvalue)
        rows.append(
            {
                "strategy_name": name,
                "group": strategy_groups[name],
                "first50_hits": h_first,
                "first50_preds": p_first,
                "first50_precision_pct": prec_first,
                "last50_hits": h_last,
                "last50_preds": p_last,
                "last50_precision_pct": prec_last,
                "drop_pct_points": prec_last - prec_first,
                "last50_p_binom": p_binom_last,
            }
        )

    df = pd.DataFrame(rows)
    best_first50_row = df.sort_values(["first50_precision_pct", "strategy_name"], ascending=[False, True]).iloc[0]
    best_improvement_df = df[df["group"].str.contains("Improvement|Cross-Family|Diversity", case=False)]
    best_imp_row = (
        best_improvement_df.sort_values(["first50_precision_pct", "strategy_name"], ascending=[False, True]).iloc[0]
        if len(best_improvement_df) > 0
        else best_first50_row
    )
    corr_val = (
        float(np.corrcoef(df["first50_precision_pct"], df["last50_precision_pct"])[0, 1])
        if len(df) >= 2 and df["first50_precision_pct"].std() > 0 and df["last50_precision_pct"].std() > 0
        else float("nan")
    )
    return {
        "locked_best_overall_first50": best_first50_row.to_dict(),
        "locked_best_improvement_first50": best_imp_row.to_dict(),
        "pearson_r_first50_vs_last50": corr_val,
        "all_strategies": rows,
    }


def plot_01_pilot_windows(pilot_csv: Path, output_path: Path) -> None:
    """Biểu đồ 1 (300 DPI): Pilot Bước 1 — Dải 1–20 vs 20–60 cho Cách hiểu A & B (3 họ GBDT)."""
    if not pilot_csv.exists():
        return
    df = pd.read_csv(pilot_csv)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=300)

    family_colors = {"XGBoost": "#2563EB", "LightGBM": "#059669", "CatBoost": "#D97706"}

    for ax_idx, (interp, title_str) in enumerate(
        [
            ("A", "Interpretation A: Feature Lookback Window W"),
            ("B", "Interpretation B: Sliding Training Window W"),
        ]
    ):
        ax = axes[ax_idx]
        sub = df[df["interpretation"] == interp].sort_values("window_size")
        ax.axvspan(1, 20.5, color="#FEE2E2", alpha=0.45, label="Band 1–20")
        ax.axvspan(20.5, 62, color="#DCFCE7", alpha=0.45, label="Band 20–60")
        ax.axhline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.6, label="Uniform (13.33%)")

        for fam, fdf in sub.groupby("family"):
            ax.plot(
                fdf["window_size"],
                fdf["top6_precision_pct"],
                marker="o",
                linewidth=1.8,
                markersize=5.5,
                color=family_colors[str(fam)],
                label=str(fam),
            )

        ax.set_xlim(0, 63)
        ax.set_xlabel("Sliding Window Size W (draws)", fontsize=9.5)
        ax.set_ylabel("Top-6 Hit Precision (%)", fontsize=9.5)
        ax.set_title(title_str, fontweight="bold", fontsize=10.5)
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(fontsize=7.6, loc="lower right", ncol=2, frameon=True)

    # Panel 3: Log Loss theo cửa sổ W (so sánh độ hiệu chuẩn giữa Band 1–20, 20–60 và Expanding)
    ax3 = axes[2]
    band_df = (
        df.groupby(["interpretation", "window_band"], as_index=False)
        .agg(mean_top6=("top6_precision_pct", "mean"), mean_ll=("log_loss", "mean"))
    )
    labels = [f"{r['interpretation']}\n({r['window_band']})" for _, r in band_df.iterrows()]
    x_pos = np.arange(len(labels))
    bars = ax3.bar(x_pos, band_df["mean_ll"], color=["#93C5FD", "#2563EB", "#FCD34D", "#D97706", "#10B981"][: len(labels)], alpha=0.9)
    ax3.axhline(THEORETICAL_UNIFORM_LOG_LOSS, linestyle="--", color="#DC2626", linewidth=1.6, label=f"Uniform LL ({THEORETICAL_UNIFORM_LOG_LOSS:.4f})")
    for rect in bars:
        h = rect.get_height()
        ax3.text(rect.get_x() + rect.get_width() / 2.0, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.0)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, fontsize=8.2)
    ax3.set_ylabel("Mean Binary Cross-Entropy (Log Loss)", fontsize=9.5)
    ax3.set_title("Log Loss Calibration: 1–20 vs 20–60 vs Expanding", fontweight="bold", fontsize=10.5)
    ax3.set_ylim(0.35, float(band_df["mean_ll"].max()) + 0.04)
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8.2, loc="upper right")

    plt.suptitle("Phase 4C Pilot (Step 1): Sliding Window Band 1–20 vs 20–60 across 3 GBDT Families (50 Warm-Up Draws)", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_02_causal_strategies_and_split50(
    causal_df: pd.DataFrame,
    split50_data: dict[str, Any],
    output_path: Path,
) -> None:
    """Biểu đồ 2 (300 DPI): Trái = Forest plot các chiến lược nhân quả Phase 4C; Phải = Tách đôi 50/50."""
    plot_df = causal_df.reset_index(drop=True)
    fig_h = max(7.4, 0.30 * len(plot_df) + 1.8)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, fig_h), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel trái: Forest plot Hit Precision kèm 95% Cluster Bootstrap CI
    ax_l = axes[0]
    y_pos = np.arange(len(plot_df))
    ax_l.axvline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.7, label=f"Uniform Theory ({UNIFORM_TOP6_PRECISION_PCT:.2f}%)")

    group_palette = {
        "Expanding Ref": "#64748B",
        "Causal Core (105 Mod)": "#2563EB",
        "Causal Core (105 Strong)": "#0284C7",
        "Sub-Pool 21-60 (75 Models)": "#EA580C",
        "Improvement (Diversity/Cross-Family)": "#059669",
        "Tie-Break Variant": "#7C3AED",
    }

    for idx, row in plot_df.iterrows():
        color = group_palette.get(str(row["group"]), "#334155")
        val = float(row["hit_precision_pct"])
        err_lo = max(0.0, val - float(row["ci_low_pct"]))
        err_hi = max(0.0, float(row["ci_high_pct"]) - val)
        ax_l.errorbar(val, idx, xerr=[[err_lo], [err_hi]], fmt="o", color=color, ecolor=color, elinewidth=1.7, capsize=3.2, markersize=5.8)
        ax_l.text(float(row["ci_high_pct"]) + 0.3, idx, f"{val:.2f}% ({int(row['total_hits'])}/600)", va="center", fontsize=7.6, color="#1F2937")

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(plot_df["strategy_name"], fontsize=8.0)
    ax_l.invert_yaxis()
    ax_l.set_xlim(max(0.0, float(plot_df["ci_low_pct"].min()) - 1.2), float(plot_df["ci_high_pct"].max()) + 4.8)
    ax_l.set_xlabel("Top-6 Hit Precision = Total Hits / Total Predictions (%)", fontsize=9.5)
    ax_l.set_title("True Causal Walk-Forward (100 Draws, 95% Boot CI)", fontweight="bold", pad=12)
    ax_l.grid(axis="x", alpha=0.3)
    ax_l.legend(fontsize=8.2, loc="lower right")

    # Panel phải: Tách đôi 50/50 chống Data Snooping (First 50 vs Last 50)
    ax_r = axes[1]
    s50_df = pd.DataFrame(split50_data["all_strategies"])
    x_v = s50_df["first50_precision_pct"].to_numpy()
    y_v = s50_df["last50_precision_pct"].to_numpy()

    for grp, gdf in s50_df.groupby("group"):
        ax_r.scatter(
            gdf["first50_precision_pct"],
            gdf["last50_precision_pct"],
            color=group_palette.get(str(grp), "#334155"),
            s=65,
            alpha=0.9,
            edgecolors="#111827",
            linewidths=0.6,
            label=str(grp),
            zorder=3,
        )

    winner = split50_data["locked_best_overall_first50"]
    ax_r.scatter(
        [winner["first50_precision_pct"]],
        [winner["last50_precision_pct"]],
        facecolors="none",
        edgecolors="#DC2626",
        s=200,
        linewidths=2.0,
        label="Locked #1 on First 50",
        zorder=4,
    )

    all_v = np.concatenate([x_v, y_v, np.array([UNIFORM_TOP6_PRECISION_PCT])])
    lo = max(4.0, float(all_v.min()) - 1.5)
    hi = float(all_v.max()) + 1.8
    ax_r.plot([lo, hi], [lo, hi], linestyle=":", color="#6B7280", linewidth=1.2)
    ax_r.axvline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.3, alpha=0.8)
    ax_r.axhline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.3, alpha=0.8)

    r_val = split50_data["pearson_r_first50_vs_last50"]
    r_str = f"Pearson r = {r_val:+.3f}" if not np.isnan(r_val) else "Pearson r = N/A"
    ax_r.text(
        0.04,
        0.96,
        f"{r_str}\nLocked #1 First-50: {winner['first50_precision_pct']:.2f}%\n-> Independent Last-50: {winner['last50_precision_pct']:.2f}%",
        transform=ax_r.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax_r.set_xlim(lo, hi)
    ax_r.set_ylim(lo, hi)
    ax_r.set_xlabel("First 50 Draws Hit Precision (%) — Selection Half", fontsize=9.5)
    ax_r.set_ylabel("Last 50 Draws Hit Precision (%) — Independent Half", fontsize=9.5)
    ax_r.set_title("50/50 Anti-Data-Snooping Generalization Check", fontweight="bold", pad=12)
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=7.4, loc="lower right", frameon=True)

    plt.suptitle("Phase 4C: 105 GBDT -> Top-15 -> C(15,3)=455 Triplets (Zero-Leakage Evaluation)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_03_selection_bias_decoding(
    dist_causal: dict[str, Any],
    dist_insample: dict[str, Any],
    null_summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Biểu đồ 3 (300 DPI): Giải mã nguồn gốc 16%–20%+ (Dữ liệu thật vs Nhiễu thuần Monte Carlo)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel trái: So sánh Max(455) giữa Dữ liệu thật và Nhiễu thuần ở T = 100, 50, 30
    ax_l = axes[0]
    horizons = [100, 50, 30]
    x = np.arange(len(horizons))
    w = 0.20

    real_causal_max = [dist_causal["slices"][f"last_{h}"]["max_pct"] for h in horizons]
    null_causal_max = [null_summary["horizons"][f"T_{h}"]["causal_top15_max_455_mean_pct"] for h in horizons]
    real_insample_max = [dist_insample["slices"][f"last_{h}"]["max_pct"] for h in horizons]
    null_insample_max = [null_summary["horizons"][f"T_{h}"]["insample_top15_max_455_mean_pct"] for h in horizons]

    b1 = ax_l.bar(x - 1.5 * w, real_causal_max, width=w, color="#2563EB", label="Real Mega 6/45: Max(455) [Causal Top-15]")
    b2 = ax_l.bar(x - 0.5 * w, null_causal_max, width=w, color="#93C5FD", edgecolor="#1D4ED8", hatch="//", label="Pure Noise Null: Mean Max(455) [Causal Top-15]")
    b3 = ax_l.bar(x + 0.5 * w, real_insample_max, width=w, color="#DC2626", label="Real Mega 6/45: Max(455) [In-Sample Top-15]")
    b4 = ax_l.bar(x + 1.5 * w, null_insample_max, width=w, color="#FCA5A5", edgecolor="#B91C1C", hatch="//", label="Pure Noise Null: Mean Max(455) [In-Sample Top-15]")

    ax_l.axhline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#111827", linewidth=1.5, label="Uniform Baseline (13.33%)")
    ax_l.axhline(16.0, linestyle=":", color="#D97706", linewidth=1.3, label="16% / 20% Thresholds")
    ax_l.axhline(20.0, linestyle=":", color="#D97706", linewidth=1.3)

    for grp in (b1, b2, b3, b4):
        for rect in grp:
            h_val = rect.get_height()
            ax_l.text(rect.get_x() + rect.get_width() / 2.0, h_val + 0.35, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"T = {h} draws\n({h * 6} preds)" for h in horizons], fontsize=9.0)
    ax_l.set_ylabel("Max Hit Precision Across 455 Triplets (%)", fontsize=9.5)
    ax_l.set_ylim(0, max(max(real_insample_max), max(null_insample_max), 22.0) + 5.0)
    ax_l.set_title("Selection Bias Decoding: Real Data vs Pure Random Noise", fontweight="bold", pad=10)
    ax_l.grid(axis="y", alpha=0.3)
    ax_l.legend(fontsize=7.5, loc="upper left", frameon=True)

    # Panel phải: Scatter 455 tổ hợp trên Dữ liệu thật (50 kỳ đầu vs 50 kỳ sau)
    ax_r = axes[1]
    hits_455 = dist_causal["hits_per_draw_455"]
    half = len(hits_455) // 2
    p_first = (hits_455[:half].sum(axis=0) / float(half * K_DRAWN)) * 100.0
    p_last = (hits_455[half:].sum(axis=0) / float((len(hits_455) - half) * K_DRAWN)) * 100.0

    ax_r.scatter(p_first, p_last, s=22, alpha=0.60, color="#2563EB", edgecolors="none", label="455 Triplets (Causal Top-15)")
    win_idx = int(np.argmax(p_first))
    ax_r.scatter([p_first[win_idx]], [p_last[win_idx]], facecolors="none", edgecolors="#DC2626", s=160, linewidths=2.0, label="Max Triplet on First 50 Draws", zorder=5)
    ax_r.axvline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.3, alpha=0.8)
    ax_r.axhline(UNIFORM_TOP6_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.3, alpha=0.8)

    r_455 = float(np.corrcoef(p_first, p_last)[0, 1])
    ax_r.text(
        0.04,
        0.96,
        f"455 Triplets Stability (50 vs 50):\nPearson r = {r_455:+.3f}\nMax on First 50: {p_first[win_idx]:.2f}%\n-> Same Triplet Last 50: {p_last[win_idx]:.2f}%",
        transform=ax_r.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax_r.set_xlabel("First 50 Draws Hit Precision (%)", fontsize=9.5)
    ax_r.set_ylabel("Last 50 Draws Hit Precision (%)", fontsize=9.5)
    ax_r.set_title("Do Winning Triplets Persist? (All 455 Triplets, 50/50 Split)", fontweight="bold", pad=10)
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=8.0, loc="lower right", frameon=True)

    plt.suptitle("Phase 4C Selection Bias Analysis: Why Scanning 105 Models & 455 Triplets Produces 16%–20%+ Hits", fontsize=12.2, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    """Chạy trọn gói nghiên cứu Phase 4C (Bước 2 -> Bước 5) và xuất toàn bộ bảng số liệu & biểu đồ."""
    parser = argparse.ArgumentParser(description="Run Phase 4C: 105 GBDT -> Top-15 -> C(15,3) -> Top-12 Voting research.")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached 105-model .npz files if present.")
    parser.add_argument("--interpretation", choices=["A", "B"], default="A", help="Sliding window interpretation (A=Feature Lookback, B=Sliding Training).")
    parser.add_argument("--windows-mode", choices=["band_20_60", "full_1_60"], default="full_1_60", help="Which 35 sliding windows to use.")
    parser.add_argument("--max-train-a", type=int, default=200, help="Max training draws per step for Interpretation A.")
    parser.add_argument("--null-reps", type=int, default=40, help="Number of Monte Carlo null worlds for Selection Bias test.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Number of CPU workers for 105-model parallel run.")
    args = parser.parse_args()

    t_total = time.perf_counter()
    out_dir = resolve_path("results/phase4c")
    out_dir.mkdir(parents=True, exist_ok=True)
    draws_df, y_all = load_processed_dataset()

    windows_35 = WINDOWS_35_BAND_20_60 if args.windows_mode == "band_20_60" else WINDOWS_35_FULL_1_60
    assert len(windows_35) == 35

    print("=" * 80)
    print(f"PHASE 4C RESEARCH: 105 GBDT ({args.interpretation}, {args.windows_mode}) -> Top-15 -> C(15,3)=455")
    print("=" * 80)

    # Bước 2: Chạy hoặc nạp Cache cho cả 2 chế độ điều chuẩn ("moderate" và "strong") + 3 mô hình đối chứng Expanding
    pools: dict[str, dict[str, Any]] = {}
    expanding_refs: dict[str, dict[str, Any]] = {}
    for reg_mode in ("moderate", "strong"):
        cache_path = out_dir / f"phase4c_105models_{args.interpretation}_{args.windows_mode}_{reg_mode}.npz"
        if args.use_cache and cache_path.exists():
            print(f"\n[Step 2 | {reg_mode}] Loading cached 105-model predictions from {cache_path}...")
            pools[reg_mode] = load_phase4c_cache(cache_path)
        else:
            print(f"\n[Step 2 | {reg_mode}] Training 105 GBDT models over 160 draws (60 warm-up + 100 eval)...")
            pool_data = run_105_model_walkforward(
                draws_df=draws_df,
                y_all=y_all,
                windows=windows_35,
                n_eval_draws=100,
                n_warmup_draws=60,
                interpretation=args.interpretation,
                architecture="pooled_ball",
                reg_mode=reg_mode,
                max_train_draws_interp_a=args.max_train_a,
                min_history=100,
                seed=42,
                n_jobs=args.n_jobs,
            )
            save_phase4c_cache(cache_path, pool_data)
            pools[reg_mode] = pool_data

        exp_cache_path = out_dir / f"phase4c_expanding_ref_{reg_mode}.npz"
        if args.use_cache and exp_cache_path.exists():
            print(f"  [Expanding Ref | {reg_mode}] Loading cached 3 Expanding models from {exp_cache_path}...")
            expanding_refs[reg_mode] = load_phase4c_cache(exp_cache_path)
        else:
            print(f"  [Expanding Ref | {reg_mode}] Training 3 Expanding models (XGB, LGBM, CatBoost) over 100 eval draws...")
            exp_data = run_expanding_reference_models(
                draws_df=draws_df,
                y_all=y_all,
                n_eval_draws=100,
                reg_mode=reg_mode,
                min_history=100,
                seed=42,
                n_jobs=3,
            )
            save_phase4c_cache(exp_cache_path, exp_data)
            expanding_refs[reg_mode] = exp_data

    # Tạo sub-pool 75 mô hình dải 21-60 trực tiếp từ cache 105 mô hình (không train lại!)
    pools_21_60: dict[str, dict[str, Any]] = {
        r_mode: filter_pool_by_windows(pools[r_mode], min_window=21, max_window=60)
        for r_mode in ("moderate", "strong")
    }

    # Tổng hợp 105 mô hình đơn lẻ + 3 mô hình Expanding (cả 2 chế độ điều chuẩn)
    indiv_mod_df = summarize_105_individual_models(pools["moderate"], "moderate")
    indiv_str_df = summarize_105_individual_models(pools["strong"], "strong")
    indiv_all_df = pd.concat([indiv_mod_df, indiv_str_df], ignore_index=True)
    indiv_all_df.to_csv(out_dir / "phase4c_105models_summary.csv", index=False)

    exp_rows: list[dict[str, Any]] = []
    for r_mode in ("moderate", "strong"):
        exp_df_r = summarize_105_individual_models(expanding_refs[r_mode], f"expanding_{r_mode}")
        exp_df_r["window_band"] = "Expanding"
        exp_rows.append(exp_df_r)
    expanding_summary_df = pd.concat(exp_rows, ignore_index=True)
    expanding_summary_df.to_csv(out_dir / "phase4c_expanding_ref_summary.csv", index=False)

    # Đối chiếu trực tiếp dải 1-20 (30 model) vs dải 21-60 (75 model) trên 100 kỳ đánh giá chính
    band_eval100_df = (
        indiv_all_df.groupby(["reg_mode", "window_band"], as_index=False)
        .agg(
            n_models=("model_name", "count"),
            mean_top6_prec_pct=("top6_precision_pct", "mean"),
            max_top6_prec_pct=("top6_precision_pct", "max"),
            mean_top12_prec_pct=("top12_precision_pct", "mean"),
            mean_top12_recall_pct=("top12_recall_pct", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
    )
    band_eval100_df.to_csv(out_dir / "phase4c_eval100_band_comparison.csv", index=False)

    jaccard_diag_mod = compute_pool_jaccard_diagnostics(pools["moderate"])
    jaccard_diag_str = compute_pool_jaccard_diagnostics(pools["strong"])

    print("\n--- 105 Models (1-20 vs 21-60) & 3 Expanding Ref on 100 Eval Draws (#01502-#01601) ---")
    print(band_eval100_df.to_string(index=False))
    print("\n3 Expanding Reference Models (100 Eval Draws):")
    print(
        expanding_summary_df[
            ["reg_mode", "model_name", "hits_top6", "top6_precision_pct", "top12_recall_pct", "log_loss"]
        ].to_string(index=False)
    )
    print(f"\nPairwise Top-12 Jaccard Overlap (Moderate 105): {jaccard_diag_mod}")
    print(f"Pairwise Top-12 Jaccard Overlap (Strong   105): {jaccard_diag_str}")

    # Bước 3: Khảo sát Ma trận điểm lịch sử, L_eval và chọn Top-15 trên bản chính ("moderate")
    print("\n[Step 3] Running Historical Scoring Matrix & Top-15 Selection Ablation...")
    ablation_df = run_step3_ablation(pools["moderate"], y_all)
    ablation_df.to_csv(out_dir / "phase4c_top15_matrix_ablation.csv", index=False)
    print(
        ablation_df[
            ["criterion_label", "eval_lookback", "top15_mode", "top1_triplet_prec_pct", "top5_triplets_prec_pct", "all455_prec_pct", "cross_family_prec_pct"]
        ].head(15).to_string(index=False)
    )

    # Bước 4A: So sánh 5 công thức phá đồng hạng
    print("\n[Step 4A] Comparing 5 Tie-Breaking Mechanisms (Top-12 -> Top-6)...")
    tiebreak_df = run_step4_tiebreak_comparison(pools["moderate"], y_all, best_criterion="top12_hits", best_lookback=30)
    tiebreak_df.to_csv(out_dir / "phase4c_tiebreak_comparison.csv", index=False)

    # Bước 4B + Bước 5: Tập hợp danh mục chiến lược NHÂN QUẢ chính (gồm Expanding Ref, 105 full_1_60 và 75 band_21_60)
    print("\n[Step 4B & Step 5] Evaluating True Causal Strategies (Expanding vs 105-Pool vs 75-Pool + 50/50 Split)...")
    y_eval_100 = pools["moderate"]["y_true"][60:160]

    strategy_rows: list[dict[str, Any]] = []
    masks_for_split50: dict[str, np.ndarray] = {}
    groups_for_split50: dict[str, str] = {}
    top15_composition_log: dict[str, Any] = {}

    # Thêm 3 mô hình Expanding (Moderate) + Ensemble 3 Expanding làm mốc đối chứng trực tiếp
    exp_mod = expanding_refs["moderate"]
    exp_probs_all = exp_mod["probs"].astype(np.float64)  # (100, 3, 45)
    for idx_e, fam_name in enumerate(exp_mod["model_names"]):
        p_e = exp_probs_all[:, idx_e, :]
        m_e = np.zeros((100, N_NUMBERS), dtype=bool)
        m_e[np.arange(100)[:, None], exp_mod["top6_picks"][:, idx_e, :] - 1] = True
        lbl = f"Ref Expanding (Mod): {fam_name}"
        ev = evaluate_strategy_3_layers(lbl, "Expanding Ref", m_e, y_eval_100, predicted_probs=p_e, n_bootstrap=5000, seed=42)
        strategy_rows.append(ev)
        masks_for_split50[lbl] = m_e
        groups_for_split50[lbl] = "Expanding Ref"

    exp_mean_p = exp_probs_all.mean(axis=1)
    exp_ens_pick6 = np.argpartition(-(exp_mean_p - 1e-9 * np.arange(N_NUMBERS)[None, :]), K_DRAWN, axis=1)[:, :K_DRAWN]
    exp_ens_mask = np.zeros((100, N_NUMBERS), dtype=bool)
    exp_ens_mask[np.arange(100)[:, None], exp_ens_pick6] = True
    lbl_exp_ens = "Ref Expanding (Mod): 3-Family Ensemble"
    strategy_rows.append(
        evaluate_strategy_3_layers(lbl_exp_ens, "Expanding Ref", exp_ens_mask, y_eval_100, predicted_probs=exp_mean_p, n_bootstrap=5000, seed=42)
    )
    masks_for_split50[lbl_exp_ens] = exp_ens_mask
    groups_for_split50[lbl_exp_ens] = "Expanding Ref"

    causal_configs = [
        # (prefix, pool_source, reg_mode, criterion, lb, decay, top15_mode, tie_break, group_label)
        ("105-Pool [Mod, Top12, L=30, Pure]", "full105", "moderate", "top12_hits", 30, 1.0, "pure_score", "mean_probs", "Causal Core (105 Mod)"),
        ("105-Pool [Mod, Top12, ExpDecay, Pure]", "full105", "moderate", "top12_hits", 50, 0.92, "pure_score", "weighted_probs", "Causal Core (105 Mod)"),
        ("105-Pool [Str, Top12, L=30, Pure]", "full105", "strong", "top12_hits", 30, 1.0, "pure_score", "mean_probs", "Causal Core (105 Strong)"),
        ("75-Pool 21-60 [Mod, Top12, L=30, Pure]", "sub75", "moderate", "top12_hits", 30, 1.0, "pure_score", "mean_probs", "Sub-Pool 21-60 (75 Models)"),
        ("75-Pool 21-60 [Str, Top12, L=30, Pure]", "sub75", "strong", "top12_hits", 30, 1.0, "pure_score", "mean_probs", "Sub-Pool 21-60 (75 Models)"),
        ("105-Pool [Mod, Cross-Family 5/5/5]", "full105", "moderate", "top12_hits", 30, 1.0, "cross_family_quota", "mean_probs", "Improvement (Diversity/Cross-Family)"),
        ("105-Pool [Mod, Diversity MMR]", "full105", "moderate", "top12_hits", 30, 1.0, "diversity_mmr", "weighted_borda_rank", "Improvement (Diversity/Cross-Family)"),
        ("75-Pool 21-60 [Mod, Cross-Family 5/5/5]", "sub75", "moderate", "top12_hits", 30, 1.0, "cross_family_quota", "mean_probs", "Improvement (Diversity/Cross-Family)"),
        ("105-Pool [Str, NegLL + Cross-Family]", "full105", "strong", "neg_log_loss", 50, 1.0, "cross_family_quota", "weighted_probs", "Improvement (Diversity/Cross-Family)"),
        ("105-Pool [Mod, Borda Rank]", "full105", "moderate", "top12_hits", 30, 1.0, "pure_score", "borda_rank", "Tie-Break Variant"),
        ("105-Pool [Mod, HistBallMatrix]", "full105", "moderate", "top12_hits", 30, 1.0, "pure_score", "historical_ball_matrix", "Tie-Break Variant"),
    ]

    for prefix, pool_src, r_mode, crit, lb, decay, t15_m, tb_m, grp_lbl in causal_configs:
        selected_pool = pools[r_mode] if pool_src == "full105" else pools_21_60[r_mode]
        out = run_causal_c15_3_pipeline(
            pool_data=selected_pool,
            y_all_full=y_all,
            scoring_criterion=crit,
            eval_lookback=lb,
            exp_decay=decay,
            top15_mode=t15_m,
            diversity_lambda=0.5,
            tie_break_mode=tb_m,
            triplet_eval_lookback=lb,
        )
        top15_composition_log[prefix] = {
            "family_counts_100draws": out["family_counts_in_top15"],
            "band_counts_100draws": out["band_counts_in_top15"],
            "mean_top15_jaccard": out["mean_top15_jaccard"],
        }

        if prefix == "105-Pool [Mod, Top12, L=30, Pure]":
            pick_list = [
                ("causal_top1_triplet", f"{prefix} -> Top-1 Triplet"),
                ("causal_top5_triplets", f"{prefix} -> Top-5 Triplets"),
                ("causal_top20_triplets", f"{prefix} -> Top-20 Triplets"),
                ("causal_all455_triplets", f"{prefix} -> All-455 Ensemble"),
                ("causal_top1_single_model", f"{prefix} -> Top-1 Single"),
                ("causal_top15_mean_probs", f"{prefix} -> Top-15 Mean Probs"),
            ]
        elif "Cross-Family 5/5/5" in prefix:
            pick_list = [
                ("causal_best_cross_family_triplet", f"{prefix} -> Best 1X+1L+1C Triplet"),
                ("causal_all455_triplets", f"{prefix} -> All-455 Ensemble"),
            ]
        elif "Diversity MMR" in prefix:
            pick_list = [
                ("causal_best_diverse_triplet", f"{prefix} -> Best Diverse Triplet"),
                ("causal_all455_triplets", f"{prefix} -> All-455 Ensemble"),
            ]
        else:
            pick_list = [
                ("causal_top1_triplet", f"{prefix} -> Top-1 Triplet"),
                ("causal_all455_triplets", f"{prefix} -> All-455 Ensemble"),
            ]

        for strat_key, strat_label in pick_list:
            ev = evaluate_strategy_3_layers(
                strategy_name=strat_label,
                group_name=grp_lbl,
                selected_mask=out["selected_masks"][strat_key],
                y_true=y_eval_100,
                predicted_probs=out["pred_probs"][strat_key],
                n_bootstrap=5000,
                seed=42,
            )
            strategy_rows.append(ev)
            masks_for_split50[strat_label] = out["selected_masks"][strat_key]
            groups_for_split50[strat_label] = grp_lbl

    # Hiệu chỉnh đa kiểm định Holm-Bonferroni cho toàn bộ chiến lược nhân quả Phase 4C
    apply_holm_to_strategy_rows(strategy_rows, alpha=0.05)
    causal_df = pd.DataFrame(strategy_rows)
    causal_df.to_csv(out_dir / "phase4c_causal_strategies_summary.csv", index=False)

    split50_report = evaluate_50_50_split_for_strategies(masks_for_split50, groups_for_split50, y_eval_100)

    print("\n--- True Causal Phase 4C Strategies (100 Draws, Uniform = 13.33%) ---")
    print(
        causal_df[
            ["strategy_name", "total_hits", "hit_precision_pct", "ci_low_pct", "ci_high_pct", "top12_recall_pct", "log_loss", "p_value_binom", "p_value_bootstrap_holm", "significantly_beats_uniform"]
        ].to_string(index=False)
    )
    print(
        f"\n--- 50/50 Anti-Data-Snooping Check ---\n"
        f"  Locked #1 Overall (First 50): {split50_report['locked_best_overall_first50']['strategy_name']}\n"
        f"    First 50 = {split50_report['locked_best_overall_first50']['first50_precision_pct']:.2f}% "
        f"-> Independent Last 50 = {split50_report['locked_best_overall_first50']['last50_precision_pct']:.2f}% "
        f"(p_binom = {split50_report['locked_best_overall_first50']['last50_p_binom']:.4f})\n"
        f"  Pearson r (First 50 vs Last 50 across {len(causal_df)} causal strategies) = {split50_report['pearson_r_first50_vs_last50']:+.3f}"
    )

    # Bước 4C: Góc nhìn (2) Phân phối 455 tổ hợp & Góc nhìn (3) Thí nghiệm Selection Bias Nhiễu thuần
    print("\n[Step 4C] Computing 455-Triplet Distributions & Running Pure-Noise Selection Bias Null Control...")
    dist_mod_causal = evaluate_all_455_triplets_distribution(
        pool_data=pools["moderate"],
        y_all_full=y_all,
        scoring_criterion="top12_hits",
        eval_lookback=60,
        top15_mode="pure_score",
        tie_break_mode="mean_probs",
        in_sample_top15=False,
    )
    dist_mod_insample = evaluate_all_455_triplets_distribution(
        pool_data=pools["moderate"],
        y_all_full=y_all,
        scoring_criterion="top12_hits",
        eval_lookback=100,
        top15_mode="pure_score",
        tie_break_mode="mean_probs",
        in_sample_top15=True,
    )
    dist_str_causal = evaluate_all_455_triplets_distribution(
        pool_data=pools["strong"],
        y_all_full=y_all,
        scoring_criterion="top12_hits",
        eval_lookback=60,
        top15_mode="pure_score",
        tie_break_mode="mean_probs",
        in_sample_top15=False,
    )
    dist_sub75_causal = evaluate_all_455_triplets_distribution(
        pool_data=pools_21_60["moderate"],
        y_all_full=y_all,
        scoring_criterion="top12_hits",
        eval_lookback=60,
        top15_mode="pure_score",
        tie_break_mode="mean_probs",
        in_sample_top15=False,
    )

    null_summary = run_null_selection_bias_experiment(
        y_eval_real=pools["moderate"]["y_true"][60:160],
        y_warmup_real=pools["moderate"]["y_true"][:60],
        n_models=105,
        n_replications=args.null_reps,
        seed=2026,
    )

    # Xuất CSV tổng hợp Góc nhìn (2) + Góc nhìn (3)
    dist_rows: list[dict[str, Any]] = []
    for label_d, d_obj in (
        ("Real 105-Pool Mod [Causal Warm-up Top-15]", dist_mod_causal),
        ("Real 75-Pool 21-60 Mod [Causal Warm-up Top-15]", dist_sub75_causal),
        ("Real 105-Pool Strong [Causal Warm-up Top-15]", dist_str_causal),
        ("Real 105-Pool Mod [In-Sample Top-15 Bias]", dist_mod_insample),
    ):
        for h in (100, 50, 30):
            sl = d_obj["slices"][f"last_{h}"]
            dist_rows.append({"source": label_d, **sl})
    pd.DataFrame(dist_rows).to_csv(out_dir / "phase4c_455_distribution.csv", index=False)

    print("\n--- Selection Bias Decoding: Real 455 Triplets vs Pure Random Noise (105 Models) ---")
    for h in (100, 50, 30):
        rc = dist_mod_causal["slices"][f"last_{h}"]
        ri = dist_mod_insample["slices"][f"last_{h}"]
        nh = null_summary["horizons"][f"T_{h}"]
        print(
            f"  [T={h:3d} draws] Real CausalTop15: mean={rc['mean_pct']:.2f}%, p95={rc['p95_pct']:.2f}%, max={rc['max_pct']:.2f}% "
            f"| Null Noise CausalTop15: mean={nh['causal_top15_mean_455_pct']:.2f}%, max={nh['causal_top15_max_455_mean_pct']:.2f}% (P>=16%:{nh['causal_top15_prob_max_ge_16_pct']:.0f}%, P>=20%:{nh['causal_top15_prob_max_ge_20_pct']:.0f}%)"
        )
        print(
            f"              Real InSampleTop15: mean={ri['mean_pct']:.2f}%, p95={ri['p95_pct']:.2f}%, max={ri['max_pct']:.2f}% "
            f"| Null Noise InSampleTop15: mean={nh['insample_top15_mean_455_pct']:.2f}%, max={nh['insample_top15_max_455_mean_pct']:.2f}% (P>=16%:{nh['insample_top15_prob_max_ge_16_pct']:.0f}%, P>=20%:{nh['insample_top15_prob_max_ge_20_pct']:.0f}%)"
        )

    # Vẽ 3 biểu đồ 300 DPI
    print("\n[Charts] Generating 3 publication-grade 300 DPI figures...")
    plot_01_pilot_windows(out_dir / "phase4c_pilot_results.csv", out_dir / "phase4c_01_pilot_windows_1_20_vs_20_60.png")
    plot_02_causal_strategies_and_split50(causal_df, split50_report, out_dir / "phase4c_02_causal_strategies_and_split50.png")
    plot_03_selection_bias_decoding(dist_mod_causal, dist_mod_insample, null_summary, out_dir / "phase4c_03_selection_bias_decoding.png")

    # Lưu báo cáo JSON tổng hợp toàn bộ Phase 4C
    total_elapsed = time.perf_counter() - t_total
    full_report = {
        "experiment_config": {
            "interpretation": args.interpretation,
            "windows_mode": args.windows_mode,
            "windows_35": windows_35,
            "n_warmup_draws": 60,
            "n_eval_draws": 100,
            "warmup_range": [str(pools["moderate"]["draw_ids"][0]), str(pools["moderate"]["draw_ids"][59])],
            "eval_range": [str(pools["moderate"]["draw_ids"][60]), str(pools["moderate"]["draw_ids"][159])],
            "uniform_top6_precision_pct": UNIFORM_TOP6_PRECISION_PCT,
            "uniform_top12_recall_pct": UNIFORM_TOP12_RECALL_PCT,
        },
        "runtimes_sec": {
            "moderate_105models_160draws": pools["moderate"]["loop_runtime_sec"],
            "strong_105models_160draws": pools["strong"]["loop_runtime_sec"],
            "expanding_3models_moderate_100draws": expanding_refs["moderate"]["loop_runtime_sec"],
            "expanding_3models_strong_100draws": expanding_refs["strong"]["loop_runtime_sec"],
            "total_script_sec": round(total_elapsed, 2),
        },
        "eval100_band_comparison": band_eval100_df.to_dict(orient="records"),
        "expanding_ref_summary": expanding_summary_df.to_dict(orient="records"),
        "jaccard_diagnostics": {
            "moderate_105": jaccard_diag_mod,
            "strong_105": jaccard_diag_str,
        },
        "top15_composition_log": top15_composition_log,
        "individual_105_summary": {
            r_mode: {
                "mean_top6_precision_pct": float(rdf["top6_precision_pct"].mean()),
                "max_top6_precision_pct": float(rdf["top6_precision_pct"].max()),
                "min_top6_precision_pct": float(rdf["top6_precision_pct"].min()),
                "best_model_name": str(rdf.sort_values("top6_precision_pct", ascending=False).iloc[0]["model_name"]),
                "mean_top12_recall_pct": float(rdf["top12_recall_pct"].mean()),
                "mean_log_loss": float(rdf["log_loss"].mean()),
            }
            for r_mode, rdf in indiv_all_df.groupby("reg_mode")
        },
        "causal_strategies_highlights": {
            "n_strategies_tested": int(len(causal_df)),
            "n_significantly_beating_uniform": int(causal_df["significantly_beats_uniform"].sum()),
            "best_causal_strategy": causal_df.sort_values("hit_precision_pct", ascending=False).iloc[0].to_dict(),
            "best_causal_logloss": causal_df.sort_values("log_loss", ascending=True).iloc[0].to_dict(),
        },
        "split50_causal_check": split50_report,
        "distribution_455_real": {
            "moderate_105_causal_top15": {
                "top15_names": dist_mod_causal["top15_names"],
                "slices": dist_mod_causal["slices"],
                "split50_triplet_check": dist_mod_causal["split50_triplet_check"],
            },
            "moderate_75_band21_60_causal_top15": {
                "top15_names": dist_sub75_causal["top15_names"],
                "slices": dist_sub75_causal["slices"],
                "split50_triplet_check": dist_sub75_causal["split50_triplet_check"],
            },
            "strong_105_causal_top15": {
                "top15_names": dist_str_causal["top15_names"],
                "slices": dist_str_causal["slices"],
                "split50_triplet_check": dist_str_causal["split50_triplet_check"],
            },
            "moderate_105_insample_top15_bias": {
                "top15_names": dist_mod_insample["top15_names"],
                "slices": dist_mod_insample["slices"],
            },
        },
        "selection_bias_null_control": null_summary,
    }
    (out_dir / "phase4c_full_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nPhase 4C research completed in {total_elapsed:.1f}s! All outputs saved in: {out_dir}")


if __name__ == "__main__":
    main()
