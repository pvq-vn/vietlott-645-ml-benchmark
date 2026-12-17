"""Kịch bản chạy Giai đoạn 4B: Kiểm thử cuốn chiếu 100 lượt (Walk-Forward), Votes & Tập số đặc biệt.

Cách sử dụng:
- Chạy đầy đủ 100 lượt cuốn chiếu trên CPU và lưu cache:
    python scripts/run_phase4b_walkforward.py
- Chạy lại nhanh phần tổng hợp, kiểm định và vẽ 3 biểu đồ từ cache có sẵn (< 2 giây):
    python scripts/run_phase4b_walkforward.py --use-cache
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
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import UNIFORM_PROB, load_config, resolve_path
from src.data.preprocess import load_processed_dataset
from src.models.walkforward import (
    analyze_special_sets_and_crosstab,
    build_all_strategy_masks,
    build_walkforward_records_dataframe,
    compute_special_sets_for_walkforward,
    compute_vote_matrix,
    evaluate_strategy_suite,
    load_best_hyperparams_from_reports,
    load_walkforward_cache,
    run_split50_generalization_check,
    run_walkforward_loop,
    save_walkforward_cache,
)

UNIFORM_PRECISION_PCT: float = UNIFORM_PROB * 100.0


def _strategy_group_color(group_name: str) -> str:
    """Bảng màu thống nhất cho các nhóm chiến lược ở Giai đoạn 4B."""
    if group_name == "Single Model":
        return "#0284C7"
    if group_name == "Pure Votes":
        return "#7C3AED"
    if "Filter" in group_name:
        return "#D97706"
    if "Tie-break" in group_name:
        return "#059669"
    return "#DB2777"


def plot_precision_comparison(
    summary_df: pd.DataFrame,
    output_path: Path,
    n_draws: int,
) -> None:
    """Biểu đồ 1 (300 DPI): So sánh tỷ lệ Tổng trúng / Tổng dự báo (%) + 95% Bootstrap CI."""
    plot_df = summary_df[summary_df["total_predictions"] > 0].reset_index(drop=True)
    n_rows = len(plot_df)

    fig_height = max(7.5, 0.36 * n_rows + 2.2)
    figure, axis = plt.subplots(figsize=(13.2, fig_height), dpi=300)
    y_positions = np.arange(n_rows)

    axis.axvline(
        UNIFORM_PRECISION_PCT,
        linestyle="--",
        linewidth=1.8,
        color="#DC2626",
        label=f"Uniform Theory p0 = 6/45 ({UNIFORM_PRECISION_PCT:.2f}%)",
        zorder=2,
    )

    seen_groups: set[str] = set()
    max_right_x = UNIFORM_PRECISION_PCT + 6.0

    for idx, row in plot_df.iterrows():
        mean_pct = float(row["hit_precision_pct"])
        ci_lo = float(row["precision_ci_low_pct"])
        ci_hi = float(row["precision_ci_high_pct"])
        err_lo = max(0.0, mean_pct - ci_lo)
        err_hi = max(0.0, ci_hi - mean_pct)
        group_name = str(row["group"])
        color = _strategy_group_color(group_name)
        legend_label = group_name if group_name not in seen_groups else None
        seen_groups.add(group_name)

        axis.errorbar(
            mean_pct,
            idx,
            xerr=[[err_lo], [err_hi]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.0,
            label=legend_label,
            zorder=3,
        )

        # Gắn nhãn phần trăm và số liệu thô (trúng/dự báo) ở bên phải thanh lỗi
        annotation_x = ci_hi + 0.45
        max_right_x = max(max_right_x, annotation_x + 7.5)
        axis.text(
            annotation_x,
            idx,
            f"{mean_pct:.2f}% ({int(row['total_hits'])}/{int(row['total_predictions'])})",
            va="center",
            fontsize=7.8,
            color="#1F2937",
        )

    # Đường ngăn cách nhẹ giữa các tầng (Tier 1 / Tier 2 / Tier 4)
    tiers = plot_df["tier"].tolist()
    for idx in range(1, n_rows):
        if tiers[idx] != tiers[idx - 1]:
            axis.axhline(idx - 0.5, color="#9CA3AF", linestyle=":", linewidth=1.0)

    min_left_x = max(0.0, float(plot_df["precision_ci_low_pct"].min()) - 2.0)
    axis.set_xlim(min_left_x, min(max_right_x, max(45.0, float(plot_df["precision_ci_high_pct"].max()) + 10.0)))
    axis.set_yticks(y_positions)
    axis.set_yticklabels(plot_df["strategy_name"], fontsize=8.6)
    axis.invert_yaxis()
    axis.set_xlabel("Hit Precision = Total Hits / Total Predictions (%) with 95% Draw-Bootstrap CI", fontsize=10.2)
    axis.set_title(
        f"Phase 4B ({n_draws}-Draw Walk-Forward): Hit Precision — Single Models vs Votes vs Votes + Special Sets",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    axis.grid(axis="x", alpha=0.3)
    axis.legend(fontsize=8.2, loc="lower right", frameon=True)
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_votes_x_sets_heatmap(
    crosstab_df: pd.DataFrame,
    output_path: Path,
    n_draws: int,
) -> None:
    """Biểu đồ 2 (300 DPI): Heatmap 2 chiều (Mức Votes x Tập số đặc biệt) kèm chú thích trúng/dự báo."""
    vote_order = ["Votes = 0", "Votes = 1", "Votes = 2", "Votes = 3", "Votes >= 4"]
    set_order = [
        "All Balls",
        "Hot (Top-12, W=30)",
        "Recent (W=3)",
        "Cold (Bottom-12, W=30)",
        "Gan (Top-12)",
        "Gan >= 10",
        "NOT Cold",
    ]

    pivot_precision = crosstab_df.pivot(
        index="vote_bucket", columns="special_set", values="hit_precision_pct"
    ).reindex(index=vote_order, columns=set_order)
    pivot_hits = crosstab_df.pivot(
        index="vote_bucket", columns="special_set", values="total_hits"
    ).reindex(index=vote_order, columns=set_order)
    pivot_preds = crosstab_df.pivot(
        index="vote_bucket", columns="special_set", values="total_predictions"
    ).reindex(index=vote_order, columns=set_order)

    annot_labels = np.empty(pivot_precision.shape, dtype=object)
    for row_idx in range(pivot_precision.shape[0]):
        for col_idx in range(pivot_precision.shape[1]):
            preds_val = int(pivot_preds.iloc[row_idx, col_idx])
            hits_val = int(pivot_hits.iloc[row_idx, col_idx])
            prec_val = pivot_precision.iloc[row_idx, col_idx]
            if preds_val == 0 or pd.isna(prec_val):
                annot_labels[row_idx, col_idx] = "N/A\n(0/0)"
            else:
                annot_labels[row_idx, col_idx] = f"{prec_val:.1f}%\n({hits_val}/{preds_val})"

    short_col_labels = [
        "All Balls\n(Baseline)",
        "Hot\n(Top-12, W=30)",
        "Recent\n(W=3)",
        "Cold\n(Bot-12, W=30)",
        "Gan\n(Top-12)",
        "Gan >= 10\n(Gap >= 10)",
        "NOT Cold\n(33 balls)",
    ]

    figure, axis = plt.subplots(figsize=(12.2, 5.8), dpi=300)
    sns.heatmap(
        pivot_precision,
        annot=annot_labels,
        fmt="",
        cmap="RdYlGn",
        center=UNIFORM_PRECISION_PCT,
        vmin=6.0,
        vmax=21.0,
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": f"Hit Precision (%) — Center = {UNIFORM_PRECISION_PCT:.2f}%"},
        annot_kws={"fontsize": 8.4},
        ax=axis,
    )
    axis.set_xticklabels(short_col_labels, rotation=0, fontsize=8.8)
    axis.set_yticklabels(vote_order, rotation=0, fontsize=9.2)
    axis.set_xlabel("Causal Special Number Set (Computed Strictly from Draws 0..t-1)", fontsize=10.2, labelpad=8)
    axis.set_ylabel("Consensus Vote Level (7 Diverse Models)", fontsize=10.2)
    axis.set_title(
        f"Phase 4B ({n_draws}-Draw Walk-Forward): Hit Precision (%) by Vote Level × Special Number Set",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def plot_split50_generalization(
    split50_report: dict[str, Any],
    output_path: Path,
) -> None:
    """Biểu đồ 3 (300 DPI): Đối chiếu 50 lượt đầu (chọn luật) vs 50 lượt sau (kiểm chứng độc lập)."""
    comp_df = pd.DataFrame(split50_report["all_strategies_split50"])
    first_n = int(split50_report["split_first_draws"])
    last_n = int(split50_report["split_last_draws"])
    min_preds = int(split50_report["min_preds_for_selection"])

    # Lọc các chiến lược có đủ dự báo trên cả 2 nửa để tránh nhiễu ngoại lai mẫu siêu nhỏ
    eligible_df = comp_df[
        (comp_df["first50_preds"] >= min_preds) & (comp_df["last50_preds"] > 0)
    ].copy()

    # Bên trái: Top 4 chiến lược đã khóa + các đại diện tiêu biểu sắp theo First-50 giảm dần
    locked_names = [
        split50_report["locked_best_single_model"]["strategy_name"],
        split50_report["locked_votes_top6"]["strategy_name"],
        split50_report["locked_best_pure_votes"]["strategy_name"],
        split50_report["locked_best_votes_plus_sets"]["strategy_name"],
    ]
    bar_df = eligible_df.sort_values("first50_precision_pct", ascending=False).head(12).reset_index(drop=True)
    # Đảm bảo tất cả chiến lược đã khóa đều xuất hiện trên biểu đồ cột
    for locked_name in locked_names:
        if locked_name not in bar_df["strategy_name"].values:
            extra_row = comp_df[comp_df["strategy_name"] == locked_name]
            bar_df = pd.concat([bar_df, extra_row], ignore_index=True)

    figure, axes = plt.subplots(1, 2, figsize=(15.0, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel trái: Grouped bar chart First-50 vs Last-50
    axis_left = axes[0]
    y_pos = np.arange(len(bar_df))
    bar_h = 0.36

    axis_left.barh(
        y_pos - bar_h / 2,
        bar_df["first50_precision_pct"],
        height=bar_h,
        color="#2563EB",
        alpha=0.88,
        label=f"First {first_n} Draws (Rule Selection)",
    )
    axis_left.barh(
        y_pos + bar_h / 2,
        bar_df["last50_precision_pct"],
        height=bar_h,
        color="#F59E0B",
        alpha=0.90,
        label=f"Last {last_n} Draws (Independent Check)",
    )
    axis_left.axvline(
        UNIFORM_PRECISION_PCT,
        linestyle="--",
        linewidth=1.6,
        color="#DC2626",
        label=f"Uniform Theory ({UNIFORM_PRECISION_PCT:.2f}%)",
    )

    display_labels: list[str] = []
    for _, row in bar_df.iterrows():
        name = str(row["strategy_name"])
        if name == split50_report["locked_best_votes_plus_sets"]["strategy_name"]:
            display_labels.append(f"[Locked Best Set] {name}")
        elif name == split50_report["locked_best_single_model"]["strategy_name"]:
            display_labels.append(f"[Locked Best Single] {name}")
        elif name == "Votes Top-6":
            display_labels.append("[Fixed] Votes Top-6")
        else:
            display_labels.append(name)

    axis_left.set_yticks(y_pos)
    axis_left.set_yticklabels(display_labels, fontsize=8.3)
    axis_left.invert_yaxis()
    axis_left.set_xlabel("Hit Precision = Total Hits / Total Predictions (%)", fontsize=9.8)
    axis_left.set_title(
        f"First {first_n} Draws vs Last {last_n} Draws (Anti-Data-Snooping)",
        fontweight="bold",
        pad=48,
    )
    axis_left.grid(axis="x", alpha=0.3)
    axis_left.legend(
        fontsize=8.0,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=True,
    )

    # Panel phải: Scatter plot First-50 vs Last-50 trên toàn bộ chiến lược đủ mẫu
    axis_right = axes[1]
    x_vals = eligible_df["first50_precision_pct"].to_numpy()
    y_vals = eligible_df["last50_precision_pct"].to_numpy()

    for group_name, sub_df in eligible_df.groupby("group"):
        axis_right.scatter(
            sub_df["first50_precision_pct"],
            sub_df["last50_precision_pct"],
            color=_strategy_group_color(str(group_name)),
            s=58,
            alpha=0.88,
            edgecolors="#111827",
            linewidths=0.5,
            label=str(group_name),
            zorder=3,
        )

    # Làm nổi bật chiến lược Votes+Sets thắng ở 50 lượt đầu
    locked_set_row = split50_report["locked_best_votes_plus_sets"]
    axis_right.scatter(
        [locked_set_row["first50_precision_pct"]],
        [locked_set_row["last50_precision_pct"]],
        facecolors="none",
        edgecolors="#DC2626",
        s=190,
        linewidths=2.0,
        label="Locked Best Votes+Set",
        zorder=4,
    )

    all_vals = np.concatenate([x_vals, y_vals, np.array([UNIFORM_PRECISION_PCT])])
    lo_lim = max(0.0, float(all_vals.min()) - 1.5)
    hi_lim = float(all_vals.max()) + 1.5
    axis_right.plot([lo_lim, hi_lim], [lo_lim, hi_lim], linestyle=":", color="#6B7280", linewidth=1.2, label="y = x (Perfect Generalization)")
    axis_right.axvline(UNIFORM_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.2, alpha=0.75)
    axis_right.axhline(UNIFORM_PRECISION_PCT, linestyle="--", color="#DC2626", linewidth=1.2, alpha=0.75)

    corr_val = float(np.corrcoef(x_vals, y_vals)[0, 1]) if len(x_vals) >= 2 and np.std(x_vals) > 0 and np.std(y_vals) > 0 else float("nan")
    corr_text = f"Pearson r = {corr_val:+.3f}" if not np.isnan(corr_val) else "Pearson r = N/A"
    axis_right.text(
        0.04,
        0.95,
        f"{corr_text}\n(n = {len(eligible_df)} strategies, >= {min_preds} preds)",
        transform=axis_right.transAxes,
        va="top",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    axis_right.set_xlim(lo_lim, hi_lim)
    axis_right.set_ylim(lo_lim, hi_lim)
    axis_right.set_xlabel(f"First {first_n} Draws Hit Precision (%)", fontsize=9.8)
    axis_right.set_ylabel(f"Last {last_n} Draws Hit Precision (%)", fontsize=9.8)
    axis_right.set_title("Generalization Check: Selection vs Independent Half", fontweight="bold", pad=48)
    axis_right.grid(True, alpha=0.3)
    axis_right.legend(fontsize=7.6, loc="lower right", frameon=True)

    plt.suptitle(
        f"Phase 4B Split-Half Generalization Check ({first_n}/{last_n} Split — Anti-Data-Snooping)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(figure)


def main() -> None:
    """Thực thi trọn gói Giai đoạn 4B: 100-draw Walk-Forward (hoặc nạp cache), Votes & Tập đặc biệt."""
    parser = argparse.ArgumentParser(
        description="Run Phase 4B: 100-draw Walk-Forward, Voting & Special Number Sets analysis."
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse cached results/phase4b/walkforward_100_probs.npz and rerun analysis & figures only.",
    )
    args = parser.parse_args()

    total_start_time = time.perf_counter()
    config = load_config()
    seed = int(config["project"]["random_seed"])
    rolling_windows = tuple(int(w) for w in config["features"]["rolling_windows"])
    min_history = int(config["features"]["min_history"])
    low_max_number = int(config["features"]["low_max_number"])

    wf_config = config["phase4b_walkforward"]
    n_wf_draws = int(wf_config["n_walkforward_draws"])
    vote_thresholds = [int(k) for k in wf_config["vote_thresholds"]]
    special_sets_cfg = dict(wf_config["special_sets"])
    score_bonus = float(wf_config["score_bonus"])
    split_val_draws = int(wf_config["split_validation_draws"])
    min_preds_selection = int(wf_config.get("min_preds_for_selection", 100))
    n_bootstrap = int(wf_config["bootstrap_samples"])
    wf_seed = int(wf_config.get("random_seed", seed))
    dl_settings = dict(wf_config.get("dl_walkforward", {}))
    significance_alpha = float(config.get("phase5_stats", {}).get("significance_alpha", 0.05))

    output_dir = resolve_path("results/phase4b")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "walkforward_100_probs.npz"

    print("=" * 76)
    print(f"PHASE 4B: {n_wf_draws}-Draw Walk-Forward Refit, Multi-Model Voting & Special Sets")
    print("=" * 76)

    draws_df, y_all = load_processed_dataset()
    hyperparams = load_best_hyperparams_from_reports()
    print(f"Loaded clean dataset: {len(draws_df)} draws (#{draws_df['draw_id'].iloc[0]} -> #{draws_df['draw_id'].iloc[-1]})")

    # Bước 4B.1: Chạy vòng lặp cuốn chiếu 100 lượt hoặc nạp lại từ Cache
    if args.use_cache and cache_path.exists():
        print(f"\n[1/4] Loading cached 100-draw walk-forward predictions from {cache_path}...")
        wf_data = load_walkforward_cache(cache_path)
        used_cache = True
    else:
        if args.use_cache:
            print(f"\n[1/4] Cache file not found ({cache_path}); running full {n_wf_draws}-draw walk-forward on CPU...")
        else:
            print(f"\n[1/4] Running full {n_wf_draws}-draw walk-forward loop (step_back = {n_wf_draws}..1) on CPU...")
        wf_data = run_walkforward_loop(
            draws_df=draws_df,
            y_all=y_all,
            hyperparams=hyperparams,
            n_walkforward_draws=n_wf_draws,
            rolling_windows=rolling_windows,
            min_history=min_history,
            low_max_number=low_max_number,
            dl_settings=dl_settings,
            seed=wf_seed,
            torch_num_threads=4,
            progress_every=10,
        )
        save_walkforward_cache(cache_path, wf_data)
        used_cache = False
        print(f"  -> Saved cache ({wf_data['loop_runtime_sec']:.2f}s loop runtime): {cache_path}")

    probs = wf_data["probs"]
    top6_picks = wf_data["top6_picks"]
    y_true = wf_data["y_true"]
    model_names = [str(name) for name in wf_data["model_names"]]
    start_draw_index = int(wf_data["start_draw_index"])

    # Kiểm tra chặt không có NaN/Inf trong xác suất
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError("Walk-forward predicted probabilities contain NaN or Inf!")

    # Bước 4B.2: Tính các tập số đặc biệt nhân quả & xuất bảng 100 bản ghi chi tiết
    print("\n[2/4] Computing causal Special Number Sets (Hot/Recent/Cold/Gan) & saving 100 records...")
    special_sets_per_draw = compute_special_sets_for_walkforward(
        y_all=y_all,
        start_draw_index=start_draw_index,
        n_walkforward_draws=len(y_true),
        special_sets_config=special_sets_cfg,
    )
    records_df = build_walkforward_records_dataframe(wf_data, special_sets_per_draw)
    records_csv_path = output_dir / "walkforward_100_records.csv"
    records_df.to_csv(records_csv_path, index=False, encoding="utf-8")
    print(f"  -> Saved {len(records_df)} detailed draw records to {records_csv_path}")

    # Bước 4B.3: Đánh giá toàn bộ 4 tầng (Single Models, Pure Votes, Special Sets & Crosstab, Votes + Sets, Split 50/50)
    print("\n[3/4] Evaluating Voting, Special Number Sets, 2D Crosstab & 50/50 Generalization Check...")
    strategies = build_all_strategy_masks(
        probs=probs,
        top6_picks=top6_picks,
        special_sets_per_draw=special_sets_per_draw,
        model_names=model_names,
        vote_thresholds=vote_thresholds,
        score_bonus=score_bonus,
    )
    voting_summary_df = evaluate_strategy_suite(
        strategies=strategies,
        y_true=y_true,
        n_bootstrap=n_bootstrap,
        alpha=significance_alpha,
        seed=wf_seed,
    )
    voting_csv_path = output_dir / "phase4b_voting_summary.csv"
    voting_summary_df.to_csv(voting_csv_path, index=False, encoding="utf-8")

    votes_matrix = compute_vote_matrix(top6_picks)
    standalone_sets_df, crosstab_df = analyze_special_sets_and_crosstab(
        votes_matrix=votes_matrix,
        special_sets_per_draw=special_sets_per_draw,
        y_true=y_true,
        n_bootstrap=n_bootstrap,
        seed=wf_seed,
    )
    combined_sets_df = pd.concat([standalone_sets_df, crosstab_df], ignore_index=True)
    sets_csv_path = output_dir / "phase4b_special_sets_analysis.csv"
    combined_sets_df.to_csv(sets_csv_path, index=False, encoding="utf-8")

    split50_report = run_split50_generalization_check(
        strategies=strategies,
        y_true=y_true,
        split_draws=split_val_draws,
        min_preds_for_selection=min_preds_selection,
        n_bootstrap=n_bootstrap,
        seed=wf_seed,
    )

    # Bước 4B.4: Vẽ 3 biểu đồ 300 DPI & lưu báo cáo JSON tổng hợp
    print("\n[4/4] Generating 3 publication-grade 300 DPI figures & saving phase4b_report.json...")
    fig1_path = output_dir / "phase4b_precision_comparison.png"
    fig2_path = output_dir / "phase4b_votes_x_sets_heatmap.png"
    fig3_path = output_dir / "phase4b_split50_generalization.png"

    plot_precision_comparison(voting_summary_df, fig1_path, n_draws=len(y_true))
    plot_votes_x_sets_heatmap(crosstab_df, fig2_path, n_draws=len(y_true))
    plot_split50_generalization(split50_report, fig3_path)

    # Tóm tắt nhanh các con số nổi bật
    single_df = voting_summary_df[voting_summary_df["tier"] == "Tier 1: Single Model"]
    best_single = single_df.sort_values("hit_precision_pct", ascending=False).iloc[0].to_dict()
    mean_single_precision_pct = float(single_df["hit_precision_pct"].mean())

    votes_top6_row = voting_summary_df[voting_summary_df["strategy_name"] == "Votes Top-6"].iloc[0].to_dict()
    tier4_df = voting_summary_df[
        (voting_summary_df["tier"] == "Tier 4: Votes + Special Sets")
        & (voting_summary_df["total_predictions"] > 0)
    ]
    best_tier4_overall = tier4_df.sort_values("hit_precision_pct", ascending=False).iloc[0].to_dict()

    tier4_sufficient = tier4_df[tier4_df["total_predictions"] >= min_preds_selection * 2]
    best_tier4_sufficient = (
        tier4_sufficient.sort_values("hit_precision_pct", ascending=False).iloc[0].to_dict()
        if not tier4_sufficient.empty
        else best_tier4_overall
    )

    total_script_sec = round(time.perf_counter() - total_start_time, 2)
    report_payload: dict[str, Any] = {
        "walkforward_window": {
            "n_draws": int(len(y_true)),
            "start_draw_index": start_draw_index,
            "end_draw_index": int(start_draw_index + len(y_true)),
            "first_draw_id": str(wf_data["draw_ids"][0]),
            "first_date": str(wf_data["dates"][0]),
            "last_draw_id": str(wf_data["draw_ids"][-1]),
            "last_date": str(wf_data["dates"][-1]),
        },
        "uniform_reference_precision_pct": UNIFORM_PRECISION_PCT,
        "models_used": model_names,
        "hyperparams_used": hyperparams,
        "special_sets_config": special_sets_cfg,
        "score_bonus": score_bonus,
        "used_cache": used_cache,
        "walkforward_loop_runtime_sec": round(float(wf_data["loop_runtime_sec"]), 2),
        "total_script_runtime_sec": total_script_sec,
        "significance_alpha": significance_alpha,
        "n_bootstrap_samples": n_bootstrap,
        "highlights": {
            "total_strategies_evaluated": int(len(voting_summary_df)),
            "strategies_significantly_beating_uniform": int(
                voting_summary_df["significantly_beats_uniform"].sum()
            ),
            "mean_single_model_precision_pct": mean_single_precision_pct,
            "best_single_model_100": best_single,
            "votes_top6_100": votes_top6_row,
            "best_votes_plus_sets_100_all": best_tier4_overall,
            "best_votes_plus_sets_100_ge200preds": best_tier4_sufficient,
        },
        "split50_generalization": split50_report,
        "standalone_special_sets": standalone_sets_df.to_dict(orient="records"),
        "voting_summary": voting_summary_df.to_dict(orient="records"),
    }

    report_json_path = output_dir / "phase4b_report.json"
    report_json_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    display_cols = [
        "strategy_name",
        "total_hits",
        "total_predictions",
        "hit_precision_pct",
        "precision_ci_low_pct",
        "precision_ci_high_pct",
        "p_value_binom",
        "p_value_bootstrap_holm",
        "hit_rate_ge_3_pct",
    ]
    print("\n--- Phase 4B Summary (100-Draw Walk-Forward, Uniform Theory = 13.33%) ---")
    print(voting_summary_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n--- 50/50 Anti-Data-Snooping Generalization Check ---")
    for label_key, title in (
        ("locked_best_single_model", "Locked Best Single Model"),
        ("locked_votes_top6", "Fixed Votes Top-6"),
        ("locked_best_pure_votes", "Locked Best Pure Votes"),
        ("locked_best_votes_plus_sets", "Locked Best Votes + Special Set"),
    ):
        entry = split50_report[label_key]
        print(
            f"  {title:32s}: {entry['strategy_name']:34s} | "
            f"First 50: {entry['first50_precision_pct']:5.2f}% ({entry['first50_hits']}/{entry['first50_preds']}) -> "
            f"Last 50: {entry['last50_precision_pct']:5.2f}% ({entry['last50_hits']}/{entry['last50_preds']}, "
            f"p_binom={entry['last50_p_binom']:.4f})"
        )

    print(f"\nWalk-Forward loop time: {wf_data['loop_runtime_sec']:.2f}s | Script total: {total_script_sec:.2f}s")
    print(f"Saved: {records_csv_path}")
    print(f"Saved: {voting_csv_path}")
    print(f"Saved: {sets_csv_path}")
    print(f"Saved: {report_json_path}")


if __name__ == "__main__":
    main()
