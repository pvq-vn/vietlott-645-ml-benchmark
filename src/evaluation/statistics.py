"""Các hàm kiểm định ý nghĩa thống kê (Paired Bootstrap, Wilcoxon, t-test, Holm-Bonferroni) cho GĐ 5."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from src.config import K_DRAWN, THEORETICAL_AVG_HITS_AT_6, THEORETICAL_UNIFORM_LOG_LOSS, UNIFORM_PROB
from src.evaluation.metrics import (
    bootstrap_ci,
    compute_draw_log_losses,
    compute_hits_per_draw,
)


def holm_bonferroni_correction(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Hiệu chỉnh đa kiểm định theo phương pháp Holm-Bonferroni (step-down).

    Mục đích: khi đồng thời kiểm định nhiều mô hình (ví dụ 17 mô hình) trên cùng
    tập Test 210 kỳ, xác suất xuất hiện p < 0.05 do ngẫu nhiên tăng mạnh. Holm-Bonferroni
    giữ kiểm soát chặt tỷ lệ sai lầm loại I toàn cục (Family-Wise Error Rate <= alpha).
    """
    raw_p_values = np.asarray(p_values, dtype=np.float64)
    n_tests = len(raw_p_values)
    if n_tests == 0:
        return np.array([], dtype=np.float64)

    sorted_indices = np.argsort(raw_p_values)
    adjusted_sorted = np.empty(n_tests, dtype=np.float64)

    running_max = 0.0
    for rank_index, original_index in enumerate(sorted_indices):
        multiplier = n_tests - rank_index
        scaled_p = float(raw_p_values[original_index]) * multiplier
        running_max = max(running_max, scaled_p)
        adjusted_sorted[rank_index] = min(1.0, running_max)

    adjusted_p_values = np.empty(n_tests, dtype=np.float64)
    for rank_index, original_index in enumerate(sorted_indices):
        adjusted_p_values[original_index] = adjusted_sorted[rank_index]

    return adjusted_p_values


def paired_bootstrap_mean_diff(
    deltas: np.ndarray,
    n_bootstrap: int = 5000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired Bootstrap cho hiệu số từng kỳ (ví dụ Log Loss mô hình trừ Log Loss Uniform).

    Trả về trung bình hiệu số, khoảng tin cậy 95% và p-value hai phía (kiểm định H0: E[delta] = 0).
    """
    delta_array = np.asarray(deltas, dtype=np.float64)
    n_samples = len(delta_array)
    observed_mean = float(np.mean(delta_array))

    random_generator = np.random.default_rng(seed)
    resample_indices = random_generator.integers(0, n_samples, size=(n_bootstrap, n_samples))
    bootstrap_means = delta_array[resample_indices].mean(axis=1)

    tail_alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(bootstrap_means, [tail_alpha, 1.0 - tail_alpha])

    # Kiểm định hai phía dựa trên phân vị bootstrap (dịch tâm về H0: mean = 0)
    centered_boot_means = bootstrap_means - observed_mean
    extreme_count = int(np.sum(np.abs(centered_boot_means) >= abs(observed_mean) - 1e-15))
    p_value_two_sided = float((extreme_count + 1) / (n_bootstrap + 1))

    return {
        "mean_diff": observed_mean,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value_bootstrap": p_value_two_sided,
    }


def test_model_vs_uniform_on_test(
    model_name: str,
    model_group: str,
    y_test: np.ndarray,
    p_test: np.ndarray,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Kiểm định ý nghĩa thống kê cho 1 mô hình so với mốc ngẫu nhiên đều (p = 6/45) trên Test."""
    y_true = np.asarray(y_test, dtype=np.int8)
    y_prob = np.asarray(p_test, dtype=np.float64)
    uniform_probs = np.full_like(y_prob, UNIFORM_PROB, dtype=np.float64)

    # 1. Hiệu số Log Loss từng kỳ: delta < 0 nghĩa là mô hình tốt hơn Uniform
    model_draw_ll = compute_draw_log_losses(y_true, y_prob)
    uniform_draw_ll = compute_draw_log_losses(y_true, uniform_probs)
    ll_deltas = model_draw_ll - uniform_draw_ll

    ll_boot = paired_bootstrap_mean_diff(ll_deltas, n_bootstrap=n_bootstrap, seed=seed)

    if np.allclose(ll_deltas, 0.0, atol=1e-15):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
        ttest_stat = 0.0
        ttest_p = 1.0
    else:
        wilcoxon_res = stats.wilcoxon(ll_deltas, alternative="two-sided", zero_method="wilcox")
        wilcoxon_stat = float(wilcoxon_res.statistic)
        wilcoxon_p = float(wilcoxon_res.pvalue)

        ttest_res = stats.ttest_1samp(ll_deltas, popmean=0.0, alternative="two-sided")
        ttest_stat = float(ttest_res.statistic)
        ttest_p = float(ttest_res.pvalue)

    # 2. Chênh lệch Average Hits@6 từng kỳ so với kỳ vọng lý thuyết 0.8000
    hits_per_draw = compute_hits_per_draw(y_true, y_prob, k=K_DRAWN, seed=seed).astype(np.float64)
    hits_deltas = hits_per_draw - THEORETICAL_AVG_HITS_AT_6
    hits_mean = float(np.mean(hits_per_draw))
    hits_ci_low, hits_ci_high = bootstrap_ci(hits_per_draw, n_bootstrap=n_bootstrap, seed=seed + 5)
    hits_boot = paired_bootstrap_mean_diff(hits_deltas, n_bootstrap=n_bootstrap, seed=seed + 7)
    hits_ttest = stats.ttest_1samp(hits_per_draw, popmean=THEORETICAL_AVG_HITS_AT_6)

    return {
        "model_name": model_name,
        "model_group": model_group,
        "test_log_loss": float(np.mean(model_draw_ll)),
        "uniform_log_loss": float(THEORETICAL_UNIFORM_LOG_LOSS),
        "ll_diff_vs_uniform": ll_boot["mean_diff"],
        "ll_diff_ci_low": ll_boot["ci_low"],
        "ll_diff_ci_high": ll_boot["ci_high"],
        "ll_p_bootstrap": ll_boot["p_value_bootstrap"],
        "ll_wilcoxon_stat": wilcoxon_stat,
        "ll_p_wilcoxon": wilcoxon_p,
        "ll_ttest_stat": ttest_stat,
        "ll_p_ttest": ttest_p,
        "test_avg_hits6": hits_mean,
        "hits6_ci_low": hits_ci_low,
        "hits6_ci_high": hits_ci_high,
        "hits6_diff_vs_theory": float(hits_mean - THEORETICAL_AVG_HITS_AT_6),
        "hits6_p_bootstrap": hits_boot["p_value_bootstrap"],
        "hits6_p_ttest": float(hits_ttest.pvalue),
    }


def run_significance_suite(
    model_entries: list[dict[str, Any]],
    y_test: np.ndarray,
    n_bootstrap: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Chạy kiểm định thống kê cho toàn bộ danh sách mô hình và hiệu chỉnh Holm-Bonferroni."""
    records: list[dict[str, Any]] = []
    for entry in model_entries:
        record = test_model_vs_uniform_on_test(
            model_name=entry["model_name"],
            model_group=entry["model_group"],
            y_test=y_test,
            p_test=entry["p_test"],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        records.append(record)

    if not records:
        return records

    # Hiệu chỉnh đa kiểm định Holm-Bonferroni cho từng họ p-value
    wilcoxon_adj = holm_bonferroni_correction([r["ll_p_wilcoxon"] for r in records])
    ttest_adj = holm_bonferroni_correction([r["ll_p_ttest"] for r in records])
    boot_ll_adj = holm_bonferroni_correction([r["ll_p_bootstrap"] for r in records])
    hits_ttest_adj = holm_bonferroni_correction([r["hits6_p_ttest"] for r in records])
    hits_boot_adj = holm_bonferroni_correction([r["hits6_p_bootstrap"] for r in records])

    for idx, record in enumerate(records):
        record["ll_p_wilcoxon_holm"] = float(wilcoxon_adj[idx])
        record["ll_p_ttest_holm"] = float(ttest_adj[idx])
        record["ll_p_bootstrap_holm"] = float(boot_ll_adj[idx])
        record["hits6_p_ttest_holm"] = float(hits_ttest_adj[idx])
        record["hits6_p_bootstrap_holm"] = float(hits_boot_adj[idx])

        # Xác định mô hình có thực sự VƯỢT TRỘI (tốt hơn có ý nghĩa thống kê) so với Uniform không
        is_better_ll_sig = (
            record["ll_diff_vs_uniform"] < 0.0 and record["ll_p_wilcoxon_holm"] < alpha
        )
        is_worse_ll_sig = (
            record["ll_diff_vs_uniform"] > 0.0 and record["ll_p_wilcoxon_holm"] < alpha
        )
        is_better_hits_sig = (
            record["hits6_diff_vs_theory"] > 0.0 and record["hits6_p_ttest_holm"] < alpha
        )

        record["ll_significantly_better_than_uniform"] = bool(is_better_ll_sig)
        record["ll_significantly_worse_than_uniform"] = bool(is_worse_ll_sig)
        record["hits6_significantly_better_than_theory"] = bool(is_better_hits_sig)

    return records
