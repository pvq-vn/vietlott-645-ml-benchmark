"""Kiểm thử tự động cho module kiểm định ý nghĩa thống kê Giai đoạn 5."""

from __future__ import annotations

import numpy as np

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.evaluation.statistics import (
    holm_bonferroni_correction,
    paired_bootstrap_mean_diff,
    run_significance_suite,
)


def test_holm_bonferroni_exact_step_down() -> None:
    """Kiểm tra công thức hiệu chỉnh đa kiểm định Holm-Bonferroni bằng tay."""
    raw_p = [0.01, 0.04, 0.03, 0.005]
    # Thứ tự tăng dần: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
    adjusted = holm_bonferroni_correction(raw_p)
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02], atol=1e-12)


def test_paired_bootstrap_and_significance_suite_on_uniform() -> None:
    """Mô hình trả về đúng xác suất đều 6/45 phải cho hiệu số Log Loss = 0 và p = 1.0."""
    rng = np.random.default_rng(123)
    y_test = np.zeros((60, N_NUMBERS), dtype=np.int8)
    for idx in range(60):
        y_test[idx, rng.choice(N_NUMBERS, size=K_DRAWN, replace=False)] = 1

    uniform_probs = np.full((60, N_NUMBERS), UNIFORM_PROB, dtype=np.float64)
    suite = run_significance_suite(
        model_entries=[
            {"model_name": "Uniform Check", "model_group": "Baseline", "p_test": uniform_probs}
        ],
        y_test=y_test,
        n_bootstrap=500,
        alpha=0.05,
        seed=42,
    )
    assert len(suite) == 1
    res = suite[0]
    assert np.isclose(res["ll_diff_vs_uniform"], 0.0, atol=1e-12)
    assert res["ll_p_wilcoxon_holm"] == 1.0
    assert res["ll_significantly_better_than_uniform"] is False

    boot_res = paired_bootstrap_mean_diff(np.ones(40) * 0.05, n_bootstrap=500, seed=42)
    assert np.isclose(boot_res["mean_diff"], 0.05, atol=1e-12)
