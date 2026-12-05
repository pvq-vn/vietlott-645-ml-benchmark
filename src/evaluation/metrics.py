"""Evaluation metrics, tie-aware Top-6 selection, theoretical baselines, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import (
    K_DRAWN,
    N_NUMBERS,
    THEORETICAL_AVG_HITS_AT_6,
    THEORETICAL_HIT_RATE_GE_3,
    THEORETICAL_UNIFORM_LOG_LOSS,
    UNIFORM_PROB,
)

THEORETICAL_UNIFORM_BRIER: float = UNIFORM_PROB * (1.0 - UNIFORM_PROB)  # 26/225 ≈ 0.115556


def validate_inputs(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes, binary targets, and probability range [0, 1]."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.ndim != 2 or yp.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got y_true={yt.shape}, y_prob={yp.shape}")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_prob={yp.shape}")
    if yt.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected {N_NUMBERS} columns, got {yt.shape[1]}")
    if np.any(np.isnan(yp)) or np.any(np.isinf(yp)):
        raise ValueError("Predicted probabilities contain NaN or Inf.")
    if np.any((yp < -1e-9) | (yp > 1.0 + 1e-9)):
        raise ValueError(
            f"Predicted probabilities out of [0, 1]: min={yp.min():.6f}, max={yp.max():.6f}"
        )
    return yt, np.clip(yp, 0.0, 1.0)


def select_top_k(
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    seed: int = 42,
) -> np.ndarray:
    """Select Top-k indices per draw with reproducible random tie-breaking.

    When strict ordering exists at the Top-k boundary, ranking depends purely on y_prob.
    When exact ties occur (e.g., uniform predictions), ties are broken uniformly at random
    using a deterministic RNG so lower-numbered balls (1..6) are never artificially favored.
    """
    yp = np.asarray(y_prob, dtype=np.float64)
    n_draws, n_cols = yp.shape
    rng = np.random.default_rng(seed)
    top_indices = np.empty((n_draws, k), dtype=np.int64)

    for i in range(n_draws):
        row = yp[i]
        # Random tie-breaker as secondary sort key (lexsort uses last key as primary)
        tie_breaker = rng.random(n_cols)
        order = np.lexsort((tie_breaker, -row))
        top_indices[i] = order[:k]

    return top_indices


def compute_hits_per_draw(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    seed: int = 42,
) -> np.ndarray:
    """Compute exact number of matched balls in Top-k for each draw."""
    yt, yp = validate_inputs(y_true, y_prob)
    top_idx = select_top_k(yp, k=k, seed=seed)
    row_idx = np.arange(yt.shape[0])[:, None]
    hits = yt[row_idx, top_idx].sum(axis=1).astype(np.int64)
    return hits


def compute_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Compute mean element-wise Binary Cross-Entropy (Log Loss) over all N x 45 labels."""
    yt, yp = validate_inputs(y_true, y_prob)
    p = np.clip(yp, eps, 1.0 - eps)
    bce = -(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
    return float(np.mean(bce))


def compute_draw_log_losses(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Compute mean Binary Cross-Entropy per draw (vector of length N)."""
    yt, yp = validate_inputs(y_true, y_prob)
    p = np.clip(yp, eps, 1.0 - eps)
    bce = -(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
    return np.mean(bce, axis=1)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean element-wise Brier Score over all N x 45 labels."""
    yt, yp = validate_inputs(y_true, y_prob)
    return float(np.mean((yp - yt) ** 2))


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean of 1D draw-level values."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = K_DRAWN,
    hit_threshold: int = 3,
    eps: float = 1e-15,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute the full suite of evaluation metrics for a model's predicted probabilities."""
    yt, yp = validate_inputs(y_true, y_prob)
    n_draws = yt.shape[0]

    hits = compute_hits_per_draw(yt, yp, k=k, seed=seed)
    hit_ge_thresh = (hits >= hit_threshold).astype(np.float64)
    draw_ll = compute_draw_log_losses(yt, yp, eps=eps)

    avg_hits = float(hits.mean())
    hit_rate_ge_3 = float(hit_ge_thresh.mean())
    log_loss = float(draw_ll.mean())
    brier = compute_brier_score(yt, yp)

    hits_ci = bootstrap_ci(hits, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    hr3_ci = bootstrap_ci(hit_ge_thresh, n_bootstrap=n_bootstrap, ci=ci, seed=seed + 1)
    ll_ci = bootstrap_ci(draw_ll, n_bootstrap=n_bootstrap, ci=ci, seed=seed + 2)

    hit_counts = {str(h): int(np.sum(hits == h)) for h in range(k + 1)}

    return {
        "n_draws": int(n_draws),
        "avg_hits_at_6": avg_hits,
        "avg_hits_ci_95": [hits_ci[0], hits_ci[1]],
        "delta_hits_vs_theory": avg_hits - THEORETICAL_AVG_HITS_AT_6,
        "hit_rate_ge_3": hit_rate_ge_3,
        "hit_rate_ge_3_pct": hit_rate_ge_3 * 100.0,
        "hit_rate_ge_3_ci_95": [hr3_ci[0], hr3_ci[1]],
        "log_loss": log_loss,
        "log_loss_ci_95": [ll_ci[0], ll_ci[1]],
        "delta_log_loss_vs_uniform": log_loss - THEORETICAL_UNIFORM_LOG_LOSS,
        "brier_score": brier,
        "mean_prob_sum": float(yp.sum(axis=1).mean()),
        "prob_mean": float(yp.mean()),
        "prob_std": float(yp.std()),
        "prob_min": float(yp.min()),
        "prob_max": float(yp.max()),
        "hit_distribution": hit_counts,
    }


def theoretical_reference_metrics() -> dict[str, float]:
    """Return exact analytical metrics of Uniform Random guessing on Mega 6/45."""
    return {
        "avg_hits_at_6": THEORETICAL_AVG_HITS_AT_6,
        "hit_rate_ge_3": THEORETICAL_HIT_RATE_GE_3,
        "hit_rate_ge_3_pct": THEORETICAL_HIT_RATE_GE_3 * 100.0,
        "log_loss": THEORETICAL_UNIFORM_LOG_LOSS,
        "brier_score": THEORETICAL_UNIFORM_BRIER,
        "uniform_prob": UNIFORM_PROB,
    }
