"""Giai đoạn 4C (Phần 2): Ma trận điểm lịch sử nhân quả, Chọn Top-15, Tổ hợp C(15,3)=455 & Đối chứng Selection Bias.

Triển khai trọn vẹn các Bước 3, 4 và 5 của kế hoạch nghiên cứu Phase 4C:
1. Ma trận điểm lịch sử `H[s, m]` (chỉ dùng các kỳ quá khứ `s < t`) với 5 tiêu chí chấm điểm:
   - `top6_hits`, `top12_hits`, `neg_log_loss`, `neg_brier`, và `exp_decay` (suy giảm theo thời gian).
   - Hỗ trợ đa dạng cửa sổ nhìn lùi `L_eval in {10, 20, 30, 50, Expanding}`.
2. Ma trận đa dạng cặp `105 x 105` (Jaccard overlap trên Top-12 quá khứ `< t`) và 3 chế độ chọn Top-15:
   - `pure_score`: chọn 15 mô hình điểm lịch sử cao nhất.
   - `diversity_mmr`: chọn tham lam có phạt tương đồng Jaccard.
   - `cross_family_quota`: cân bằng đúng 5 XGBoost + 5 LightGBM + 5 CatBoost.
3. Tổ hợp `C(15, 3) = 455` bộ ba với cơ chế bỏ phiếu Top-12 -> chốt đúng 6 số cuối:
   - Ưu tiên tuyệt đối tầng `3/3 phiếu -> 2/3 phiếu -> 1/3 phiếu -> 0/3 phiếu`.
   - 5 cơ chế phá đồng hạng: `mean_probs`, `weighted_probs`, `borda_rank`, `weighted_borda_rank`,
     và `historical_ball_matrix`.
4. Đánh giá theo đúng 3 góc nhìn bắt buộc:
   - (1) True Causal Walk-Forward (chỉ dùng `< t` để chọn Top-15 và bộ ba, rồi chấm kỳ `t`).
   - (2) Phân phối toàn bộ 455 tổ hợp (mean, median, std, p90, p95, max trên 100 / 50 / 30 kỳ).
   - (3) Thí nghiệm đối chứng Selection Bias trên dữ liệu nhiễu thuần (Monte Carlo 105 model ngẫu nhiên)
     để giải mã định lượng nguồn gốc các mức 16%–20%+.
5. Kiểm chứng 3 lớp (Cluster Bootstrap 95% CI + Holm-Bonferroni, tách đôi 50/50 chống Data Snooping,
   và đồng bộ 4 độ đo Hit Precision / Avg Hits@6 / Top-12 Recall / Log Loss).
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from scipy import stats

from src.config import K_DRAWN, N_NUMBERS, UNIFORM_PROB
from src.evaluation.metrics import compute_draw_log_losses
from src.evaluation.statistics import holm_bonferroni_correction

# Hằng số 455 tổ hợp chập 3 của 15 phần tử (chỉ số 0..14)
TRIPLETS_C15_3: np.ndarray = np.asarray(list(itertools.combinations(range(15), 3)), dtype=np.int32)
UNIFORM_TOP6_PRECISION_PCT: float = UNIFORM_PROB * 100.0  # 13.3333%
UNIFORM_TOP12_RECALL_PCT: float = (12.0 / float(N_NUMBERS)) * 100.0  # 26.6667%


def top12_picks_to_masks_and_borda(top12_picks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chuyển mảng `top12_picks` (T, M, 12) (1-indexed, xếp từ hạng 1..12) thành mặt nạ và điểm Borda.

    - `top12_masks[s, m, b] = 1.0` nếu bóng `b + 1` nằm trong Top-12 của mô hình `m` tại kỳ `s`.
    - `borda_points[s, m, b] = 12` cho hạng 1, `11` cho hạng 2, ..., `1` cho hạng 12, và `0` ngoài Top-12.
    """
    picks = np.asarray(top12_picks, dtype=np.int64)
    n_draws, n_models, k_top = picks.shape
    masks = np.zeros((n_draws, n_models, N_NUMBERS), dtype=np.float32)
    borda = np.zeros((n_draws, n_models, N_NUMBERS), dtype=np.float32)

    draw_grid = np.arange(n_draws)[:, None, None]
    model_grid = np.arange(n_models)[None, :, None]
    ball_indices = picks - 1
    rank_weights = np.arange(k_top, 0, -1, dtype=np.float32)[None, None, :]

    masks[draw_grid, model_grid, ball_indices] = 1.0
    borda[draw_grid, model_grid, ball_indices] = rank_weights
    return masks, borda


def compute_historical_score_matrix(
    probs: np.ndarray,
    top12_picks: np.ndarray,
    top6_picks: np.ndarray,
    y_true: np.ndarray,
    criterion: str = "top12_hits",
) -> np.ndarray:
    """Tính ma trận điểm từng kỳ `H` kích thước `(T, M)` cho toàn bộ `M` mô hình.

    Mọi tiêu chí đều quy ước: **điểm càng cao càng tốt**.
    - `top6_hits`: số bóng trúng trong Top-6 tại kỳ `s` (0..6).
    - `top12_hits`: số bóng trúng trong Top-12 tại kỳ `s` (0..6).
    - `neg_log_loss`: âm Log Loss (Binary Cross-Entropy) trung bình 45 bóng tại kỳ `s`.
    - `neg_brier`: âm Brier Score trung bình 45 bóng tại kỳ `s`.
    """
    n_draws, n_models, _ = probs.shape
    y_bin = (np.asarray(y_true, dtype=np.int8) > 0).astype(np.float64)

    if criterion == "top6_hits":
        picks = np.asarray(top6_picks, dtype=np.int64) - 1
        draw_grid = np.arange(n_draws)[:, None, None]
        hits = y_bin[draw_grid, picks].sum(axis=2)
        return hits.astype(np.float64)

    if criterion == "top12_hits":
        picks = np.asarray(top12_picks, dtype=np.int64) - 1
        draw_grid = np.arange(n_draws)[:, None, None]
        hits = y_bin[draw_grid, picks].sum(axis=2)
        return hits.astype(np.float64)

    if criterion == "neg_log_loss":
        safe_p = np.clip(probs.astype(np.float64), 1e-12, 1.0 - 1e-12)
        y_exp = y_bin[:, None, :]
        bce = -(y_exp * np.log(safe_p) + (1.0 - y_exp) * np.log(1.0 - safe_p))
        return -bce.mean(axis=2)

    if criterion == "neg_brier":
        p_f64 = probs.astype(np.float64)
        y_exp = y_bin[:, None, :]
        brier = (p_f64 - y_exp) ** 2
        return -brier.mean(axis=2)

    raise ValueError(f"Unsupported historical scoring criterion: {criterion}")


def compute_causal_model_scores(
    score_matrix: np.ndarray,
    current_draw_pos: int,
    eval_lookback: int | None = 30,
    exp_decay: float = 1.0,
) -> np.ndarray:
    """Tổng hợp điểm lịch sử của `M` mô hình TẠI KỲ `t` CHỈ từ các kỳ quá khứ `s < t`.

    Chống rò rỉ dữ liệu tuyệt đối: chỉ cắt lát `score_matrix[start_s : current_draw_pos]`.
    """
    if current_draw_pos <= 0:
        raise ValueError(f"Need at least 1 past draw before current_draw_pos, got {current_draw_pos}")

    if eval_lookback is None:
        start_s = 0
    else:
        start_s = max(0, current_draw_pos - int(eval_lookback))

    past_slice = score_matrix[start_s:current_draw_pos]  # kích thước (L, M), hoàn toàn < t
    n_past = past_slice.shape[0]

    if abs(float(exp_decay) - 1.0) < 1e-12:
        return past_slice.mean(axis=0)

    # Trọng số suy giảm hàm mũ: kỳ gần nhất (t - 1) trọng số 1.0, lùi dần theo decay^k
    ages = np.arange(n_past - 1, -1, -1, dtype=np.float64)
    weights = (float(exp_decay) ** ages)
    weights = weights / float(weights.sum())
    return weights @ past_slice


def compute_causal_jaccard_matrix(
    top12_masks: np.ndarray,
    current_draw_pos: int,
    eval_lookback: int | None = 30,
) -> np.ndarray:
    """Tính ma trận tương đồng Jaccard `(M, M)` giữa các mô hình CHỈ trên các kỳ quá khứ `s < t`.

    Giá trị `J[i, j]` gần 1.0 nghĩa là hai mô hình `i` và `j` thường xuyên chọn trùng Top-12;
    giá trị thấp nghĩa là hai mô hình đa dạng nhau (giảm rủi ro lỗi cộng hưởng).
    """
    start_s = 0 if eval_lookback is None else max(0, current_draw_pos - int(eval_lookback))
    past_masks = top12_masks[start_s:current_draw_pos]  # (L, M, 45)
    n_past, n_models, _ = past_masks.shape

    # Đổi sang (M, L * 45) để nhân ma trận tính nhanh số phần tử giao nhau trên toàn cửa sổ
    flat = np.transpose(past_masks, (1, 0, 2)).reshape(n_models, n_past * N_NUMBERS).astype(np.float32)
    inter = flat @ flat.T
    totals = flat.sum(axis=1)
    union = totals[:, None] + totals[None, :] - inter
    jaccard = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    return np.clip(jaccard.astype(np.float64), 0.0, 1.0)


def select_top15_models_causally(
    causal_scores: np.ndarray,
    model_families: Sequence[str],
    jaccard_matrix: np.ndarray | None = None,
    selection_mode: str = "pure_score",
    diversity_lambda: float = 0.5,
    top_n: int = 15,
) -> np.ndarray:
    """Chọn ra `top_n` (mặc định 15) chỉ số mô hình tốt nhất một cách hoàn toàn tất định.

    Các chế độ chọn Top-15:
    - `pure_score`: lấy 15 mô hình có điểm lịch sử cao nhất.
    - `diversity_mmr`: chọn tham lam theo chuẩn hóa điểm z-score trừ phạt tương đồng Jaccard
      (`z_score(m) - diversity_lambda * max_jaccard(m, selected)`).
    - `cross_family_quota`: lấy đều 5 mô hình tốt nhất của mỗi họ (5 XGBoost + 5 LightGBM + 5 CatBoost).
    """
    scores = np.asarray(causal_scores, dtype=np.float64)
    n_models = len(scores)
    if top_n > n_models:
        raise ValueError(f"top_n ({top_n}) > n_models ({n_models})")

    # Phá đồng hạng tất định theo chỉ số mô hình nhỏ hơn
    full_order = np.lexsort((np.arange(n_models), -scores))

    if selection_mode == "pure_score":
        return full_order[:top_n].astype(np.int32)

    if selection_mode == "cross_family_quota":
        families_arr = np.asarray(model_families)
        unique_families = list(dict.fromkeys(str(f) for f in families_arr))
        per_family = top_n // len(unique_families)
        selected: list[int] = []
        for fam in unique_families:
            fam_indices = [int(idx) for idx in full_order if str(families_arr[idx]) == fam]
            selected.extend(fam_indices[:per_family])
        # Nếu chia có dư, lấp thêm từ danh sách tổng còn lại
        for idx in full_order:
            if len(selected) >= top_n:
                break
            if int(idx) not in selected:
                selected.append(int(idx))
        # Sắp xếp lại danh sách 15 mô hình giảm dần theo điểm lịch sử
        selected.sort(key=lambda idx: (-scores[idx], idx))
        return np.asarray(selected[:top_n], dtype=np.int32)

    if selection_mode == "diversity_mmr":
        if jaccard_matrix is None:
            raise ValueError("jaccard_matrix is required for selection_mode='diversity_mmr'.")
        score_std = float(np.std(scores))
        z_scores = (scores - float(np.mean(scores))) / score_std if score_std > 1e-12 else np.zeros_like(scores)

        selected_list: list[int] = [int(full_order[0])]
        remaining = set(range(n_models))
        remaining.remove(selected_list[0])

        while len(selected_list) < top_n:
            best_candidate = -1
            best_obj = -1e18
            for cand in sorted(remaining):
                max_sim = max(float(jaccard_matrix[cand, chosen]) for chosen in selected_list)
                obj_val = float(z_scores[cand]) - float(diversity_lambda) * max_sim
                if obj_val > best_obj + 1e-15:
                    best_obj = obj_val
                    best_candidate = cand
            selected_list.append(best_candidate)
            remaining.remove(best_candidate)

        return np.asarray(selected_list, dtype=np.int32)

    raise ValueError(f"Unsupported selection_mode: {selection_mode}")


def vote_single_triplet_top12_to_top6(
    triplet_top12_masks: np.ndarray,
    triplet_probs: np.ndarray,
    triplet_borda: np.ndarray,
    triplet_weights: np.ndarray | None = None,
    causal_ball_freq: np.ndarray | None = None,
    tie_break_mode: str = "mean_probs",
    k_final: int = K_DRAWN,
) -> np.ndarray:
    """Cơ chế bỏ phiếu tường minh cho 1 bộ ba `(3, 45)` từ Top-12 -> chốt đúng 6 số cuối (0-indexed).

    Quy tắc chọn tầng ưu tiên tuyệt đối:
    - Tầng 1: Toàn bộ bóng có 3/3 phiếu (nếu > 6 bóng, lấy 6 bóng có điểm phá đồng hạng cao nhất).
    - Tầng 2: Nếu chưa đủ 6 bóng, bổ sung từ nhóm 2/3 phiếu theo điểm phá đồng hạng giảm dần.
    - Tầng 3: Nếu vẫn chưa đủ, bổ sung tiếp từ nhóm 1/3 phiếu (và cuối cùng 0/3 phiếu nếu cần).
    """
    votes = np.asarray(triplet_top12_masks, dtype=np.int32).sum(axis=0)  # (45,) trong {0, 1, 2, 3}
    probs = np.asarray(triplet_probs, dtype=np.float64)
    borda = np.asarray(triplet_borda, dtype=np.float64)

    if triplet_weights is None:
        w = np.full(3, 1.0 / 3.0, dtype=np.float64)
    else:
        w_raw = np.asarray(triplet_weights, dtype=np.float64)
        w = w_raw / float(w_raw.sum()) if float(w_raw.sum()) > 1e-12 else np.full(3, 1.0 / 3.0)

    if tie_break_mode == "mean_probs":
        tb_score = probs.mean(axis=0)
    elif tie_break_mode == "weighted_probs":
        tb_score = (w[:, None] * probs).sum(axis=0)
    elif tie_break_mode == "borda_rank":
        tb_score = borda.sum(axis=0) / 36.0
    elif tie_break_mode == "weighted_borda_rank":
        tb_score = (w[:, None] * borda).sum(axis=0) / 12.0
    elif tie_break_mode == "historical_ball_matrix":
        if causal_ball_freq is None:
            raise ValueError("causal_ball_freq is required for tie_break_mode='historical_ball_matrix'.")
        tb_score = 0.5 * probs.mean(axis=0) + 0.5 * np.asarray(causal_ball_freq, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported tie_break_mode: {tie_break_mode}")

    chosen: list[int] = []
    for vote_tier in (3, 2, 1, 0):
        tier_balls = [b for b in range(N_NUMBERS) if int(votes[b]) == vote_tier]
        # Sắp xếp giảm dần theo điểm phá đồng hạng, nếu vẫn bằng nhau ưu tiên số bóng nhỏ hơn
        tier_balls.sort(key=lambda b: (-float(tb_score[b]), b))
        for ball_idx in tier_balls:
            chosen.append(ball_idx)
            if len(chosen) == k_final:
                return np.asarray(chosen, dtype=np.int32)

    return np.asarray(chosen[:k_final], dtype=np.int32)


def _normalize_positive_weights(raw_scores: np.ndarray) -> np.ndarray:
    """Chuyển vector điểm lịch sử (có thể âm như neg_log_loss) thành trọng số dương tổng bằng 1."""
    s = np.asarray(raw_scores, dtype=np.float64)
    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if s_max - s_min < 1e-12:
        return np.full(len(s), 1.0 / float(len(s)), dtype=np.float64)
    # Dịch về [0.2, 1.2] để mô hình kém nhất trong Top-15 vẫn có trọng số dương ổn định
    shifted = 0.2 + (s - s_min) / (s_max - s_min)
    return shifted / float(shifted.sum())


def vote_all_455_triplets_vectorized(
    top15_masks: np.ndarray,
    top15_probs: np.ndarray,
    top15_borda: np.ndarray,
    top15_weights: np.ndarray | None = None,
    causal_ball_freq: np.ndarray | None = None,
    tie_break_mode: str = "mean_probs",
    k_final: int = K_DRAWN,
) -> tuple[np.ndarray, np.ndarray]:
    """Bỏ phiếu đồng thời toàn bộ 455 tổ hợp C(15,3) ở một kỳ quay (tốc độ < 0.3 ms/kỳ).

    Trả về:
    - `selected_masks`: mảng bool `(455, 45)` đánh dấu đúng `k_final=6` bóng được chọn cho mỗi bộ ba.
    - `triplet_mean_probs`: mảng float64 `(455, 45)` là xác suất trung bình 3 mô hình (phục vụ chấm Log Loss).
    """
    # Trích 455 tổ hợp: kích thước (455, 3, 45)
    t_masks = top15_masks[TRIPLETS_C15_3]
    t_probs = top15_probs[TRIPLETS_C15_3].astype(np.float64)
    t_borda = top15_borda[TRIPLETS_C15_3].astype(np.float64)

    votes = t_masks.sum(axis=1).astype(np.float64)  # (455, 45), giá trị trong {0, 1, 2, 3}
    mean_probs = t_probs.mean(axis=1)  # (455, 45)

    if top15_weights is None:
        w15 = np.full(15, 1.0 / 15.0, dtype=np.float64)
    else:
        w15 = np.asarray(top15_weights, dtype=np.float64)

    w_trip = w15[TRIPLETS_C15_3]  # (455, 3)
    w_trip_norm = w_trip / np.maximum(w_trip.sum(axis=1, keepdims=True), 1e-12)

    if tie_break_mode == "mean_probs":
        tb_score = mean_probs
    elif tie_break_mode == "weighted_probs":
        tb_score = (w_trip_norm[:, :, None] * t_probs).sum(axis=1)
    elif tie_break_mode == "borda_rank":
        tb_score = t_borda.sum(axis=1) / 36.0
    elif tie_break_mode == "weighted_borda_rank":
        tb_score = (w_trip_norm[:, :, None] * t_borda).sum(axis=1) / 12.0
    elif tie_break_mode == "historical_ball_matrix":
        if causal_ball_freq is None:
            raise ValueError("causal_ball_freq is required for tie_break_mode='historical_ball_matrix'.")
        tb_score = 0.5 * mean_probs + 0.5 * np.asarray(causal_ball_freq, dtype=np.float64)[None, :]
    else:
        raise ValueError(f"Unsupported tie_break_mode: {tie_break_mode}")

    # Xếp hạng chặt: tầng phiếu bầu (nhân 10.0) > điểm phá đồng hạng (thuộc [0, 1]) > chỉ số bóng nhỏ hơn
    ball_tie = -1e-9 * np.arange(N_NUMBERS, dtype=np.float64)[None, :]
    priority = votes * 10.0 + tb_score + ball_tie

    # Lấy đúng k_final=6 chỉ số cao nhất cho mỗi hàng trong 455 tổ hợp
    top_idx = np.argpartition(-priority, k_final, axis=1)[:, :k_final]
    selected_masks = np.zeros((len(TRIPLETS_C15_3), N_NUMBERS), dtype=bool)
    row_grid = np.arange(len(TRIPLETS_C15_3))[:, None]
    selected_masks[row_grid, top_idx] = True

    return selected_masks, mean_probs


def compute_causal_ball_frequency_vector(y_history_before_t: np.ndarray, alpha: float = 5.0) -> np.ndarray:
    """Tính tần suất làm mượt Dirichlet của 45 quả bóng CHỈ từ lịch sử quá khứ trước kỳ `t`."""
    n_hist = float(len(y_history_before_t))
    counts = np.asarray(y_history_before_t, dtype=np.float64).sum(axis=0)
    return (counts + alpha) / (n_hist + 7.5 * alpha)


def evaluate_strategy_3_layers(
    strategy_name: str,
    group_name: str,
    selected_mask: np.ndarray,
    y_true: np.ndarray,
    predicted_probs: np.ndarray | None = None,
    top12_union_mask: np.ndarray | None = None,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Đánh giá đầy đủ 1 chiến lược theo cả Hit Precision, Avg Hits@6, Top-12 Recall, Log Loss & 95% CI."""
    mask_bool = np.asarray(selected_mask, dtype=bool)
    true_bool = np.asarray(y_true, dtype=np.int8) > 0
    n_draws = mask_bool.shape[0]

    preds_per_draw = mask_bool.sum(axis=1).astype(np.int64)
    hits_per_draw = (mask_bool & true_bool).sum(axis=1).astype(np.int64)
    total_preds = int(preds_per_draw.sum())
    total_hits = int(hits_per_draw.sum())

    hit_precision = float(total_hits / total_preds) if total_preds > 0 else float("nan")
    avg_hits_per_draw = float(hits_per_draw.mean())
    hit_rate_ge_3_pct = float((hits_per_draw >= 3).mean() * 100.0)

    # Top-12 Recall: tỷ lệ trong 6 số thật có mặt trong tập Top-12 ứng viên (mốc ngẫu nhiên = 26.67%)
    if top12_union_mask is not None:
        top12_hits = (np.asarray(top12_union_mask, dtype=bool) & true_bool).sum(axis=1)
        top12_recall_pct = float((top12_hits.sum() / float(n_draws * K_DRAWN)) * 100.0)
    elif predicted_probs is not None:
        # Tính Top-12 trực tiếp từ xác suất tổ hợp
        top12_idx = np.argpartition(-predicted_probs, 12, axis=1)[:, :12]
        t12_mask = np.zeros_like(true_bool, dtype=bool)
        t12_mask[np.arange(n_draws)[:, None], top12_idx] = True
        top12_recall_pct = float(((t12_mask & true_bool).sum() / float(n_draws * K_DRAWN)) * 100.0)
    else:
        top12_recall_pct = float("nan")

    # Log Loss (nếu chiến lược có vector xác suất liên tục đi kèm)
    if predicted_probs is not None:
        log_loss_val = float(compute_draw_log_losses(true_bool.astype(np.int8), predicted_probs).mean())
    else:
        log_loss_val = float("nan")

    # Kiểm định nhị thức hai phía + Cluster Bootstrap 95% CI theo cụm kỳ quay
    if total_preds > 0:
        p_binom = float(stats.binomtest(total_hits, total_preds, p=UNIFORM_PROB, alternative="two-sided").pvalue)
        rng = np.random.default_rng(seed)
        resample_idx = rng.integers(0, n_draws, size=(n_bootstrap, n_draws))
        boot_hits = hits_per_draw[resample_idx].sum(axis=1)
        boot_preds = preds_per_draw[resample_idx].sum(axis=1)
        boot_prec = boot_hits / np.maximum(boot_preds, 1)

        ci_low, ci_high = np.quantile(boot_prec, [0.025, 0.975])
        obs_diff = hit_precision - UNIFORM_PROB
        centered = boot_prec - hit_precision
        p_boot = float((int(np.sum(np.abs(centered) >= abs(obs_diff) - 1e-15)) + 1) / (n_bootstrap + 1))
    else:
        p_binom = 1.0
        p_boot = 1.0
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "strategy_name": strategy_name,
        "group": group_name,
        "n_draws": int(n_draws),
        "total_hits": total_hits,
        "total_predictions": total_preds,
        "hit_precision_pct": hit_precision * 100.0,
        "delta_vs_uniform_pct": (hit_precision - UNIFORM_PROB) * 100.0,
        "ci_low_pct": float(ci_low * 100.0),
        "ci_high_pct": float(ci_high * 100.0),
        "avg_hits_at_6": avg_hits_per_draw,
        "hit_rate_ge_3_pct": hit_rate_ge_3_pct,
        "top12_recall_pct": top12_recall_pct,
        "log_loss": log_loss_val,
        "p_value_binom": p_binom,
        "p_value_bootstrap": p_boot,
    }


def run_causal_c15_3_pipeline(
    pool_data: dict[str, Any],
    y_all_full: np.ndarray,
    scoring_criterion: str = "top12_hits",
    eval_lookback: int | None = 30,
    exp_decay: float = 1.0,
    top15_mode: str = "pure_score",
    diversity_lambda: float = 0.5,
    tie_break_mode: str = "mean_probs",
    triplet_eval_lookback: int | None = 30,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline NHÂN QUẢ (0% leakage) `105 -> Top-15 -> 455 tổ hợp -> Top-6` trên 100 kỳ đánh giá.

    Tại mỗi kỳ `t` thuộc 100 kỳ đánh giá (`eval_offset .. total_wf_draws - 1`):
      1. CHỈ dùng các kỳ `< t` trong bộ nhớ đệm để tính điểm lịch sử của 105 mô hình và ma trận Jaccard.
      2. Chọn Top-15 mô hình một cách nhân quả.
      3. Đánh giá cả 455 bộ ba của Top-15 đó CHỈ trên các kỳ quá khứ `[t - L_trip .. t - 1]`.
      4. Khóa cứng các bộ ba/ensemble đại diện (Top-1, Top-5, Top-20, All-455, Best Cross-Family,
         Best Diverse Triplet) và dự đoán cho kỳ `t` chưa từng nhìn thấy!
    """
    probs = pool_data["probs"]  # (T_wf, 105, 45)
    top12_picks = pool_data["top12_picks"]
    top6_picks = pool_data["top6_picks"]
    y_wf = pool_data["y_true"]
    model_families = [str(f) for f in pool_data["model_families"]]
    model_windows = [int(w) for w in pool_data["model_windows"]]
    start_draw_index = int(pool_data["start_draw_index"])
    eval_offset = int(pool_data["n_warmup_draws"])
    n_eval = int(pool_data["n_eval_draws"])

    top12_masks, top12_borda = top12_picks_to_masks_and_borda(top12_picks)
    score_matrix = compute_historical_score_matrix(
        probs=probs,
        top12_picks=top12_picks,
        top6_picks=top6_picks,
        y_true=y_wf,
        criterion=scoring_criterion,
    )

    # Tiền tính tần suất bóng nhân quả từ lịch sử gốc trước từng kỳ trong đoạn cache
    total_wf = probs.shape[0]
    causal_ball_freqs = np.empty((total_wf, N_NUMBERS), dtype=np.float64)
    for wf_pos in range(total_wf):
        global_idx = start_draw_index + wf_pos
        causal_ball_freqs[wf_pos] = compute_causal_ball_frequency_vector(y_all_full[:global_idx], alpha=5.0)

    strategy_keys = [
        "causal_top1_triplet",
        "causal_top5_triplets",
        "causal_top20_triplets",
        "causal_all455_triplets",
        "causal_best_cross_family_triplet",
        "causal_best_diverse_triplet",
        "causal_top1_single_model",
        "causal_top15_mean_probs",
    ]
    selected_masks: dict[str, np.ndarray] = {
        key: np.zeros((n_eval, N_NUMBERS), dtype=bool) for key in strategy_keys
    }
    pred_probs: dict[str, np.ndarray] = {
        key: np.zeros((n_eval, N_NUMBERS), dtype=np.float64) for key in strategy_keys
    }

    # Theo dõi phân bố họ mô hình, dải cửa sổ (1–20 vs 21–60) và độ trùng Jaccard trong Top-15 nhân quả qua 100 kỳ
    family_counts_in_top15: dict[str, int] = {fam: 0 for fam in dict.fromkeys(model_families)}
    band_counts_in_top15: dict[str, int] = {"1-20": 0, "21-60": 0}
    mean_top15_jaccard_list: list[float] = []
    top15_history_indices = np.empty((n_eval, 15), dtype=np.int32)
    selected_triplet_global_models = np.empty((n_eval, 3), dtype=np.int32)

    for step_idx in range(n_eval):
        t_pos = eval_offset + step_idx

        # 1. Chấm điểm 105 mô hình & ma trận Jaccard CHỈ trên quá khứ < t_pos
        causal_scores = compute_causal_model_scores(
            score_matrix=score_matrix,
            current_draw_pos=t_pos,
            eval_lookback=eval_lookback,
            exp_decay=exp_decay,
        )
        jaccard_105 = compute_causal_jaccard_matrix(
            top12_masks=top12_masks,
            current_draw_pos=t_pos,
            eval_lookback=eval_lookback,
        )

        # 2. Chọn Top-15 nhân quả
        top15_idx = select_top15_models_causally(
            causal_scores=causal_scores,
            model_families=model_families,
            jaccard_matrix=jaccard_105,
            selection_mode=top15_mode,
            diversity_lambda=diversity_lambda,
            top_n=15,
        )
        top15_history_indices[step_idx] = top15_idx
        for m_idx in top15_idx:
            family_counts_in_top15[model_families[int(m_idx)]] += 1
            if model_windows[int(m_idx)] <= 20:
                band_counts_in_top15["1-20"] += 1
            else:
                band_counts_in_top15["21-60"] += 1

        j15_sub = jaccard_105[np.ix_(top15_idx, top15_idx)]
        upper_tri = j15_sub[np.triu_indices(15, k=1)]
        mean_top15_jaccard_list.append(float(np.mean(upper_tri)))

        top15_weights = _normalize_positive_weights(causal_scores[top15_idx])
        top15_fams = [model_families[int(m_idx)] for m_idx in top15_idx]

        # 3. Đánh giá 455 bộ ba của Top-15 CHỈ trên quá khứ [past_start .. t_pos - 1]
        trip_lb = eval_lookback if triplet_eval_lookback is None else int(triplet_eval_lookback)
        past_start = 0 if trip_lb is None else max(0, t_pos - trip_lb)
        n_past_trip = t_pos - past_start
        triplet_past_hits = np.zeros(len(TRIPLETS_C15_3), dtype=np.float64)

        for past_s in range(past_start, t_pos):
            past_masks_455, _ = vote_all_455_triplets_vectorized(
                top15_masks=top12_masks[past_s, top15_idx],
                top15_probs=probs[past_s, top15_idx],
                top15_borda=top12_borda[past_s, top15_idx],
                top15_weights=top15_weights,
                causal_ball_freq=causal_ball_freqs[past_s],
                tie_break_mode=tie_break_mode,
                k_final=K_DRAWN,
            )
            y_past_bool = y_wf[past_s] > 0
            hits_455 = (past_masks_455 & y_past_bool[None, :]).sum(axis=1)
            weight_s = (float(exp_decay) ** (t_pos - 1 - past_s)) if abs(exp_decay - 1.0) > 1e-12 else 1.0
            triplet_past_hits += weight_s * hits_455

        # Sắp xếp 455 bộ ba theo điểm lịch sử giảm dần (phá đồng hạng tất định theo chỉ số bộ ba)
        triplet_order = np.lexsort((np.arange(len(TRIPLETS_C15_3)), -triplet_past_hits))

        # 4. Bỏ phiếu 455 bộ ba trên kỳ mục tiêu t_pos (CHƯA BAO GIỜ NHÌN NHÃN y_wf[t_pos])
        target_masks_455, target_probs_455 = vote_all_455_triplets_vectorized(
            top15_masks=top12_masks[t_pos, top15_idx],
            top15_probs=probs[t_pos, top15_idx],
            top15_borda=top12_borda[t_pos, top15_idx],
            top15_weights=top15_weights,
            causal_ball_freq=causal_ball_freqs[t_pos],
            tie_break_mode=tie_break_mode,
            k_final=K_DRAWN,
        )

        # (a) Top-1 bộ ba dẫn đầu nhân quả
        best_trip_idx = int(triplet_order[0])
        selected_masks["causal_top1_triplet"][step_idx] = target_masks_455[best_trip_idx]
        pred_probs["causal_top1_triplet"][step_idx] = target_probs_455[best_trip_idx]
        selected_triplet_global_models[step_idx] = top15_idx[TRIPLETS_C15_3[best_trip_idx]]

        # (b) Ensemble Top-5, Top-20, All-455 bộ ba (đếm phiếu xuất hiện trong Top-6 của các bộ ba -> chốt Top-6)
        for key_name, k_trips in (
            ("causal_top5_triplets", 5),
            ("causal_top20_triplets", 20),
            ("causal_all455_triplets", len(TRIPLETS_C15_3)),
        ):
            chosen_trips = triplet_order[:k_trips]
            ball_votes = target_masks_455[chosen_trips].sum(axis=0).astype(np.float64)
            ball_prob = target_probs_455[chosen_trips].mean(axis=0)
            score_vec = ball_votes * 10.0 + ball_prob - 1e-9 * np.arange(N_NUMBERS)
            pick6 = np.argpartition(-score_vec, K_DRAWN)[:K_DRAWN]
            selected_masks[key_name][step_idx, pick6] = True
            pred_probs[key_name][step_idx] = ball_prob

        # (c) Cải tiến 1: Bộ ba bắt buộc Cross-Family (đúng 1 XGBoost + 1 LightGBM + 1 CatBoost)
        cross_trip_idx = best_trip_idx
        for cand_idx in triplet_order:
            i0, i1, i2 = TRIPLETS_C15_3[int(cand_idx)]
            if len({top15_fams[i0], top15_fams[i1], top15_fams[i2]}) == 3:
                cross_trip_idx = int(cand_idx)
                break
        selected_masks["causal_best_cross_family_triplet"][step_idx] = target_masks_455[cross_trip_idx]
        pred_probs["causal_best_cross_family_triplet"][step_idx] = target_probs_455[cross_trip_idx]

        # (d) Cải tiến 2: Bộ ba tối ưu cân bằng điểm lịch sử - phạt tương đồng Jaccard giữa 3 mô hình
        j15 = jaccard_105[np.ix_(top15_idx, top15_idx)]
        i0_arr, i1_arr, i2_arr = TRIPLETS_C15_3[:, 0], TRIPLETS_C15_3[:, 1], TRIPLETS_C15_3[:, 2]
        mean_j_455 = (j15[i0_arr, i1_arr] + j15[i0_arr, i2_arr] + j15[i1_arr, i2_arr]) / 3.0
        hit_std = float(np.std(triplet_past_hits))
        z_hits = (triplet_past_hits - float(np.mean(triplet_past_hits))) / hit_std if hit_std > 1e-12 else np.zeros_like(triplet_past_hits)
        diverse_obj = z_hits - 0.5 * mean_j_455
        best_div_idx = int(np.lexsort((np.arange(len(TRIPLETS_C15_3)), -diverse_obj))[0])
        selected_masks["causal_best_diverse_triplet"][step_idx] = target_masks_455[best_div_idx]
        pred_probs["causal_best_diverse_triplet"][step_idx] = target_probs_455[best_div_idx]

        # (e) Đối chứng: 1 mô hình đơn lẻ dẫn đầu Top-15 và trung bình xác suất toàn bộ Top-15
        top1_model_idx = int(top15_idx[0])
        top1_p = probs[t_pos, top1_model_idx].astype(np.float64)
        top1_pick6 = np.argpartition(-(top1_p - 1e-9 * np.arange(N_NUMBERS)), K_DRAWN)[:K_DRAWN]
        selected_masks["causal_top1_single_model"][step_idx, top1_pick6] = True
        pred_probs["causal_top1_single_model"][step_idx] = top1_p

        top15_mean_p = probs[t_pos, top15_idx].astype(np.float64).mean(axis=0)
        top15_pick6 = np.argpartition(-(top15_mean_p - 1e-9 * np.arange(N_NUMBERS)), K_DRAWN)[:K_DRAWN]
        selected_masks["causal_top15_mean_probs"][step_idx, top15_pick6] = True
        pred_probs["causal_top15_mean_probs"][step_idx] = top15_mean_p

    return {
        "selected_masks": selected_masks,
        "pred_probs": pred_probs,
        "y_eval": y_wf[eval_offset : eval_offset + n_eval],
        "family_counts_in_top15": family_counts_in_top15,
        "band_counts_in_top15": band_counts_in_top15,
        "mean_top15_jaccard": float(np.mean(mean_top15_jaccard_list)),
        "top15_history_indices": top15_history_indices,
        "selected_triplet_global_models": selected_triplet_global_models,
    }


def evaluate_all_455_triplets_distribution(
    pool_data: dict[str, Any],
    y_all_full: np.ndarray,
    scoring_criterion: str = "top12_hits",
    eval_lookback: int | None = 60,
    top15_mode: str = "pure_score",
    tie_break_mode: str = "mean_probs",
    in_sample_top15: bool = False,
) -> dict[str, Any]:
    """Đánh giá phân phối toàn bộ 455 tổ hợp C(15,3) trên các lát cắt 100 / 50 / 30 kỳ cuối.

    - Khi `in_sample_top15=False` (chuẩn nhân quả): chọn Top-15 hoàn toàn trên 60 kỳ warm-up
      (`#01442..#01501`) trước kỳ `#01502`, rồi tính phân phối 455 tổ hợp trên 100 / 50 / 30 kỳ cuối.
    - Khi `in_sample_top15=True` (chẩn đoán Selection Bias): chọn Top-15 trực tiếp trên chính 100 kỳ
      đánh giá để đo mức độ phình đại giả tạo khi vi phạm tách tập.
    """
    probs = pool_data["probs"]
    top12_picks = pool_data["top12_picks"]
    top6_picks = pool_data["top6_picks"]
    y_wf = pool_data["y_true"]
    model_families = [str(f) for f in pool_data["model_families"]]
    model_windows = [int(w) for w in pool_data["model_windows"]]
    start_draw_index = int(pool_data["start_draw_index"])
    eval_offset = int(pool_data["n_warmup_draws"])
    n_eval = int(pool_data["n_eval_draws"])

    top12_masks, top12_borda = top12_picks_to_masks_and_borda(top12_picks)
    score_matrix = compute_historical_score_matrix(
        probs=probs,
        top12_picks=top12_picks,
        top6_picks=top6_picks,
        y_true=y_wf,
        criterion=scoring_criterion,
    )

    if not in_sample_top15:
        ref_pos = eval_offset
        causal_scores = compute_causal_model_scores(score_matrix, ref_pos, eval_lookback=eval_lookback)
        j105 = compute_causal_jaccard_matrix(top12_masks, ref_pos, eval_lookback=eval_lookback)
    else:
        # Cố ý dùng chính 100 kỳ đánh giá làm đối chứng Selection Bias
        eval_scores = score_matrix[eval_offset : eval_offset + n_eval].mean(axis=0)
        causal_scores = eval_scores
        j105 = compute_causal_jaccard_matrix(top12_masks, eval_offset + n_eval, eval_lookback=n_eval)

    top15_idx = select_top15_models_causally(
        causal_scores=causal_scores,
        model_families=model_families,
        jaccard_matrix=j105,
        selection_mode=top15_mode,
        top_n=15,
    )
    top15_weights = _normalize_positive_weights(causal_scores[top15_idx])

    hits_per_draw_455 = np.zeros((n_eval, len(TRIPLETS_C15_3)), dtype=np.int16)
    top12_hits_per_draw_15 = np.zeros((n_eval, 15), dtype=np.int16)

    for step_idx in range(n_eval):
        t_pos = eval_offset + step_idx
        global_idx = start_draw_index + t_pos
        ball_freq_t = compute_causal_ball_frequency_vector(y_all_full[:global_idx], alpha=5.0)

        masks_455, _ = vote_all_455_triplets_vectorized(
            top15_masks=top12_masks[t_pos, top15_idx],
            top15_probs=probs[t_pos, top15_idx],
            top15_borda=top12_borda[t_pos, top15_idx],
            top15_weights=top15_weights,
            causal_ball_freq=ball_freq_t,
            tie_break_mode=tie_break_mode,
            k_final=K_DRAWN,
        )
        y_bool = y_wf[t_pos] > 0
        hits_per_draw_455[step_idx] = (masks_455 & y_bool[None, :]).sum(axis=1)
        top12_hits_per_draw_15[step_idx] = (top12_masks[t_pos, top15_idx].astype(bool) & y_bool[None, :]).sum(axis=1)

    # Tính phân phối trên các lát cắt 100 kỳ, 50 kỳ cuối và 30 kỳ cuối
    slices_summary: dict[str, dict[str, Any]] = {}
    for horizon in (100, 50, 30):
        h_use = min(horizon, n_eval)
        sub_hits = hits_per_draw_455[-h_use:]  # (h_use, 455)
        prec_455 = (sub_hits.sum(axis=0) / float(h_use * K_DRAWN)) * 100.0
        top12_recall_15 = (top12_hits_per_draw_15[-h_use:].sum(axis=0) / float(h_use * K_DRAWN)) * 100.0

        slices_summary[f"last_{h_use}"] = {
            "n_draws": int(h_use),
            "mean_pct": float(np.mean(prec_455)),
            "median_pct": float(np.median(prec_455)),
            "std_pct": float(np.std(prec_455)),
            "min_pct": float(np.min(prec_455)),
            "p90_pct": float(np.quantile(prec_455, 0.90)),
            "p95_pct": float(np.quantile(prec_455, 0.95)),
            "max_pct": float(np.max(prec_455)),
            "pct_triplets_above_13_33": float(np.mean(prec_455 > UNIFORM_TOP6_PRECISION_PCT) * 100.0),
            "pct_triplets_above_16_00": float(np.mean(prec_455 >= 16.0) * 100.0),
            "pct_triplets_above_17_00": float(np.mean(prec_455 >= 17.0) * 100.0),
            "pct_triplets_above_20_00": float(np.mean(prec_455 >= 20.0) * 100.0),
            "top15_mean_top12_recall_pct": float(np.mean(top12_recall_15)),
            "top15_max_top12_recall_pct": float(np.max(top12_recall_15)),
        }

    # Phân phối 100 kỳ đầy đủ để vẽ biểu đồ histogram/violin
    prec_455_full_100 = (hits_per_draw_455.sum(axis=0) / float(n_eval * K_DRAWN)) * 100.0

    # Phân tích độ lệch Selection Bias tách đôi 50/50 cho 455 tổ hợp cố định:
    # chọn tổ hợp max trên 50 kỳ đầu -> kiểm tra trên 50 kỳ sau
    half = n_eval // 2
    prec_first50 = (hits_per_draw_455[:half].sum(axis=0) / float(half * K_DRAWN)) * 100.0
    prec_last50 = (hits_per_draw_455[half:].sum(axis=0) / float((n_eval - half) * K_DRAWN)) * 100.0
    best_first50_idx = int(np.argmax(prec_first50))
    split50_triplet_check = {
        "best_triplet_first50_idx": best_first50_idx,
        "best_triplet_models": [
            str(pool_data["model_names"][int(top15_idx[i])]) for i in TRIPLETS_C15_3[best_first50_idx]
        ],
        "first50_max_pct": float(prec_first50[best_first50_idx]),
        "last50_of_first50_winner_pct": float(prec_last50[best_first50_idx]),
        "drop_pct_points": float(prec_last50[best_first50_idx] - prec_first50[best_first50_idx]),
        "pearson_r_first50_vs_last50": float(np.corrcoef(prec_first50, prec_last50)[0, 1]),
    }

    return {
        "top15_indices": top15_idx,
        "top15_names": [str(pool_data["model_names"][int(i)]) for i in top15_idx],
        "hits_per_draw_455": hits_per_draw_455,
        "prec_455_full_100": prec_455_full_100,
        "slices": slices_summary,
        "split50_triplet_check": split50_triplet_check,
        "in_sample_top15": bool(in_sample_top15),
    }


def run_null_selection_bias_experiment(
    y_eval_real: np.ndarray,
    y_warmup_real: np.ndarray,
    n_models: int = 105,
    n_replications: int = 30,
    seed: int = 2026,
) -> dict[str, Any]:
    """Thí nghiệm đối chứng Selection Bias trên dữ liệu NHIỄU THUẦN (105 mô hình chọn Top-12 ngẫu nhiên).

    Mục đích: kiểm chứng xem trên dữ liệu 0% tín hiệu, việc quét 105 mô hình -> Top-15 -> 455 tổ hợp
    tự nhiên sinh ra mức `Max(455 tổ hợp)` cao đến đâu ở các cửa sổ `T = 100`, `T = 50` và `T = 30` kỳ,
    từ đó giải mã định lượng nguồn gốc các mức 16%–20%+.
    """
    rng = np.random.default_rng(seed)
    y_wf = np.vstack([y_warmup_real, y_eval_real]).astype(np.int8)
    n_warmup = len(y_warmup_real)
    n_eval = len(y_eval_real)
    n_total = len(y_wf)

    horizons = (100, 50, 30)
    records_causal_top15: dict[int, dict[str, list[float]]] = {
        h: {"max_105": [], "p95_455": [], "max_455": [], "mean_455": [], "causal_top1": []}
        for h in horizons
    }
    records_insample_top15: dict[int, dict[str, list[float]]] = {
        h: {"p95_455": [], "max_455": [], "mean_455": []} for h in horizons
    }

    for rep in range(n_replications):
        # Sinh 105 mô hình nhiễu thuần: xác suất ngẫu nhiên đều trên (0, 1) -> bốc Top-12 hoàn toàn ngẫu nhiên
        rand_probs = rng.random((n_total, n_models, N_NUMBERS), dtype=np.float32)
        top12_idx = np.argpartition(-rand_probs, 12, axis=2)[:, :, :12]
        top6_idx = np.argpartition(-rand_probs, K_DRAWN, axis=2)[:, :, :K_DRAWN]

        # Chuyển sang mặt nạ Top-12 nhanh
        t12_masks = np.zeros((n_total, n_models, N_NUMBERS), dtype=np.float32)
        d_grid = np.arange(n_total)[:, None, None]
        m_grid = np.arange(n_models)[None, :, None]
        t12_masks[d_grid, m_grid, top12_idx] = 1.0

        y_bool = y_wf > 0
        # Điểm Top-12 hits và Top-6 hits của 105 mô hình ngẫu nhiên
        hits_t12 = (t12_masks.astype(bool) & y_bool[:, None, :]).sum(axis=2)  # (n_total, 105)
        hits_t6 = y_bool[d_grid, top6_idx].sum(axis=2)  # (n_total, 105)

        # (A) Chọn Top-15 NHÂN QUẢ trên 60 kỳ warm-up
        warmup_scores = hits_t12[:n_warmup].mean(axis=0)
        causal_top15 = np.argsort(-warmup_scores)[:15]

        # Đánh giá 455 bộ ba trên 100 kỳ eval
        hits_455_causal = np.zeros((n_eval, len(TRIPLETS_C15_3)), dtype=np.int16)
        dummy_borda = np.zeros((15, N_NUMBERS), dtype=np.float32)
        for step_idx in range(n_eval):
            t_pos = n_warmup + step_idx
            masks_455, _ = vote_all_455_triplets_vectorized(
                top15_masks=t12_masks[t_pos, causal_top15],
                top15_probs=rand_probs[t_pos, causal_top15],
                top15_borda=dummy_borda,
                tie_break_mode="mean_probs",
                k_final=K_DRAWN,
            )
            hits_455_causal[step_idx] = (masks_455 & y_bool[t_pos][None, :]).sum(axis=1)

        # Chọn 1 bộ ba tốt nhất từ 60 kỳ warm-up để chấm nhân quả
        warmup_hits_455 = np.zeros(len(TRIPLETS_C15_3), dtype=np.int32)
        for s_pos in range(n_warmup):
            m455_w, _ = vote_all_455_triplets_vectorized(
                top15_masks=t12_masks[s_pos, causal_top15],
                top15_probs=rand_probs[s_pos, causal_top15],
                top15_borda=dummy_borda,
                tie_break_mode="mean_probs",
                k_final=K_DRAWN,
            )
            warmup_hits_455 += (m455_w & y_bool[s_pos][None, :]).sum(axis=1)
        locked_causal_trip = int(np.argmax(warmup_hits_455))

        for h in horizons:
            h_use = min(h, n_eval)
            prec_105 = (hits_t6[n_warmup + n_eval - h_use :].sum(axis=0) / float(h_use * K_DRAWN)) * 100.0
            prec_455 = (hits_455_causal[-h_use:].sum(axis=0) / float(h_use * K_DRAWN)) * 100.0
            causal_top1_prec = float(prec_455[locked_causal_trip])

            records_causal_top15[h]["max_105"].append(float(np.max(prec_105)))
            records_causal_top15[h]["mean_455"].append(float(np.mean(prec_455)))
            records_causal_top15[h]["p95_455"].append(float(np.quantile(prec_455, 0.95)))
            records_causal_top15[h]["max_455"].append(float(np.max(prec_455)))
            records_causal_top15[h]["causal_top1"].append(causal_top1_prec)

            # (B) Chẩn đoán In-Sample Selection Bias: chọn Top-15 ngay trên chính h_use kỳ đánh giá
            insample_scores = hits_t12[n_warmup + n_eval - h_use :].mean(axis=0)
            insample_top15 = np.argsort(-insample_scores)[:15]
            hits_455_in = np.zeros((h_use, len(TRIPLETS_C15_3)), dtype=np.int16)
            for local_idx in range(h_use):
                t_pos = n_warmup + n_eval - h_use + local_idx
                m455_in, _ = vote_all_455_triplets_vectorized(
                    top15_masks=t12_masks[t_pos, insample_top15],
                    top15_probs=rand_probs[t_pos, insample_top15],
                    top15_borda=dummy_borda,
                    tie_break_mode="mean_probs",
                    k_final=K_DRAWN,
                )
                hits_455_in[local_idx] = (m455_in & y_bool[t_pos][None, :]).sum(axis=1)
            prec_455_in = (hits_455_in.sum(axis=0) / float(h_use * K_DRAWN)) * 100.0
            records_insample_top15[h]["mean_455"].append(float(np.mean(prec_455_in)))
            records_insample_top15[h]["p95_455"].append(float(np.quantile(prec_455_in, 0.95)))
            records_insample_top15[h]["max_455"].append(float(np.max(prec_455_in)))

    summary: dict[str, Any] = {
        "n_replications": int(n_replications),
        "n_models": int(n_models),
        "uniform_baseline_pct": UNIFORM_TOP6_PRECISION_PCT,
        "horizons": {},
    }
    for h in horizons:
        rc = records_causal_top15[h]
        ri = records_insample_top15[h]
        summary["horizons"][f"T_{h}"] = {
            "n_draws": int(h),
            "causal_top1_mean_pct": float(np.mean(rc["causal_top1"])),
            "causal_top1_std_pct": float(np.std(rc["causal_top1"])),
            "max_105_mean_pct": float(np.mean(rc["max_105"])),
            "max_105_p95_pct": float(np.quantile(rc["max_105"], 0.95)),
            "causal_top15_mean_455_pct": float(np.mean(rc["mean_455"])),
            "causal_top15_p95_455_mean_pct": float(np.mean(rc["p95_455"])),
            "causal_top15_max_455_mean_pct": float(np.mean(rc["max_455"])),
            "causal_top15_max_455_p95_pct": float(np.quantile(rc["max_455"], 0.95)),
            "causal_top15_prob_max_ge_16_pct": float(np.mean(np.asarray(rc["max_455"]) >= 16.0) * 100.0),
            "causal_top15_prob_max_ge_17_pct": float(np.mean(np.asarray(rc["max_455"]) >= 17.0) * 100.0),
            "causal_top15_prob_max_ge_20_pct": float(np.mean(np.asarray(rc["max_455"]) >= 20.0) * 100.0),
            "insample_top15_mean_455_pct": float(np.mean(ri["mean_455"])),
            "insample_top15_p95_455_mean_pct": float(np.mean(ri["p95_455"])),
            "insample_top15_max_455_mean_pct": float(np.mean(ri["max_455"])),
            "insample_top15_max_455_p95_pct": float(np.quantile(ri["max_455"], 0.95)),
            "insample_top15_prob_max_ge_16_pct": float(np.mean(np.asarray(ri["max_455"]) >= 16.0) * 100.0),
            "insample_top15_prob_max_ge_17_pct": float(np.mean(np.asarray(ri["max_455"]) >= 17.0) * 100.0),
            "insample_top15_prob_max_ge_20_pct": float(np.mean(np.asarray(ri["max_455"]) >= 20.0) * 100.0),
        }

    return summary


def apply_holm_to_strategy_rows(rows: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Áp dụng hiệu chỉnh đa kiểm định Holm-Bonferroni cho cả `p_value_binom` và `p_value_bootstrap`."""
    if not rows:
        return rows
    p_bin_adj = holm_bonferroni_correction([r["p_value_binom"] for r in rows])
    p_boot_adj = holm_bonferroni_correction([r["p_value_bootstrap"] for r in rows])
    for idx, row in enumerate(rows):
        row["p_value_binom_holm"] = float(p_bin_adj[idx])
        row["p_value_bootstrap_holm"] = float(p_boot_adj[idx])
        row["significantly_beats_uniform"] = bool(
            row["hit_precision_pct"] > UNIFORM_TOP6_PRECISION_PCT
            and row["p_value_bootstrap_holm"] < alpha
            and row["p_value_binom_holm"] < alpha
        )
    return rows
