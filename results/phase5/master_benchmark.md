# Master Benchmark — Vietlott Mega 6/45 (Phases 1–5, 4B & 4C)

Đánh giá đồng bộ trên **953 kỳ Train (sau 100 kỳ khởi động) / 140 kỳ Validation / 211 kỳ Test**.
Mốc lý thuyết đều (`p = 6/45`): `Log Loss = 0.392674`, `Brier = 0.115556`, `Avg Hits@6 = 0.8000`, `Hit Rate >= 3 = 2.38%`.

## 1. Bảng tổng sắp toàn bộ các mô hình

| Giai đoạn | Mô hình | Nhóm | Train LL | Val LL | Test LL | Test Brier | Gap (Test-Train) | Test Hits@6 | Test HR>=3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | Theoretical Uniform Reference (p = 6/45) | Theory | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.8000 | 2.38% |
| Reference | Monte Carlo Uniform Simulation (1,000 trials) | Monte Carlo | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.8023 | 2.41% |
| Phase 2 | Uniform Random Baseline | Baseline | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.7299 | 1.90% |
| Phase 2 | Smoothed Frequency (Static) | Probabilistic | 0.39259 | 0.39267 | 0.39271 | 0.11556 | +0.00012 | 0.7441 | 2.37% |
| Phase 2 | Smoothed Frequency (Expanding) | Probabilistic | 0.39271 | 0.39265 | 0.39278 | 0.11558 | +0.00007 | 0.7488 | 1.90% |
| Phase 2 | Unsmoothed Frequency (MLE, alpha=0) | Probabilistic (Ablation) | 0.39234 | 0.39300 | 0.39331 | 0.11570 | +0.00097 | 0.7441 | 2.37% |
| Phase 2 | Markov Chain 1st-Order (Static) | Probabilistic | 0.39255 | 0.39267 | 0.39267 | 0.11555 | +0.00012 | 0.8104 | 1.90% |
| Phase 2 | Markov Chain 1st-Order (Expanding) | Probabilistic | 0.39268 | 0.39267 | 0.39267 | 0.11556 | -0.00001 | 0.8389 | 2.84% |
| Phase 3 | Logistic Regression (Tuned) | Machine Learning | 0.38976 | 0.39315 | 0.39321 | 0.11568 | +0.00345 | 0.7678 | 1.42% |
| Phase 3 | Logistic Regression (Weak Reg, C=1.0) | Machine Learning (Overfit Diag) | 0.19745 | 2.19985 | 2.15745 | 0.32390 | +1.96000 | 0.8815 | 2.84% |
| Phase 3 | Random Forest (Tuned) | Machine Learning | 0.37572 | 0.39394 | 0.39360 | 0.11577 | +0.01788 | 0.8341 | 2.84% |
| Phase 3 | Random Forest (Unpruned Diag) | Machine Learning (Overfit Diag) | 0.09848 | 0.42769 | 0.42653 | 0.12731 | +0.32805 | 0.9052 | 3.32% |
| Phase 3 | LightGBM (Tuned) | Machine Learning | 0.38444 | 0.39325 | 0.39321 | 0.11568 | +0.00877 | 0.7867 | 1.90% |
| Phase 3 | LightGBM (Default Diag) | Machine Learning (Overfit Diag) | 0.00473 | 0.65559 | 0.64364 | 0.13027 | +0.63891 | 0.8389 | 0.95% |
| Phase 3B | Sequence LSTM (Tuned, 3-Seed Avg) | Deep Learning | 0.39230 | 0.39267 | 0.39283 | 0.11559 | +0.00054 | 0.8436 | 2.37% |
| Phase 3B | Tabular MLP (Tuned, 3-Seed Avg) | Deep Learning | 0.38926 | 0.39307 | 0.39328 | 0.11570 | +0.00402 | 0.8057 | 1.90% |
| Phase 3B | Sequence LSTM (Overfit Diag) | Deep Learning (Overfit Diag) | 0.00483 | 1.11541 | 1.09117 | 0.18182 | +1.08633 | 0.8436 | 2.37% |
| Phase 3B | Tabular MLP (Overfit Diag) | Deep Learning (Overfit Diag) | 0.00034 | 1.65004 | 1.63454 | 0.18123 | +1.63420 | 0.8104 | 1.90% |
| Phase 4 | Soft Voting Equal (All 9 Base) | Ensemble (Soft Voting) | 0.38883 | 0.39284 | 0.39285 | 0.11560 | +0.00402 | 0.7962 | 1.90% |
| Phase 4 | Soft Voting Weighted (All 9 Base) | Ensemble (Soft Voting) | 0.39258 | 0.39265 | 0.39279 | 0.11558 | +0.00020 | 0.7488 | 2.37% |
| Phase 4 | Soft Voting Equal (Top-3 Diverse) | Ensemble (Soft Voting) | 0.39150 | 0.39276 | 0.39287 | 0.11560 | +0.00137 | 0.7962 | 1.42% |
| Phase 4 | Soft Voting Weighted (Top-3 Diverse) | Ensemble (Soft Voting) | 0.39258 | 0.39265 | 0.39279 | 0.11558 | +0.00020 | 0.7488 | 2.37% |
| Phase 4 | Stacking LR (Prob Space, All 9 Base) | Ensemble (Stacking) | 0.39321 | 0.39265 | 0.39268 | 0.11556 | -0.00053 | 0.7251 | 1.42% |
| Phase 4 | Stacking LR (Logit Space, All 9 Base) | Ensemble (Stacking) | 0.39317 | 0.39265 | 0.39268 | 0.11556 | -0.00049 | 0.7346 | 1.42% |
| Phase 4 | Stacking LR (Prob Space, Top-3 Diverse) | Ensemble (Stacking) | 0.39270 | 0.39267 | 0.39268 | 0.11556 | -0.00001 | 0.7488 | 1.90% |
| Phase 4 | Stacking LR (Logit Space, Top-3 Diverse) | Ensemble (Stacking) | 0.39269 | 0.39267 | 0.39268 | 0.11556 | -0.00001 | 0.7536 | 2.37% |

## 2. Kiểm định ý nghĩa thống kê trên 211 kỳ Test (đối chiếu mốc đều `p = 6/45`)

| Mô hình | Δ Log Loss (vs Uniform) | 95% Paired Boot CI | p (Wilcoxon, Holm) | Test Hits@6 | p (Hits@6 vs 0.80, Holm) | Vượt mốc đều? |
|---|---:|---|---:|---:|---:|---|
| Smoothed Frequency (Static) | +0.000037 | [-0.00003, +0.00011] | 1.0000 | 0.7441 | 1.0000 | Không |
| Smoothed Frequency (Expanding) | +0.000107 | [-0.00002, +0.00024] | 1.0000 | 0.7488 | 1.0000 | Không |
| Markov Chain 1st-Order (Static) | -0.000005 | [-0.00002, +0.00001] | 1.0000 | 0.8104 | 1.0000 | Không |
| Markov Chain 1st-Order (Expanding) | -0.000000 | [-0.00006, +0.00007] | 1.0000 | 0.8389 | 1.0000 | Không |
| Logistic Regression (Tuned) | +0.000533 | [-0.00006, +0.00113] | 0.9256 | 0.7678 | 1.0000 | Không |
| Random Forest (Tuned) | +0.000927 | [+0.00015, +0.00178] | 0.5127 | 0.8341 | 1.0000 | Không |
| LightGBM (Tuned) | +0.000534 | [-0.00005, +0.00115] | 0.8437 | 0.7867 | 1.0000 | Không |
| Sequence LSTM (Tuned, 3-Seed Avg) | +0.000159 | [-0.00008, +0.00040] | 1.0000 | 0.8436 | 1.0000 | Không |
| Tabular MLP (Tuned, 3-Seed Avg) | +0.000603 | [-0.00004, +0.00126] | 1.0000 | 0.8057 | 1.0000 | Không |
| Soft Voting Equal (All 9 Base) | +0.000177 | [-0.00013, +0.00050] | 1.0000 | 0.7962 | 1.0000 | Không |
| Soft Voting Weighted (All 9 Base) | +0.000111 | [-0.00003, +0.00025] | 1.0000 | 0.7488 | 1.0000 | Không |
| Soft Voting Equal (Top-3 Diverse) | +0.000195 | [-0.00009, +0.00049] | 1.0000 | 0.7962 | 1.0000 | Không |
| Soft Voting Weighted (Top-3 Diverse) | +0.000111 | [-0.00003, +0.00025] | 1.0000 | 0.7488 | 1.0000 | Không |
| Stacking LR (Prob Space, All 9 Base) | +0.000010 | [-0.00001, +0.00003] | 1.0000 | 0.7251 | 1.0000 | Không |
| Stacking LR (Logit Space, All 9 Base) | +0.000010 | [-0.00001, +0.00003] | 1.0000 | 0.7346 | 1.0000 | Không |
| Stacking LR (Prob Space, Top-3 Diverse) | +0.000009 | [-0.00000, +0.00002] | 1.0000 | 0.7488 | 1.0000 | Không |
| Stacking LR (Logit Space, Top-3 Diverse) | +0.000009 | [-0.00000, +0.00002] | 1.0000 | 0.7536 | 1.0000 | Không |

## 3. Đối chuẩn kiểm thử cuốn chiếu 100 lượt (Phase 4B: Mô hình đơn lẻ vs. Votes vs. Votes + Tập số đặc biệt)

Cửa sổ đánh giá: **100 kỳ quay gần nhất** (`#01502` ngày `2026-04-26` → `#01601` ngày `2026-12-13`), huấn luyện lại hoàn toàn 7 mô hình đại diện tại từng kỳ `t` chỉ bằng lịch sử `0..t-1`. Thước đo chính: `Tỷ lệ trúng = Tổng số bóng trúng / Tổng số bóng dự báo` (mốc lý thuyết đều: `13.33%`).

### 3.1. Bảng kết quả toàn bộ chiến lược trên 100 lượt Walk-Forward

| Nhóm | Chiến lược | Trúng / Dự báo | Tỷ lệ trúng (%) | 95% Bootstrap CI (%) | TB bóng/kỳ | HR >= 3 | p (Binom) | p (Boot, Holm) | Vượt mốc đều? |
|---|---|---:|---:|:---:|---:|---:|---:|---:|:---:|
| Single Model | Smoothed Frequency | 66/600 | 11.00% | [8.67%, 13.50%] | 6.00 | 3.00% | 0.1046 | 1.0000 | Không |
| Single Model | Markov Chain 1st-Order | 77/600 | 12.83% | [10.33%, 15.50%] | 6.00 | 4.00% | 0.7641 | 1.0000 | Không |
| Single Model | Logistic Regression | 68/600 | 11.33% | [9.17%, 13.67%] | 6.00 | 1.00% | 0.1669 | 1.0000 | Không |
| Single Model | Random Forest | 70/600 | 11.67% | [9.50%, 13.84%] | 6.00 | 0.00% | 0.2537 | 1.0000 | Không |
| Single Model | LightGBM | 66/600 | 11.00% | [8.50%, 13.50%] | 6.00 | 3.00% | 0.1046 | 1.0000 | Không |
| Single Model | Sequence LSTM | 76/600 | 12.67% | [10.17%, 15.17%] | 6.00 | 2.00% | 0.6743 | 1.0000 | Không |
| Single Model | Tabular MLP | 71/600 | 11.83% | [9.50%, 14.33%] | 6.00 | 1.00% | 0.3072 | 1.0000 | Không |
| Pure Votes | Votes Top-6 | 68/600 | 11.33% | [8.83%, 13.83%] | 6.00 | 3.00% | 0.1669 | 1.0000 | Không |
| Pure Votes | Votes >= 2 | 118/986 | 11.97% | [10.32%, 13.67%] | 9.86 | 7.00% | 0.2231 | 1.0000 | Không |
| Pure Votes | Votes >= 3 | 75/671 | 11.18% | [9.13%, 13.26%] | 6.71 | 3.00% | 0.1115 | 1.0000 | Không |
| Pure Votes | Votes >= 4 | 46/445 | 10.34% | [7.61%, 13.33%] | 4.45 | 2.00% | 0.0694 | 0.8782 | Không |
| Pure Votes | Votes >= 5 | 25/230 | 10.87% | [7.30%, 14.71%] | 2.30 | 0.00% | 0.3312 | 1.0000 | Không |
| Votes + Sets (Filter) | Votes >= 3 AND Hot | 18/256 | 7.03% | [4.06%, 10.14%] | 2.56 | 0.00% | 0.0023 | 0.0052 | Không |
| Votes + Sets (Filter) | Votes >= 3 AND Recent | 28/280 | 10.00% | [6.81%, 13.53%] | 2.80 | 0.00% | 0.1130 | 1.0000 | Không |
| Votes + Sets (Filter) | Votes >= 3 AND Gan | 17/147 | 11.56% | [6.94%, 16.56%] | 1.47 | 0.00% | 0.6273 | 1.0000 | Không |
| Votes + Sets (Filter) | Votes >= 3 AND NOT Cold | 62/541 | 11.46% | [9.04%, 14.05%] | 5.41 | 2.00% | 0.2291 | 1.0000 | Không |
| Votes + Sets (Filter) | Votes >= 2 AND Hot | 32/363 | 8.82% | [6.04%, 11.80%] | 3.63 | 1.00% | 0.0106 | 0.0800 | Không |
| Votes + Sets (Filter) | Votes >= 2 AND Recent | 45/404 | 11.14% | [8.60%, 13.76%] | 4.04 | 0.00% | 0.2134 | 1.0000 | Không |
| Votes + Sets (Filter) | Votes >= 2 AND Gan | 24/223 | 10.76% | [6.60%, 15.00%] | 2.23 | 0.00% | 0.2798 | 1.0000 | Không |
| Votes + Sets (Tie-break) | Votes Top-6 (Tie-break Hot) | 68/600 | 11.33% | [9.00%, 13.83%] | 6.00 | 3.00% | 0.1669 | 1.0000 | Không |
| Votes + Sets (Tie-break) | Votes Top-6 (Tie-break Recent) | 69/600 | 11.50% | [9.17%, 14.00%] | 6.00 | 3.00% | 0.2070 | 1.0000 | Không |
| Votes + Sets (Tie-break) | Votes Top-6 (Tie-break Gan) | 68/600 | 11.33% | [9.00%, 13.67%] | 6.00 | 2.00% | 0.1669 | 1.0000 | Không |
| Votes + Sets (Weighted Score) | Score: Votes + 0.5*Hot (Top-6) | 68/600 | 11.33% | [9.00%, 13.83%] | 6.00 | 3.00% | 0.1669 | 1.0000 | Không |
| Votes + Sets (Weighted Score) | Score: Votes + 0.5*Recent (Top-6) | 69/600 | 11.50% | [9.17%, 14.00%] | 6.00 | 3.00% | 0.2070 | 1.0000 | Không |
| Votes + Sets (Weighted Score) | Score: Votes + 0.5*Gan (Top-6) | 68/600 | 11.33% | [9.00%, 13.67%] | 6.00 | 2.00% | 0.1669 | 1.0000 | Không |
| Votes + Sets (Weighted Score) | Score: Votes + 0.5*NOT Cold (Top-6) | 70/600 | 11.67% | [9.33%, 14.17%] | 6.00 | 3.00% | 0.2537 | 1.0000 | Không |

### 3.2. Kiểm chứng tách đôi 50/50 chống Data Snooping (50 lượt đầu chọn luật → 50 lượt sau chấm độc lập)

| Hạng mục khóa cứng trên 50 lượt đầu | Chiến lược được chọn | 50 lượt đầu (%) | 50 lượt sau độc lập (%) | p (Binom, 50 lượt sau) |
|---|---|---:|---:|---:|
| Mô hình đơn lẻ tốt nhất | Markov Chain 1st-Order | 13.67% (41/300) | 12.00% (36/300) | 0.5523 |
| Combine cố định Votes Top-6 | Votes Top-6 | 11.00% (33/300) | 11.67% (35/300) | 0.4447 |
| Pure Votes tốt nhất (>=100 bóng) | Votes >= 2 | 12.57% (64/509) | 11.32% (54/477) | 0.2249 |
| Votes + Tập đặc biệt tốt nhất (>=100 bóng) | Votes >= 2 AND Recent | 12.39% (27/218) | 9.68% (18/186) | 0.1606 |

### 3.3. Đối chiếu hai hướng kết hợp mô hình: Phase 4A vs. Phase 4B

| Tiêu chí so sánh | Phase 4A (Soft Voting & Stacking) | Phase 4B (Walk-Forward 100 lượt + Votes & Tập đặc biệt) |
|---|---|---|
| Quy trình huấn luyện | Huấn luyện cố định 1 lần trên 953 kỳ Train, học trọng số/meta trên 140 kỳ Val | Cuốn chiếu refit toàn bộ 7 mô hình tại từng kỳ (lùi 100 → 1) chỉ từ `0..t-1` |
| Cơ chế kết hợp | Tổ hợp xác suất liên tục (SLSQP Soft Voting & L2 Logistic Stacking) | Đếm phiếu bầu rời rạc (`Votes`) kết hợp lọc / phá đồng hạng / cộng điểm theo tập `Hot / Recent / Cold / Gan` |
| Thước đo trọng tâm | Log Loss, Brier Score (hiệu chuẩn xác suất) & Avg Hits@6 trên 211 kỳ Test | Tỷ lệ `Tổng số trúng / Tổng số dự báo (%)` đối chiếu mốc `13.33%` (kèm 95% Bootstrap CI & Holm-Bonferroni) |
| Chống quá khớp / Data Snooping | Tách kín tập Test + `TimeSeriesSplit(5)` nội bộ trên Val + phạt L2 mạnh | Tách đôi thời gian 50/50: khóa cứng luật thắng trên 50 lượt đầu, chấm độc lập 50 lượt sau |
| Kết luận thực nghiệm chính | 0/17 mô hình vượt mốc đều; Stacking LR đạt `Test LL = 0.39268` (hậu hiệu chuẩn tối ưu) | 0/26 chiến lược vượt mốc `13.33%` có ý nghĩa thống kê; Best Single = `12.83%`, `Votes Top-6` = `11.33%`, luật Votes+Set khóa cứng đạt `9.68%` ở 50 lượt sau |

## 4. Nghiên cứu mở rộng Phase 4C: 105 Mô hình GBDT × Cửa sổ trượt → Top-15 → Tổ hợp C(15,3) → Top-12 Voting

Kho mô hình: **105 mô hình GBDT** (`XGBoost`, `LightGBM`, `CatBoost` × 35 cửa sổ trượt `full_1_60`: 10 cửa sổ `[2, 20]` + 25 cửa sổ `[21, 60]`) kèm 3 mô hình đối chứng `Expanding`, kiến trúc `pooled_ball` (14 đặc trưng nhân quả/bóng, `N_train = 200`), chạy cuốn chiếu trên 60 kỳ warm-up (`#01442`–`#01501`) và **100 kỳ đánh giá chính** (`#01502`–`#01601`, trùng khung Phase 4B).

### 4.1. Tổng hợp Pilot (1–20 vs. 20–60), 100 kỳ chính & Kiểm chứng ngoại cửa sổ 200 kỳ độc lập

| Giai đoạn khảo sát | Phân nhóm | Mean Top-6 Prec (%) | Max Top-6 Prec (%) | Mean Top-12 Recall (%) | Mean Log Loss | Kết luận ngắn |
|---|---|---:|---:|---:|---:|---|
| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu A (Lookback `1–20`) | 13.24% | 16.00% | 27.96% | 0.39381 | Sát mốc đều 13.33% |
| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu A (Lookback `20–60`) | 14.28% | 16.67% | 29.61% | 0.39275 | Hơn `1–20` (+1.04 pp) ở Pilot |
| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu B (Sliding Train `1–20` / `20–60`) | 11.94% / 12.80% | 15.67% | 26.26% | 0.40607 / 0.39781 | Quá khớp mạnh → loại B |
| Pilot 50 kỳ (`#01452–#01501`) | Đối chứng `Expanding` (3 họ) | 14.67% | 16.33% | 29.22% | 0.39300 | Cao hơn TB `20–60` ở Pilot |
| Chính 100 kỳ (`#01502–#01601`) | 105-Pool Mod: `1–20` (30) vs `21–60` (75) | 13.91% vs 14.21% | 17.17% | 27.67% | 0.39416 | Khoảng cách co còn +0.30 pp |
| Chính 100 kỳ (`#01502–#01601`) | 105-Pool Strong: `1–20` (30) vs `21–60` (75) | 13.62% vs 13.52% | 16.17% | 27.07% | 0.44168 | Đảo chiều (`1–20` > `21–60`) |
| Stress-test 200 kỳ (`#01242–#01441`) | `XGB/LGBM/CB_W30` (Mod, 3.600 dự báo) | **12.92%** (12.50% / 12.92% / 13.33%) | 13.33% | 25.44% | — | **Không có tín hiệu ngoài cửa sổ** |

### 4.2. Kết luận kiểm chứng 3 lớp & Giải mã Selection Bias (40 thế giới Nhiễu thuần)

- **Kiểm chứng 30 chiến lược nhân quả trên 100 kỳ chính:** **0/30 chiến lược vượt mốc `13.33%` sau hiệu chỉnh Holm-Bonferroni** (`p_binom_holm = 1.0000`, `p_boot_holm = 1.0000`). Chiến lược có điểm ước lượng cao nhất là `105-Pool [Mod, Top12, L=30, Pure] -> Top-1 Single` (`16.33%`, `Log Loss = 0.39338`, `p_Holm = 1.0000`); Log Loss tốt nhất thuộc `75-Pool 21-60 [Mod, Cross-Family 5/5/5] -> Best 1X+1L+1C Triplet` (`0.39280` > Entropy `0.39267`).
- **Độ trùng lặp cửa sổ liền kề & tách đôi 50/50:** Cặp cửa sổ sát nhau cùng họ (`|ΔW| <= 2`) có Jaccard Top-12 đạt `0.469` (`moderate`) và `0.563` (`strong`), cao hơn rõ rệt so với ghép khác họ (`0.306` / `0.241`). Chiến lược khóa cứng trên 50 kỳ đầu (`105-Pool [Mod, Cross-Family 5/5/5] -> Best 1X+1L+1C Triplet`, `17.67%`) giảm `-3.00` pp xuống `14.67%` (`p = 0.4966`) trên 50 kỳ sau độc lập; 455 bộ ba cố định từ Warm-up Top-15 có tương quan 50 đầu vs 50 sau chỉ là **`r = -0.097`**.

| Chân trời (`T`) | Mega 6/45 thật `Max(455)` (Causal Top-15) | Nhiễu thuần `Mean Max(455)` (Causal Top-15) | Mega 6/45 thật `Max(455)` (In-Sample Top-15) | Nhiễu thuần `Mean Max(455)` (In-Sample Top-15) | Nhiễu thuần `P(Max >= 16% / >= 20%)` (In-Sample) |
|---|---:|---:|---:|---:|---:|
| `T = 100` kỳ (600 dự báo) | 16.50% (TB 14.24%) | **16.95%** (TB 13.22%) | 18.83% (TB 16.23%) | **18.91%** (TB 15.78%) | 100.0% / 2.5% |
| `T = 50` kỳ (300 dự báo) | 18.00% (TB 14.58%) | **18.56%** (TB 13.27%) | 19.00% (TB 15.49%) | **21.42%** (TB 16.83%) | 100.0% / 100.0% |
| `T = 30` kỳ (180 dự báo) | 19.44% (TB 14.75%) | **20.26%** (TB 13.32%) | 20.00% (TB 15.35%) | **23.94%** (TB 17.97%) | 100.0% / 100.0% |

### 4.3. Đối chiếu tổng thể 3 nhánh kết hợp mô hình: Phase 4A vs. Phase 4B vs. Phase 4C

| Tiêu chí so sánh | Phase 4A (Soft Voting & Stacking) | Phase 4B (Walk-Forward 100 lượt + Votes & Tập đặc biệt) | Phase 4C (105 GBDT × Cửa sổ trượt → Top-15 → C(15,3) Voting) |
|---|---|---|---|
| Quy mô & kiến trúc | 9 mô hình Tuned (Xác suất, 45-OvR ML, PyTorch DL), fit 1 lần trên 953 kỳ | 7 mô hình đại diện (45-OvR + Xác suất + DL), refit cuốn chiếu 100 kỳ | 105 mô hình GBDT (`XGB/LGBM/CB` × 35 cửa sổ) + 3 `Expanding`, kiến trúc `pooled_ball` refit 160 kỳ |
| Cơ chế kết hợp | Tổ hợp xác suất liên tục (SLSQP Soft Voting & L2 Stacking trên Val) | Bỏ phiếu Top-6 (`Votes`) kết hợp lọc / phá hòa / cộng điểm theo `Hot/Recent/Cold/Gan` | Ma trận điểm quá khứ (`< t`) chọn Top-15 (`Pure` / `5/5/5` / `MMR`) → 455 bộ ba `Top-12 → Top-6` |
| Chống quá khớp & snooping | Khóa kín 211 kỳ Test + `TimeSeriesSplit(5)` trên Val | Tách đôi 50/50 + Cluster Bootstrap 5.000 lần + Holm-Bonferroni | Tách đôi 50/50 + Holm-Bonferroni + Stress-test 200 kỳ `#01242–#01441` + 40 thế giới Nhiễu thuần |
| Tỷ lệ vượt mốc đều (Holm α=0.05) | **0/17 mô hình** (`Test LL = 0.39268`, hậu hiệu chuẩn tối ưu) | **0/26 chiến lược** (Best Single `12.83%`, `Votes Top-6 = 11.33%`) | **0/30 chiến lược** (`Top-1 Single = 16.33%`, `Cross-Family = 16.17%`, tất cả `p_Holm = 1.0000`; 200 kỳ trước = `12.92%`) |
| Phát hiện khoa học đặc thù | Stacking LR trên Val là lớp hậu hiệu chuẩn sát Entropy `0.392674` nhất | Cộng hưởng `Votes >= 4 × Hot` rơi về `4.89%` do tương quan lỗi mô hình | **Giải mã `16%–20%+`:** Nhiễu thuần tạo `Max(455) = 16.95%–23.94%`, cao hơn cả dữ liệu thật ở mọi chân trời |
