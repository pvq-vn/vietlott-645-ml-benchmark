# Master Benchmark — Vietlott Mega 6/45 (Phases 1–5 & Phase 4B)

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
