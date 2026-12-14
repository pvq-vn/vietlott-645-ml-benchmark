# Master Benchmark — Vietlott Mega 6/45 (Phases 1–5)

Đánh giá đồng bộ trên **949 kỳ Train (sau 100 kỳ khởi động) / 140 kỳ Validation / 210 kỳ Test**.
Mốc lý thuyết đều (`p = 6/45`): `Log Loss = 0.392674`, `Brier = 0.115556`, `Avg Hits@6 = 0.8000`, `Hit Rate >= 3 = 2.38%`.

## 1. Bảng tổng sắp toàn bộ các mô hình

| Giai đoạn | Mô hình | Nhóm | Train LL | Val LL | Test LL | Test Brier | Gap (Test-Train) | Test Hits@6 | Test HR>=3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | Theoretical Uniform Reference (p = 6/45) | Theory | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.8000 | 2.38% |
| Reference | Monte Carlo Uniform Simulation (1,000 trials) | Monte Carlo | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.7979 | 2.33% |
| Phase 2 | Uniform Random Baseline | Baseline | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.7762 | 3.33% |
| Phase 2 | Smoothed Frequency (Static) | Probabilistic | 0.39259 | 0.39267 | 0.39271 | 0.11556 | +0.00012 | 0.7762 | 3.33% |
| Phase 2 | Smoothed Frequency (Expanding) | Probabilistic | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7524 | 1.90% |
| Phase 2 | Unsmoothed Frequency (MLE, alpha=0) | Probabilistic (Ablation) | 0.39233 | 0.39299 | 0.39330 | 0.11570 | +0.00097 | 0.7762 | 3.33% |
| Phase 2 | Markov Chain 1st-Order (Static) | Probabilistic | 0.39255 | 0.39268 | 0.39267 | 0.11555 | +0.00012 | 0.8000 | 1.43% |
| Phase 2 | Markov Chain 1st-Order (Expanding) | Probabilistic | 0.39268 | 0.39267 | 0.39267 | 0.11555 | -0.00001 | 0.8381 | 2.86% |
| Phase 3 | Logistic Regression (Tuned) | Machine Learning | 0.38976 | 0.39314 | 0.39320 | 0.11567 | +0.00344 | 0.7619 | 2.38% |
| Phase 3 | Logistic Regression (Weak Reg, C=1.0) | Machine Learning (Overfit Diag) | 0.19686 | 2.16626 | 2.17559 | 0.32464 | +1.97873 | 0.9000 | 2.86% |
| Phase 3 | Random Forest (Tuned) | Machine Learning | 0.37572 | 0.39387 | 0.39357 | 0.11576 | +0.01786 | 0.8429 | 2.38% |
| Phase 3 | Random Forest (Unpruned Diag) | Machine Learning (Overfit Diag) | 0.09852 | 0.42649 | 0.42601 | 0.12710 | +0.32750 | 0.9000 | 5.24% |
| Phase 3 | LightGBM (Tuned) | Machine Learning | 0.38450 | 0.39322 | 0.39326 | 0.11569 | +0.00876 | 0.7810 | 2.38% |
| Phase 3 | LightGBM (Default Diag) | Machine Learning (Overfit Diag) | 0.00471 | 0.65433 | 0.64169 | 0.12978 | +0.63699 | 0.8000 | 1.90% |
| Phase 3B | Sequence LSTM (Tuned, 3-Seed Avg) | Deep Learning | 0.39183 | 0.39283 | 0.39279 | 0.11558 | +0.00096 | 0.8476 | 4.29% |
| Phase 3B | Tabular MLP (Tuned, 3-Seed Avg) | Deep Learning | 0.38623 | 0.39316 | 0.39341 | 0.11572 | +0.00718 | 0.8000 | 1.43% |
| Phase 3B | Sequence LSTM (Overfit Diag) | Deep Learning (Overfit Diag) | 0.00458 | 1.13980 | 1.11533 | 0.17585 | +1.11074 | 0.8095 | 2.86% |
| Phase 3B | Tabular MLP (Overfit Diag) | Deep Learning (Overfit Diag) | 0.00033 | 1.61447 | 1.61496 | 0.18048 | +1.61463 | 0.9048 | 2.86% |
| Phase 4 | Soft Voting Equal (All 9 Base) | Ensemble (Soft Voting) | 0.38845 | 0.39285 | 0.39287 | 0.11560 | +0.00442 | 0.8143 | 2.86% |
| Phase 4 | Soft Voting Weighted (All 9 Base) | Ensemble (Soft Voting) | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7286 | 1.90% |
| Phase 4 | Soft Voting Equal (Top-3 Diverse) | Ensemble (Soft Voting) | 0.39137 | 0.39282 | 0.39290 | 0.11561 | +0.00153 | 0.7857 | 1.90% |
| Phase 4 | Soft Voting Weighted (Top-3 Diverse) | Ensemble (Soft Voting) | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7524 | 1.90% |
| Phase 4 | Stacking LR (Prob Space, All 9 Base) | Ensemble (Stacking) | 0.39311 | 0.39266 | 0.39268 | 0.11556 | -0.00043 | 0.7905 | 2.86% |
| Phase 4 | Stacking LR (Logit Space, All 9 Base) | Ensemble (Stacking) | 0.39310 | 0.39266 | 0.39268 | 0.11556 | -0.00042 | 0.7905 | 2.86% |
| Phase 4 | Stacking LR (Prob Space, Top-3 Diverse) | Ensemble (Stacking) | 0.39272 | 0.39267 | 0.39268 | 0.11556 | -0.00004 | 0.7048 | 0.95% |
| Phase 4 | Stacking LR (Logit Space, Top-3 Diverse) | Ensemble (Stacking) | 0.39272 | 0.39267 | 0.39268 | 0.11556 | -0.00004 | 0.7048 | 0.95% |

## 2. Kiểm định ý nghĩa thống kê trên 210 kỳ Test (đối chiếu mốc đều `p = 6/45`)

| Mô hình | Δ Log Loss (vs Uniform) | 95% Paired Boot CI | p (Wilcoxon, Holm) | Test Hits@6 | p (Hits@6 vs 0.80, Holm) | Vượt mốc đều? |
|---|---:|---|---:|---:|---:|---|
| Smoothed Frequency (Static) | +0.000036 | [-0.00004, +0.00011] | 1.0000 | 0.7762 | 1.0000 | Không |
| Smoothed Frequency (Expanding) | +0.000198 | [-0.00002, +0.00040] | 1.0000 | 0.7524 | 1.0000 | Không |
| Markov Chain 1st-Order (Static) | -0.000006 | [-0.00002, +0.00001] | 1.0000 | 0.8000 | 1.0000 | Không |
| Markov Chain 1st-Order (Expanding) | -0.000004 | [-0.00007, +0.00006] | 1.0000 | 0.8381 | 1.0000 | Không |
| Logistic Regression (Tuned) | +0.000523 | [-0.00008, +0.00111] | 0.8946 | 0.7619 | 1.0000 | Không |
| Random Forest (Tuned) | +0.000897 | [+0.00007, +0.00175] | 0.8290 | 0.8429 | 1.0000 | Không |
| LightGBM (Tuned) | +0.000588 | [-0.00002, +0.00117] | 0.8069 | 0.7810 | 1.0000 | Không |
| Sequence LSTM (Tuned, 3-Seed Avg) | +0.000117 | [-0.00017, +0.00040] | 1.0000 | 0.8476 | 1.0000 | Không |
| Tabular MLP (Tuned, 3-Seed Avg) | +0.000739 | [-0.00001, +0.00151] | 1.0000 | 0.8000 | 1.0000 | Không |
| Soft Voting Equal (All 9 Base) | +0.000195 | [-0.00015, +0.00053] | 1.0000 | 0.8143 | 1.0000 | Không |
| Soft Voting Weighted (All 9 Base) | +0.000195 | [-0.00002, +0.00040] | 1.0000 | 0.7286 | 1.0000 | Không |
| Soft Voting Equal (Top-3 Diverse) | +0.000226 | [-0.00012, +0.00056] | 1.0000 | 0.7857 | 1.0000 | Không |
| Soft Voting Weighted (Top-3 Diverse) | +0.000198 | [-0.00002, +0.00040] | 1.0000 | 0.7524 | 1.0000 | Không |
| Stacking LR (Prob Space, All 9 Base) | +0.000010 | [-0.00001, +0.00003] | 1.0000 | 0.7905 | 1.0000 | Không |
| Stacking LR (Logit Space, All 9 Base) | +0.000010 | [-0.00001, +0.00003] | 1.0000 | 0.7905 | 1.0000 | Không |
| Stacking LR (Prob Space, Top-3 Diverse) | +0.000008 | [+0.00000, +0.00002] | 1.0000 | 0.7048 | 0.7987 | Không |
| Stacking LR (Logit Space, Top-3 Diverse) | +0.000008 | [-0.00000, +0.00002] | 1.0000 | 0.7048 | 0.7987 | Không |
