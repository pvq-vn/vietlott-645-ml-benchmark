# Master Benchmark — Vietlott Mega 6/45 (Phases 1–5)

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
