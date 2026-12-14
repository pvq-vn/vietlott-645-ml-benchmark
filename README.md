# Vietlott Mega 6/45 Probabilistic, ML, Deep Learning & Ensemble Benchmark (IT3150 – Project I)

**Đề tài:** Xây dựng, kết hợp và đánh giá các mô hình xác suất và học máy trên dữ liệu xổ số Vietlott Mega 6/45  
**Đơn vị:** Trường Công nghệ Thông tin và Truyền thông (SoICT) – Đại học Bách khoa Hà Nội  
**Sinh viên thực hiện:** Phạm Văn Quyết (MSSV: 202416331) | **GVHD:** Vũ Đức Vượng  
**Trạng thái:** Hoàn thiện toàn bộ **5 giai đoạn** (GĐ 1 → GĐ 2 → GĐ 3 → GĐ 3B Học sâu PyTorch CPU → GĐ 4 Ensemble → GĐ 5 Tổng hợp & Kiểm định thống kê) kèm 29/29 kiểm thử tự động `pytest` đạt 100%.

---

## 1. Cấu trúc kho mã nguồn

```text
vietlott-645-ml-benchmark/
├── configs/
│   └── experiment_config.yaml      # Cấu hình trung tâm (seed, split, lưới siêu tham số GĐ 2–5)
├── data/
│   ├── raw/power645.jsonl          # Dữ liệu gốc tải từ vietvudanh/vietlott-data
│   └── processed/
│       ├── mega645_clean.csv       # 1.399 kỳ quay sạch (#00198 -> #01596)
│       └── mega645_labels.npz      # Ma trận nhãn nhị phân T x 45
├── docs/
│   └── HUONG_DAN_DOC_CODE.md       # Hướng dẫn đọc hiểu mã nguồn cho sinh viên bảo vệ đồ án
├── notebooks/
│   └── 01_eda_mega645.ipynb        # GĐ 1: Phân tích khám phá dữ liệu (EDA) & kiểm định chi-squared
├── src/
│   ├── config.py                   # Hằng số toán học lý thuyết (Siêu bội, Entropy, Brier) & loader
│   ├── data/
│   │   ├── fetch.py                # Tải dữ liệu GitHub + đối soát chỉ đọc với vietlott.vn
│   │   └── preprocess.py           # Kiểm định toàn vẹn, loại trùng, sắp xếp thời gian, mã hóa T x 45
│   ├── evaluation/
│   │   ├── split.py                # Chia tập tuần tự thời gian chặt chẽ (949 / 140 / 210)
│   │   ├── metrics.py              # Hits@6, Hit Rate >= 3, Log Loss, Brier, Bootstrap CI 95%
│   │   ├── pipeline.py             # Khung đánh giá thống nhất & lưu prediction artifacts .npz
│   │   └── statistics.py           # Paired Bootstrap (5.000 lần), Wilcoxon, t-test, Holm-Bonferroni
│   ├── features/
│   │   └── builder.py              # Trích xuất 228 đặc trưng nhân quả (1..t-1), không rò rỉ dữ liệu
│   └── models/
│       ├── base.py                 # Giao diện chung BaseLotteryModel
│       ├── baseline.py             # Uniform Random Baseline + Monte Carlo 1.000 lượt
│       ├── probabilistic.py        # Tần suất làm mượt Dirichlet & Xích Markov bậc 1 (45x45)
│       ├── ml_models.py            # Logistic Regression (OvR), Random Forest (OvR), LightGBM (OvR)
│       ├── dl_models.py            # PyTorch CPU: Sequence LSTM (W x 45) & Tabular MLP (228)
│       └── ensemble.py             # Soft Voting (Equal & SLSQP trên Val) & Stacking (Prob/Logit trên Val)
├── scripts/
│   ├── run_phase1_data.py          # Chạy GĐ 1: Thu thập, đối soát, làm sạch, kiểm định
│   ├── run_phase2_probabilistic.py # Chạy GĐ 2: Baseline & Mô hình Xác suất
│   ├── run_phase3_ml.py            # Chạy GĐ 3: 228 đặc trưng & Học máy cổ điển (LR, RF, LightGBM)
│   ├── run_phase3b_dl.py           # Chạy GĐ 3B: Học sâu PyTorch trên CPU (LSTM & MLP, 3 seeds)
│   ├── run_phase4_ensemble.py      # Chạy GĐ 4: Soft Voting & Stacking trên tập Validation
│   ├── run_phase5_summary.py       # Chạy GĐ 5: Bảng tổng sắp, kiểm định thống kê & 4 biểu đồ 300 DPI
│   └── run_all.py                  # Chạy nối tiếp toàn bộ 5 giai đoạn trên CPU
├── results/
│   ├── phase1/                     # data_audit.json & 4 biểu đồ EDA
│   ├── phase2/                     # Kết quả Baseline & Xác suất + predictions/*.npz
│   ├── phase3/                     # Kết quả ML cổ điển + predictions/*.npz
│   ├── phase3b/                    # Kết quả PyTorch LSTM/MLP, learning curves + predictions/*.npz
│   ├── phase4/                     # Kết quả Ensemble, trọng số, tương quan + predictions/*.npz
│   └── phase5/                     # master_benchmark.csv/.md, statistical_significance.csv/.json, figures/
├── tests/                          # 29 unit tests (bao gồm chống rò rỉ dữ liệu & bất biến Ensemble/DL)
└── requirements.txt                # Danh sách thư viện cố định phiên bản (kèm PyTorch CPU)
```

---

## 2. Thiết lập môi trường & Chạy thực nghiệm trên CPU

Yêu cầu **Python 3.12** (không cần GPU; toàn bộ các mô hình Học sâu PyTorch tối ưu chạy trực tiếp trên CPU).

```powershell
# 1. Tạo môi trường ảo và cài thư viện (Windows PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Chạy từng giai đoạn độc lập trên CPU
.\.venv\Scripts\python.exe scripts/run_phase1_data.py
.\.venv\Scripts\python.exe scripts/run_phase2_probabilistic.py
.\.venv\Scripts\python.exe scripts/run_phase3_ml.py
.\.venv\Scripts\python.exe scripts/run_phase3b_dl.py
.\.venv\Scripts\python.exe scripts/run_phase4_ensemble.py
.\.venv\Scripts\python.exe scripts/run_phase5_summary.py

# Hoặc chạy trọn gói toàn bộ pipeline trên CPU (bỏ qua bước tải lại mạng ở GĐ 1):
.\.venv\Scripts\python.exe scripts/run_all.py --skip-phase1

# 3. Chạy toàn bộ 29 kiểm thử tự động (chống rò rỉ dữ liệu, ML/DL/Ensemble/Thống kê)
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Tóm tắt kết quả thực nghiệm toàn đồ án (GĐ 1–5)

- **Dữ liệu sạch (`#00198` ngày `2017-10-25` → `#01596` ngày `2026-12-02`):** **1.399 kỳ quay** hợp lệ liên tiếp (0 lỗi, 0 trùng, 0 kỳ thiếu trong khoảng, đối soát khớp 100% với `vietlott.vn`). Kiểm định tính đều hiệu chỉnh siêu bội cho $\chi^2_{\text{exact}} = 33.84$ ($p = 0.8659$), tự tương quan bậc 1 trung bình `-0.0016`.
- **Phân chia tuần tự thống nhất (100 kỳ khởi động burn-in):** **949 kỳ Train / 140 kỳ Validation / 210 kỳ Test**.
- **Mốc lý thuyết ngẫu nhiên đều (`p = 6/45`):** `Log Loss = 0.392674` | `Brier = 0.115556` | `Avg Hits@6 = 0.8000` | `Hit Rate >= 3 = 2.38%`.
- **Mô phỏng Monte Carlo (1.000 lượt trên 210 kỳ Test):** `Avg Hits@6 = 0.7979 ± 0.0538` (dải 95%: `[0.7000, 0.9048]`), `Hit Rate >= 3 = 2.33% ± 1.09%`.

| Giai đoạn | Mô hình | Nhóm | Train LL | Val LL | Test LL | Test Brier | Gap (Test−Train) | Test Hits@6 | Test HR ≥ 3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | **Theoretical Uniform (`p = 6/45`)** | Theory | 0.39267 | 0.39267 | **0.39267** | 0.11556 | +0.00000 | 0.8000 | 2.38% |
| Reference | **Monte Carlo (1,000 trials)** | Monte Carlo | — | — | **0.39267** | 0.11556 | +0.00000 | 0.7979 | 2.33% |
| Phase 2 | Uniform Random Baseline | Baseline | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.7762 | 3.33% |
| Phase 2 | Smoothed Frequency (Static, α=1000) | Probabilistic | 0.39259 | 0.39267 | 0.39271 | 0.11556 | +0.00012 | 0.7762 | 3.33% |
| Phase 2 | Smoothed Frequency (Expanding, α=250) | Probabilistic | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7524 | 1.90% |
| Phase 2 | Markov Chain 1st-Order (Static, α=1000) | Probabilistic | 0.39255 | 0.39268 | **0.39267** | 0.11555 | +0.00012 | 0.8000 | 1.43% |
| Phase 2 | Markov Chain 1st-Order (Expanding, α=250) | Probabilistic | 0.39268 | 0.39267 | **0.39267** | 0.11555 | −0.00001 | 0.8381 | 2.86% |
| Phase 3 | Logistic Regression (Tuned, C=1e-4) | Machine Learning | 0.38976 | 0.39314 | 0.39320 | 0.11567 | +0.00344 | 0.7619 | 2.38% |
| Phase 3 | Random Forest (Tuned, d=2, leaf=50) | Machine Learning | 0.37572 | 0.39387 | 0.39357 | 0.11576 | +0.01786 | 0.8429 | 2.38% |
| Phase 3 | LightGBM (Tuned, lr=0.01, λ=50) | Machine Learning | 0.38450 | 0.39322 | 0.39326 | 0.11569 | +0.00876 | 0.7810 | 2.38% |
| Phase 3B | Sequence LSTM (Tuned, 3-Seed Avg) | Deep Learning | 0.39183 | 0.39283 | 0.39279 | 0.11558 | +0.00096 | 0.8476 | 4.29% |
| Phase 3B | Tabular MLP (Tuned, 3-Seed Avg) | Deep Learning | 0.38623 | 0.39316 | 0.39341 | 0.11572 | +0.00718 | 0.8000 | 1.43% |
| Phase 4 | Soft Voting Equal (All 9 Base) | Ensemble | 0.38845 | 0.39285 | 0.39287 | 0.11560 | +0.00442 | 0.8143 | 2.86% |
| Phase 4 | Soft Voting Weighted (All 9 Base) | Ensemble | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7286 | 1.90% |
| Phase 4 | Soft Voting Equal (Top-3 Diverse) | Ensemble | 0.39137 | 0.39282 | 0.39290 | 0.11561 | +0.00153 | 0.7857 | 1.90% |
| Phase 4 | Soft Voting Weighted (Top-3 Diverse) | Ensemble | 0.39275 | 0.39263 | 0.39287 | 0.11560 | +0.00012 | 0.7524 | 1.90% |
| Phase 4 | Stacking LR (Prob Space, All 9 Base) | Ensemble | 0.39311 | 0.39266 | **0.39268** | 0.11556 | −0.00043 | 0.7905 | 2.86% |
| Phase 4 | Stacking LR (Logit Space, All 9 Base) | Ensemble | 0.39310 | 0.39266 | **0.39268** | 0.11556 | −0.00042 | 0.7905 | 2.86% |
| Phase 4 | Stacking LR (Prob Space, Top-3 Diverse) | Ensemble | 0.39272 | 0.39267 | **0.39268** | 0.11556 | −0.00004 | 0.7048 | 0.95% |
| Phase 4 | Stacking LR (Logit Space, Top-3 Diverse) | Ensemble | 0.39272 | 0.39267 | **0.39268** | 0.11556 | −0.00004 | 0.7048 | 0.95% |
| *Diag* | *Logistic Reg (Weak Reg, C=1.0)* | *Overfit Diag* | *0.19686* | *2.16626* | *2.17559* | *0.32464* | *+1.97873* | *0.9000* | *2.86%* |
| *Diag* | *Random Forest (Unpruned)* | *Overfit Diag* | *0.09852* | *0.42649* | *0.42601* | *0.12710* | *+0.32750* | *0.9000* | *5.24%* |
| *Diag* | *LightGBM (Default)* | *Overfit Diag* | *0.00471* | *0.65433* | *0.64169* | *0.12978* | *+0.63699* | *0.8000* | *1.90%* |
| *Diag* | *Sequence LSTM (Overfit Diag)* | *Overfit Diag* | *0.00458* | *1.13980* | *1.11533* | *0.17585* | *+1.11074* | *0.8095* | *2.86%* |
| *Diag* | *Tabular MLP (Overfit Diag)* | *Overfit Diag* | *0.00033* | *1.61447* | *1.61496* | *0.18048* | *+1.61463* | *0.9048* | *2.86%* |

**Kết luận kiểm định ý nghĩa thống kê (210 kỳ Test, Paired Bootstrap 5.000 lần + Wilcoxon / t-test + hiệu chỉnh Holm-Bonferroni, $\alpha = 0.05$):**
- Trong toàn bộ **17 mô hình Tuned và Ensemble**, **0/17 mô hình** vượt mốc ngẫu nhiên đều một cách có ý nghĩa thống kê về `Log Loss` ($p_{\text{Wilcoxon, Holm}} \ge 0.8069$) hay về `Average Hits@6` ($p_{\text{t-test, Holm}} \ge 0.7987$).
- Mọi giá trị `Test Avg Hits@6` (từ `0.7048` đến `0.8476`) đều nằm trọn trong dải dao động tự nhiên 95% của Monte Carlo (`[0.7000, 0.9048]`).
- Kết quả khẳng định trung thực tính ngẫu nhiên đồng đều của Vietlott Mega 6/45, đồng thời chứng minh vai trò quyết định của điều chuẩn (regularization), tách tập theo thời gian chống rò rỉ dữ liệu và Stacking trên Validation trong việc khống chế quá khớp trên dữ liệu nhiễu trắng.
