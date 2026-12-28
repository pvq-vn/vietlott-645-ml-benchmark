# Vietlott Mega 6/45 Probabilistic, ML, Deep Learning & Ensemble Benchmark (IT3150 – Project I)

**Đề tài:** Xây dựng, kết hợp và đánh giá các mô hình xác suất và học máy trên dữ liệu xổ số Vietlott Mega 6/45  
**Đơn vị:** Trường Công nghệ Thông tin và Truyền thông (SoICT) – Đại học Bách khoa Hà Nội  
**Sinh viên thực hiện:** Phạm Văn Quyết (MSSV: 202416331) | **GVHD:** Vũ Đức Vượng  
**Trạng thái:** Hoàn thiện toàn bộ **5 giai đoạn + GĐ 4B & GĐ 4C mở rộng** (GĐ 1 → GĐ 2 → GĐ 3 → GĐ 3B Học sâu PyTorch CPU → GĐ 4A Ensemble Soft Voting & Stacking → GĐ 4B Walk-Forward 100 lượt, Votes & Tập số đặc biệt → GĐ 4C 105 mô hình GBDT × Cửa sổ trượt, Top-15, Tổ hợp $C_{15}^3$ & Giải mã Selection Bias → GĐ 5 Tổng hợp & Kiểm định thống kê) kèm **40/40 kiểm thử tự động `pytest`** đạt 100%.

---

## 1. Cấu trúc kho mã nguồn

```text
vietlott-645-ml-benchmark/
├── configs/
│   └── experiment_config.yaml      # Cấu hình trung tâm (seed, split, lưới siêu tham số GĐ 2–5)
├── data/
│   ├── raw/power645.jsonl          # Dữ liệu gốc tải từ vietvudanh/vietlott-data
│   └── processed/
│       ├── mega645_clean.csv       # 1.404 kỳ quay sạch (#00198 -> #01601)
│       └── mega645_labels.npz      # Ma trận nhãn nhị phân T x 45
├── notebooks/
│   └── 01_eda_mega645.ipynb        # GĐ 1: Phân tích khám phá dữ liệu (EDA) & kiểm định chi-squared
├── src/
│   ├── config.py                   # Hằng số toán học lý thuyết (Siêu bội, Entropy, Brier) & loader
│   ├── data/
│   │   ├── fetch.py                # Tải dữ liệu JSONL từ vietvudanh/vietlott-data & tính SHA-256
│   │   └── preprocess.py           # Kiểm định toàn vẹn, loại trùng, sắp xếp thời gian, mã hóa T x 45
│   ├── evaluation/
│   │   ├── split.py                # Chia tập tuần tự thời gian chặt chẽ (953 / 140 / 211)
│   │   ├── metrics.py              # Hits@6, Hit Rate >= 3, Log Loss, Brier, Bootstrap CI 95%
│   │   ├── pipeline.py             # Khung đánh giá thống nhất & lưu prediction artifacts .npz
│   │   └── statistics.py           # Paired Bootstrap (5.000 lần), Wilcoxon, t-test, Holm-Bonferroni
│   ├── features/
│   │   ├── builder.py              # Trích xuất 228 đặc trưng nhân quả (1..t-1), không rò rỉ dữ liệu
│   │   └── number_sets.py          # Tính tập số đặc biệt nhân quả (Hot/Recent/Cold/Gan/Gan>=10)
│   └── models/
│       ├── base.py                 # Giao diện chung BaseLotteryModel
│       ├── baseline.py             # Uniform Random Baseline + Monte Carlo 1.000 lượt
│       ├── probabilistic.py        # Tần suất làm mượt Dirichlet & Xích Markov bậc 1 (45x45)
│       ├── ml_models.py            # Logistic Regression (OvR), Random Forest (OvR), LightGBM (OvR)
│       ├── dl_models.py            # PyTorch CPU: Sequence LSTM (W x 45) & Tabular MLP (228)
│       ├── ensemble.py             # GĐ 4A: Soft Voting (Equal & SLSQP trên Val) & Stacking (Prob/Logit)
│       ├── walkforward.py          # GĐ 4B: Walk-Forward 100 lượt (7 mô hình), Votes & kiểm chứng 50/50
│       ├── phase4c_gbdt_pool.py    # GĐ 4C: Kho 105 GBDT (XGB/LGBM/CB x 35 cửa sổ) & 3 Expanding (pooled_ball)
│       └── phase4c_voting_c15_3.py # GĐ 4C: Ma trận điểm quá khứ, Top-15, C(15,3)=455 Voting & 40 thế giới Nhiễu thuần
├── scripts/
│   ├── run_phase1_data.py          # Chạy GĐ 1: Thu thập dữ liệu GitHub, làm sạch, kiểm định
│   ├── run_phase2_probabilistic.py # Chạy GĐ 2: Baseline & Mô hình Xác suất
│   ├── run_phase3_ml.py            # Chạy GĐ 3: 228 đặc trưng & Học máy cổ điển (LR, RF, LightGBM)
│   ├── run_phase3b_dl.py           # Chạy GĐ 3B: Học sâu PyTorch trên CPU (LSTM & MLP, 3 seeds)
│   ├── run_phase4_ensemble.py      # Chạy GĐ 4A: Soft Voting & Stacking trên tập Validation
│   ├── run_phase4b_walkforward.py  # Chạy GĐ 4B: Walk-Forward 100 lượt, Votes & Tập đặc biệt (--use-cache)
│   ├── run_phase4c_pilot.py        # Chạy GĐ 4C (Bước 1): Benchmark tốc độ CPU & Pilot 1–20 vs 20–60
│   ├── run_phase4c_research.py     # Chạy GĐ 4C (Bước 2–5): 105 GBDT, C(15,3), Selection Bias (--use-cache)
│   ├── run_phase5_summary.py       # Chạy GĐ 5: Bảng tổng sắp, kiểm định thống kê & 6 biểu đồ 300 DPI
│   └── run_all.py                  # Chạy trọn gói toàn bộ pipeline trên CPU (--skip-phase4b/4c, --phase4b/4c-use-cache)
├── results/
│   ├── phase1/                     # data_audit.json & 4 biểu đồ EDA
│   ├── phase2/                     # Kết quả Baseline & Xác suất + predictions/*.npz
│   ├── phase3/                     # Kết quả ML cổ điển + predictions/*.npz
│   ├── phase3b/                    # Kết quả PyTorch LSTM/MLP, learning curves + predictions/*.npz
│   ├── phase4/                     # GĐ 4A: Kết quả Soft Voting & Stacking + predictions/*.npz
│   ├── phase4b/                    # GĐ 4B: 100 bản ghi Walk-Forward, cache .npz, Votes × Sets & 3 biểu đồ
│   ├── phase4c/                    # GĐ 4C: Cache 105 GBDT .npz, CSV/JSON, research_report.md & 3 biểu đồ
│   └── phase5/                     # master_benchmark.csv/.md, statistical_significance.csv/.json, figures/
├── tests/                          # 40 unit tests (chống rò rỉ dữ liệu, ML/DL/Ensemble/Walk-Forward/Phase 4C/Thống kê)
└── requirements.txt                # Danh sách thư viện cố định phiên bản (PyTorch CPU, LightGBM, XGBoost, CatBoost)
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
.\.venv\Scripts\python.exe scripts/run_phase4b_walkforward.py           # Chạy mới 100 lượt Walk-Forward (~18.8 phút CPU)
.\.venv\Scripts\python.exe scripts/run_phase4b_walkforward.py --use-cache  # Chạy lại phân tích & vẽ hình từ cache (<7s)
.\.venv\Scripts\python.exe scripts/run_phase4c_pilot.py                 # GĐ 4C Bước 1: Benchmark tốc độ & Pilot 1-20 vs 20-60
.\.venv\Scripts\python.exe scripts/run_phase4c_research.py              # GĐ 4C Bước 2-5: 105 GBDT + C(15,3) + 40 thế giới Nhiễu (~36 phút CPU)
.\.venv\Scripts\python.exe scripts/run_phase4c_research.py --use-cache  # Chạy lại phân tích & vẽ hình Phase 4C từ cache .npz
.\.venv\Scripts\python.exe scripts/run_phase5_summary.py

# Hoặc chạy trọn gói toàn bộ pipeline trên CPU:
.\.venv\Scripts\python.exe scripts/run_all.py --skip-phase1 --phase4b-use-cache --phase4c-use-cache
# (Thêm --skip-phase4b / --skip-phase4c nếu muốn bỏ qua khi kiểm thử nhanh)

# 3. Chạy toàn bộ 40 kiểm thử tự động (chống rò rỉ dữ liệu, ML/DL/Ensemble/Walk-Forward/Phase 4C/Thống kê)
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Tóm tắt kết quả thực nghiệm toàn đồ án (GĐ 1–5)

- **Dữ liệu sạch (`#00198` ngày `2017-10-25` → `#01601` ngày `2026-12-13`):** **1.404 kỳ quay** hợp lệ liên tiếp tải từ kho dữ liệu mở `vietvudanh/vietlott-data` (0 lỗi, 0 trùng, 0 kỳ thiếu trong khoảng). Kiểm định tính đều hiệu chỉnh siêu bội cho $\chi^2_{\text{exact}} = 33.46$ ($p = 0.8762$), tự tương quan bậc 1 trung bình `-0.0016`.
- **Phân chia tuần tự thống nhất (100 kỳ khởi động burn-in):** **953 kỳ Train / 140 kỳ Validation / 211 kỳ Test**.
- **Mốc lý thuyết ngẫu nhiên đều (`p = 6/45`):** `Log Loss = 0.392674` | `Brier = 0.115556` | `Avg Hits@6 = 0.8000` | `Hit Rate >= 3 = 2.38%`.
- **Mô phỏng Monte Carlo (1.000 lượt trên 211 kỳ Test):** `Avg Hits@6 = 0.8023 ± 0.0531` (dải 95%: `[0.6967, 0.9052]`), `Hit Rate >= 3 = 2.41% ± 1.04%`.

| Giai đoạn | Mô hình | Nhóm | Train LL | Val LL | Test LL | Test Brier | Gap (Test−Train) | Test Hits@6 | Test HR ≥ 3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | **Theoretical Uniform (`p = 6/45`)** | Theory | 0.39267 | 0.39267 | **0.39267** | 0.11556 | +0.00000 | 0.8000 | 2.38% |
| Reference | **Monte Carlo (1,000 trials)** | Monte Carlo | — | — | **0.39267** | 0.11556 | +0.00000 | 0.8023 | 2.41% |
| Phase 2 | Uniform Random Baseline | Baseline | 0.39267 | 0.39267 | 0.39267 | 0.11556 | +0.00000 | 0.7299 | 1.90% |
| Phase 2 | Smoothed Frequency (Static, α=1000) | Probabilistic | 0.39259 | 0.39267 | 0.39271 | 0.11556 | +0.00012 | 0.7441 | 2.37% |
| Phase 2 | Smoothed Frequency (Expanding, α=500) | Probabilistic | 0.39271 | 0.39265 | 0.39278 | 0.11558 | +0.00007 | 0.7488 | 1.90% |
| Phase 2 | Markov Chain 1st-Order (Static, α=1000) | Probabilistic | 0.39255 | 0.39267 | **0.39267** | 0.11555 | +0.00012 | 0.8104 | 1.90% |
| Phase 2 | Markov Chain 1st-Order (Expanding, α=250) | Probabilistic | 0.39268 | 0.39267 | **0.39267** | 0.11556 | −0.00001 | 0.8389 | 2.84% |
| Phase 3 | Logistic Regression (Tuned, C=1e-4) | Machine Learning | 0.38976 | 0.39315 | 0.39321 | 0.11568 | +0.00345 | 0.7678 | 1.42% |
| Phase 3 | Random Forest (Tuned, d=2, leaf=50) | Machine Learning | 0.37572 | 0.39394 | 0.39360 | 0.11577 | +0.01788 | 0.8341 | 2.84% |
| Phase 3 | LightGBM (Tuned, lr=0.01, λ=50) | Machine Learning | 0.38444 | 0.39325 | 0.39321 | 0.11568 | +0.00877 | 0.7867 | 1.90% |
| Phase 3B | Sequence LSTM (Tuned, 3-Seed Avg) | Deep Learning | 0.39230 | 0.39267 | 0.39283 | 0.11559 | +0.00054 | 0.8436 | 2.37% |
| Phase 3B | Tabular MLP (Tuned, 3-Seed Avg) | Deep Learning | 0.38926 | 0.39307 | 0.39328 | 0.11570 | +0.00402 | 0.8057 | 1.90% |
| Phase 4 | Soft Voting Equal (All 9 Base) | Ensemble | 0.38883 | 0.39284 | 0.39285 | 0.11560 | +0.00402 | 0.7962 | 1.90% |
| Phase 4 | Soft Voting Weighted (All 9 Base) | Ensemble | 0.39258 | 0.39265 | 0.39279 | 0.11558 | +0.00020 | 0.7488 | 2.37% |
| Phase 4 | Soft Voting Equal (Top-3 Diverse) | Ensemble | 0.39150 | 0.39276 | 0.39287 | 0.11560 | +0.00137 | 0.7962 | 1.42% |
| Phase 4 | Soft Voting Weighted (Top-3 Diverse) | Ensemble | 0.39258 | 0.39265 | 0.39279 | 0.11558 | +0.00020 | 0.7488 | 2.37% |
| Phase 4 | Stacking LR (Prob Space, All 9 Base) | Ensemble | 0.39321 | 0.39265 | **0.39268** | 0.11556 | −0.00053 | 0.7251 | 1.42% |
| Phase 4 | Stacking LR (Logit Space, All 9 Base) | Ensemble | 0.39317 | 0.39265 | **0.39268** | 0.11556 | −0.00049 | 0.7346 | 1.42% |
| Phase 4 | Stacking LR (Prob Space, Top-3 Diverse) | Ensemble | 0.39270 | 0.39267 | **0.39268** | 0.11556 | −0.00001 | 0.7488 | 1.90% |
| Phase 4 | Stacking LR (Logit Space, Top-3 Diverse) | Ensemble | 0.39269 | 0.39267 | **0.39268** | 0.11556 | −0.00001 | 0.7536 | 2.37% |
| *Diag* | *Logistic Reg (Weak Reg, C=1.0)* | *Overfit Diag* | *0.19745* | *2.19985* | *2.15745* | *0.32390* | *+1.96000* | *0.8815* | *2.84%* |
| *Diag* | *Random Forest (Unpruned)* | *Overfit Diag* | *0.09848* | *0.42769* | *0.42653* | *0.12731* | *+0.32805* | *0.9052* | *3.32%* |
| *Diag* | *LightGBM (Default)* | *Overfit Diag* | *0.00473* | *0.65559* | *0.64364* | *0.13027* | *+0.63891* | *0.8389* | *0.95%* |
| *Diag* | *Sequence LSTM (Overfit Diag)* | *Overfit Diag* | *0.00483* | *1.11541* | *1.09117* | *0.18182* | *+1.08633* | *0.8436* | *2.37%* |
| *Diag* | *Tabular MLP (Overfit Diag)* | *Overfit Diag* | *0.00034* | *1.65004* | *1.63454* | *0.18123* | *+1.63420* | *0.8104* | *1.90%* |

**Kết luận kiểm định ý nghĩa thống kê (211 kỳ Test, Paired Bootstrap 5.000 lần + Wilcoxon / t-test + hiệu chỉnh Holm-Bonferroni, $\alpha = 0.05$):**
- Trong toàn bộ **17 mô hình Tuned và Ensemble**, **0/17 mô hình** vượt mốc ngẫu nhiên đều một cách có ý nghĩa thống kê về `Log Loss` ($p_{\text{Wilcoxon, Holm}} \ge 0.5127$) hay về `Average Hits@6` ($p_{\text{t-test, Holm}} = 1.0000$).
- Mọi giá trị `Test Avg Hits@6` (từ `0.7251` đến `0.8436`) đều nằm trọn trong dải dao động tự nhiên 95% của Monte Carlo (`[0.6967, 0.9052]`).
- Kết quả khẳng định trung thực tính ngẫu nhiên đồng đều của Vietlott Mega 6/45, đồng thời chứng minh vai trò quyết định của điều chuẩn (regularization), tách tập theo thời gian chống rò rỉ dữ liệu và Stacking trên Validation trong việc khống chế quá khớp trên dữ liệu nhiễu trắng.

---

## 4. Nhánh mở rộng Giai đoạn 4B: Kiểm thử cuốn chiếu 100 lượt (Walk-Forward), Votes & Tập số đặc biệt

Bên cạnh **GĐ 4A (Soft Voting & Stacking trên tập Validation)**, repo tích hợp song song **GĐ 4B (`phase4b_walkforward`)**: lùi lại đúng **100 lượt quay gần nhất** (`#01502` ngày `2026-04-26` → `#01601` ngày `2026-12-13`), huấn luyện lại độc lập 7 mô hình đại diện (`Smoothed Frequency`, `Markov Chain 1st-Order`, `Logistic Regression`, `Random Forest`, `LightGBM`, `Sequence LSTM`, `Tabular MLP`) tại từng kỳ `t` chỉ bằng lịch sử `0..t-1`, lưu cache (`results/phase4b/walkforward_100_probs.npz`, `walkforward_100_records.csv`), sau đó kết hợp bằng **đếm phiếu bầu (`Votes`)** và **4 tập số đặc biệt nhân quả** (`Hot`, `Recent`, `Cold`, `Gan` / `Gan >= 10`).

- **Thước đo chính:** `Tỷ lệ trúng = Tổng số bóng dự báo trúng / Tổng số bóng dự báo (%)` đối chiếu mốc lý thuyết ngẫu nhiên đều `6/45 = 13.33%`.
- **Tổng số chiến lược đánh giá (Tầng 1, 2, 4):** 26 chiến lược → **0/26 chiến lược vượt mốc 13.33% có ý nghĩa thống kê** (Bootstrap 95% CI & hiệu chỉnh Holm-Bonferroni, $\alpha = 0.05$).

| Hạng mục | Chiến lược đại diện | Trúng / Dự báo | Tỷ lệ trúng (%) | 95% Bootstrap CI | p (Binom) | p (Boot, Holm) |
|---|---|---:|---:|:---:|---:|---:|
| Mốc lý thuyết | **Ngẫu nhiên đều (`p = 6/45`)** | — | **13.33%** | — | — | — |
| Đơn lẻ tốt nhất (100 lượt) | `Markov Chain 1st-Order` | 77 / 600 | 12.83% | [10.33%, 15.50%] | 0.7641 | 1.0000 |
| Đơn lẻ hạng 2 (100 lượt) | `Sequence LSTM` | 76 / 600 | 12.67% | [10.17%, 15.17%] | 0.6743 | 1.0000 |
| Trung bình 7 mô hình đơn lẻ | Mean of 7 Single Models | 494 / 4.200 | 11.76% | — | — | — |
| Pure Votes cố định Top-6 | `Votes Top-6` | 68 / 600 | 11.33% | [8.83%, 13.83%] | 0.1669 | 1.0000 |
| Pure Votes tốt nhất | `Votes >= 2` | 118 / 986 | 11.97% | [10.32%, 13.67%] | 0.2231 | 1.0000 |
| Pure Votes ngưỡng chặt | `Votes >= 3` / `Votes >= 4` / `>= 5` | 75/671 · 46/445 · 25/230 | 11.18% / 10.34% / 10.87% | — | ≥ 0.0694 | ≥ 0.8782 |
| Votes + Tập đặc biệt tốt nhất | `Score: Votes + 0.5*NOT Cold (Top-6)` | 70 / 600 | 11.67% | [9.33%, 14.17%] | 0.2537 | 1.0000 |
| Votes + Tập đặc biệt kém nhất | `Votes >= 3 AND Hot` | 18 / 256 | 7.03% | [4.06%, 10.14%] | 0.0023 | 0.0052 |
| Kiểm chứng độc lập 50 lượt sau | `Votes >= 2 AND Recent` (khóa ở 50 lượt đầu `12.39%`) | 18 / 186 | **9.68%** | [6.00%, 13.48%] | 0.1606 | — |
| Kiểm chứng độc lập 50 lượt sau | `Markov Chain 1st-Order` (khóa ở 50 lượt đầu `13.67%`) | 36 / 300 | **12.00%** | [8.33%, 15.67%] | 0.5523 | — |

- **Phát hiện quan trọng:** Tập `Gan >= 10` đứng riêng đạt `15.77%` (raw $p = 0.020$) nhưng **không còn ý nghĩa thống kê** sau hiệu chỉnh đa kiểm định Holm-Bonferroni ($p_{\text{Holm}} = 0.1188 > 0.05$). Ngược lại, lọc chồng `Votes >= 3 AND Hot` bị sụt xuống `7.03%` (cụ thể ô `Votes >= 4 × Hot` chỉ còn `4.89%`, 9/184) do 5/7 mô hình cùng hội tụ vào nhóm bóng tần suất cao gần đây và đồng loạt chịu hiệu ứng hồi quy về trung bình trên chuỗi ngẫu nhiên. Phép kiểm chứng tách đôi **50/50 chống Data Snooping** xác nhận không có chiến lược nào giữ được mức vượt `13.33%` khi mang sang 50 lượt độc lập phía sau.

---

## 5. Nhánh nghiên cứu Giai đoạn 4C: 105 Mô hình GBDT × Cửa sổ trượt → Top-15 → Tổ hợp $C_{15}^3$ → Top-12 Voting

Để kiểm chứng giả thuyết nâng cấp kết hợp theo hướng dùng **3 họ GBDT** (`XGBoost`, `LightGBM`, `CatBoost`) × **35 cửa sổ trượt** (`full_1_60`: 10 cửa sổ `[2, 20]` + 25 cửa sổ `[21, 60]`) → ma trận điểm quá khứ nhân quả (`< t`) chọn **Top-15** → quét toàn bộ **$C_{15}^3 = 455$ tổ hợp** bỏ phiếu 3 tầng (`3/3 → 2/3 → 1/3`) từ **Top-12** chốt **Top-6**, đồ án triển khai nhánh **GĐ 4C (`phase4c_gbdt_pool.py`, `phase4c_voting_c15_3.py`)** trên kiến trúc **`pooled_ball`** (14 đặc trưng tương đối cấp quả bóng, nhanh gấp 20–70 lần so với `45-OvR`, `N_train = 200`), chạy cuốn chiếu 60 kỳ warm-up (`#01442–#01501`) + 100 kỳ đánh giá chính (`#01502–#01601`, trùng khung GĐ 4B) cùng 3 mô hình đối chứng `Expanding`, kiểm chứng ngoại cửa sổ 200 kỳ độc lập (`#01242–#01441`) và mô phỏng đối chứng Selection Bias trên **40 thế giới Nhiễu thuần**.

- **Kiểm chứng 3 lớp (30 chiến lược nhân quả):** **0/30 chiến lược vượt mốc `13.33%` sau hiệu chỉnh Holm-Bonferroni** (`p_binom_holm = 1.0000`, `p_boot_holm = 1.0000`); 0/30 vượt Entropy lý thuyết `0.392674`.

| Hạng mục (GĐ 4C) | Cấu hình / Phân nhóm | Top-6 Prec (%) | Top-12 Recall (%) | Log Loss | Kiểm chứng bổ sung / Ghi chú |
|---|---|---:|---:|---:|---|
| Pilot 50 kỳ (`#01452–#01501`) | Cách hiểu A: `1–20` vs `20–60` | 13.24% vs 14.28% | 27.96% vs 29.61% | 0.39381 vs 0.39275 | Cách hiểu B quá khớp (`11.94% / 12.80%`, LL `0.406`) → loại B |
| Chính 100 kỳ (`#01502–#01601`) | 105-Pool Mod: `1–20` vs `21–60` | 13.91% vs 14.21% | 27.57% vs 27.67% | 0.39403 vs 0.39416 | Chênh co còn `+0.30` pp; ở `strong` đảo chiều (`13.62%` > `13.52%`) |
| Chính 100 kỳ (`#01502–#01601`) | Đối chứng `Expanding` (3-Family Mod) | 13.50% (81/600) | 28.67% | 0.39303 | `p_binom = 0.9044` (ngay sát mốc đều `13.33%`) |
| Chính 100 kỳ (`#01502–#01601`) | `105-Pool [Mod, L=30] -> Top-1 Single` | 16.33% (98/600) | 29.00% | 0.39338 | `p_Holm = 1.0000`; cao hơn cả `Top-1 Triplet` (`15.33%`) & `All-455` (`15.00%`) |
| Chính 100 kỳ (`#01502–#01601`) | `Cross-Family 5/5/5 -> Best 1X+1L+1C` | 16.17% (97/600) | 29.17% | 0.39285 | `p_Holm = 1.0000`; khóa 50 đầu `17.67%` → 50 sau giảm về `14.67%` (`p=0.497`) |
| **Stress-test 200 kỳ độc lập** | `XGB / LGBM / CB_W30` (`#01242–#01441`) | **12.92%** (465/3.600) | 25.44% | — | `12.50%` / `12.92%` / `13.33%` — **không tồn tại tín hiệu ngoài cửa sổ** |
| **Giải mã `16%–20%+` (Nhiễu thuần)** | `Max(455)` Nhiễu thuần (`T=100 / 50 / 30`) | **16.95% / 18.56% / 20.26%** *(Causal)* | — | — | In-Sample Top-15 đạt **`18.91% / 21.42% / 23.94%`** — **cao hơn dữ liệu thật ở mọi `T`** |

Chi tiết đầy đủ xem tại [`results/phase4c/research_report.md`](results/phase4c/research_report.md) và bảng tổng hợp [`results/phase5/master_benchmark.md`](results/phase5/master_benchmark.md).
