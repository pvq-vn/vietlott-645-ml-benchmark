# Vietlott Mega 6/45 Probabilistic & Machine Learning Benchmark (IT3150 – Project I)

**Đề tài:** Xây dựng, kết hợp và đánh giá các mô hình xác suất và học máy trên dữ liệu xổ số Vietlott Mega 6/45  
**Trạng thái hiện tại:** Đã hoàn tất thiết lập môi trường và triển khai đầy đủ **3 giai đoạn đầu** (Giai đoạn 1–3), sẵn sàng dữ liệu dự đoán (`p_train_ml`, `p_val`, `p_test`) cho Giai đoạn 4 (Ensemble: Soft Voting & Stacking) và Giai đoạn 5 (Báo cáo tổng kết).

---

## 1. Cấu trúc kho mã nguồn

```text
vietlott-645-ml-benchmark/
├── configs/
│   └── experiment_config.yaml      # Cấu hình tập trung (seed, tỷ lệ chia tập, lưới siêu tham số)
├── data/
│   ├── raw/
│   │   └── power645.jsonl          # Dữ liệu gốc tải từ vietvudanh/vietlott-data
│   └── processed/
│       ├── mega645_clean.csv       # Bộ dữ liệu sạch đã chuẩn hóa (1.399 kỳ quay)
│       └── mega645_labels.npz      # Ma trận nhãn nhị phân T x 45 phục vụ huấn luyện
├── notebooks/
│   └── 01_eda_mega645.ipynb        # Giai đoạn 1: Notebook phân tích khám phá & kiểm định thống kê
├── src/
│   ├── config.py                   # Hằng số toán học lý thuyết (Siêu bội, Entropy đều) & loader
│   ├── data/
│   │   ├── fetch.py                # Tải dữ liệu GitHub + đối soát chỉ đọc với vietlott.vn
│   │   └── preprocess.py           # Kiểm định toàn vẹn, loại trùng, sắp xếp thời gian, mã hóa T x 45
│   ├── evaluation/
│   │   ├── split.py                # Chia tập tuần tự thời gian chặt chẽ (75% / 10% / 15%)
│   │   ├── metrics.py              # Average Hits@6, Hit Rate >= 3, Log Loss, Brier, Bootstrap CI 95%
│   │   └── pipeline.py             # Khung đánh giá thống nhất & lưu prediction artifacts cho GĐ4
│   ├── features/
│   │   └── builder.py              # Trích xuất 228 đặc trưng nhân quả (1..t-1), không rò rỉ dữ liệu
│   └── models/
│       ├── base.py                 # Giao diện chung cho toàn bộ mô hình
│       ├── baseline.py             # Uniform Random Baseline + mô phỏng Monte Carlo 1.000 lượt
│       ├── probabilistic.py        # Tần suất làm mượt Dirichlet & Xích Markov bậc 1 (45x45)
│       └── ml_models.py            # Logistic Regression (OvR), Random Forest (OvR), LightGBM (OvR)
├── scripts/
│   ├── run_phase1_data.py          # Chạy Giai đoạn 1: thu thập, đối soát, làm sạch, kiểm định
│   ├── run_phase2_probabilistic.py # Chạy Giai đoạn 2: khung đánh giá + Baseline & mô hình xác suất
│   └── run_phase3_ml.py            # Chạy Giai đoạn 3: trích xuất đặc trưng + huấn luyện & tuning ML
├── results/
│   ├── phase1/                     # data_audit.json và 4 biểu đồ EDA
│   ├── phase2/                     # Kết quả Baseline & Xác suất + predictions/*.npz cho GĐ4
│   └── phase3/                     # Kết quả ML, bảng gộp GĐ2–3, biểu đồ so sánh + predictions/*.npz
├── tests/
│   ├── test_data_pipeline.py       # Kiểm thử chuẩn hóa & mã hóa nhị phân
│   ├── test_evaluation.py          # Kiểm thử chia tập thời gian & tính chính xác độ đo
│   ├── test_feature_leakage.py     # Kiểm thử chống rò rỉ dữ liệu tương lai (bit-identical)
│   └── test_models.py              # Kiểm thử bất biến xác suất của các mô hình
└── requirements.txt                # Danh sách thư viện cố định phiên bản
```

---

## 2. Thiết lập môi trường & Tái lập thực nghiệm

Yêu cầu **Python 3.12** (tránh lỗi biên dịch wheel của LightGBM/SciPy trên Python 3.14).

```powershell
# 1. Tạo môi trường ảo (Windows PowerShell)
py -V:Astral/CPython3.12.13 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Giai đoạn 1: Tải, đối soát, làm sạch dữ liệu & chạy notebook EDA
.\.venv\Scripts\python.exe scripts/run_phase1_data.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_mega645.ipynb

# 3. Giai đoạn 2: Khung đánh giá tuần tự & các mô hình Baseline / Xác suất
.\.venv\Scripts\python.exe scripts/run_phase2_probabilistic.py

# 4. Giai đoạn 3: Trích xuất đặc trưng nhân quả (1..t-1) & huấn luyện mô hình Học máy
.\.venv\Scripts\python.exe scripts/run_phase3_ml.py

# 5. Chạy toàn bộ bộ kiểm thử tự động (bao gồm kiểm thử chống data leakage)
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Tóm tắt kết quả thực nghiệm (Giai đoạn 1–3)

- **Dữ liệu sạch (`#00198` ngày `2017-10-25` → `#01596` ngày `2026-12-02`):** **1.399 kỳ quay** hợp lệ liên tiếp (0 lỗi, 0 trùng lặp, 0 kỳ thiếu trong khoảng, đối soát khớp 100% với trang chính thức `vietlott.vn`). Kiểm định tính đều hiệu chỉnh siêu bội cho $\chi^2_{\text{exact}} = 33{,}84$ ($p = 0{,}8659$), tự tương quan bậc 1 trung bình `-0,0016`.
- **Phân chia tuần tự theo thời gian:** `Train = 1.049 kỳ` (75%, vùng học ML sau 100 kỳ khởi động: `949 kỳ`), `Validation = 140 kỳ` (10%), `Test = 210 kỳ` (15%).
- **Mốc lý thuyết ngẫu nhiên đều:** `Average Hits@6 = 0,8000` | `Hit Rate >= 3 = 2,38%` | `Log Loss = 0,392674`.

| Mô hình | Nhóm | Train Log Loss | Val Log Loss | Test Log Loss | Overfit Gap (Test−Train) | Test Avg Hits@6 | Test Hit Rate ≥ 3 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Uniform Random Baseline** | Baseline | 0.39267 | 0.39267 | **0.39267** | 0.00000 | 0.7762 *(MC: 0.7979 ± 0.0538)* | 3.33% *(MC: 2.33%)* |
| **Smoothed Frequency (Static, α=1000)** | Probabilistic | 0.39259 | 0.39267 | 0.39271 | +0.00012 | 0.7762 | 3.33% |
| **Smoothed Frequency (Expanding, α=250)** | Probabilistic | 0.39275 | 0.39263 | 0.39287 | +0.00012 | 0.7524 | 1.90% |
| **Markov Chain 1st-Order (Static, α=1000)** | Probabilistic | 0.39255 | 0.39268 | **0.39267** | +0.00012 | 0.8000 | 1.43% |
| **Markov Chain 1st-Order (Expanding, α=250)** | Probabilistic | 0.39268 | 0.39267 | **0.39267** | −0.00001 | 0.8381 | 2.86% |
| **Logistic Regression (Tuned, C=1e-4)** | Machine Learning | 0.38976 | 0.39314 | 0.39320 | +0.00344 | 0.7619 | 2.38% |
| **Random Forest (Tuned, d=2, leaf=50)** | Machine Learning | 0.37572 | 0.39387 | 0.39357 | +0.01786 | 0.8429 | 2.38% |
| **LightGBM (Tuned, lr=0.01, λ=50)** | Machine Learning | 0.38450 | 0.39322 | 0.39326 | +0.00876 | 0.7810 | 2.38% |
| *Diagnostic: Logistic Reg (Weak Reg, C=1.0)* | *Overfit Diag* | *0.19686* | *2.16626* | *2.17559* | *+1.97873* | *0.9000* | *2.86%* |
| *Diagnostic: Random Forest (Unpruned)* | *Overfit Diag* | *0.09852* | *0.42649* | *0.42601* | *+0.32750* | *0.9000* | *5.24%* |
| *Diagnostic: LightGBM (Default)* | *Overfit Diag* | *0.00471* | *0.65433* | *0.64169* | *+0.63699* | *0.8000* | *1.90%* |

---

## 4. Sẵn sàng cho Giai đoạn 4 (Ensemble: Soft Voting & Stacking)

Toàn bộ ma trận xác suất đầu ra căn chỉnh đồng nhất (`p_train_ml` kích thước `949×45`, `p_val` kích thước `140×45`, `p_test` kích thước `210×45`) của tất cả các mô hình thành phần đã được lưu sẵn tại:
- `results/phase2/predictions/`: `uniform_baseline.npz`, `smoothed_freq_static.npz`, `smoothed_freq_expanding.npz`, `markov_1st_static.npz`, `markov_1st_expanding.npz`
- `results/phase3/predictions/`: `logistic_regression_tuned.npz`, `random_forest_tuned.npz`, `lightgbm_tuned.npz`
