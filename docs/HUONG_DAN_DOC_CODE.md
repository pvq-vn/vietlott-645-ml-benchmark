# Hướng dẫn đọc hiểu mã nguồn — `vietlott-645-ml-benchmark` (IT3150 - Project I)

Tài liệu này giúp bạn nắm nhanh cấu trúc thư mục, luồng dữ liệu đi qua từng tệp tin, và nhiệm vụ của từng hàm chính để tự tin đọc hiểu mã nguồn cũng như trả lời câu hỏi khi bảo vệ đồ án.

---

## 1. Bức tranh tổng thể & Luồng dữ liệu

Toàn bộ dự án được tổ chức theo **5 giai đoạn nối tiếp**, mỗi giai đoạn đọc đầu ra sạch từ giai đoạn trước và không bao giờ đụng vào dữ liệu tương lai:

```text
power645.jsonl (dữ liệu thô từ GitHub)
   │
   ▼  [GĐ 1] src/data/fetch.py -> src/data/preprocess.py (scripts/run_phase1_data.py)
mega645_clean.csv + mega645_labels.npz (ma trận nhị phân 1.399 kỳ × 45 bóng)
   │
   ├──► [GĐ 2] src/evaluation/split.py + src/models/baseline.py + src/models/probabilistic.py
   │           (scripts/run_phase2_probabilistic.py)
   │           -> results/phase2/predictions/*.npz
   │
   ├──► [GĐ 3] src/features/builder.py (228 đặc trưng nhân quả) + src/models/ml_models.py
   │           (scripts/run_phase3_ml.py)
   │           -> results/phase3/predictions/*.npz
   │
   ├──► [GĐ 3B] src/models/dl_models.py (PyTorch LSTM & Tabular MLP trên CPU)
   │            (scripts/run_phase3b_dl.py)
   │            -> results/phase3b/predictions/*.npz
   │
   ▼  [GĐ 4] src/models/ensemble.py (Soft Voting & Stacking trên tập Validation)
             (scripts/run_phase4_ensemble.py)
             -> results/phase4/predictions/*.npz
   │
   ▼  [GĐ 5] src/evaluation/statistics.py (Bảng tổng sắp, kiểm định thống kê & 4 biểu đồ tổng kết)
             (scripts/run_phase5_summary.py)
             -> results/phase5/
```

---

## 2. Cấu trúc các thư mục chính

| Thư mục | Vai trò chính |
|---|---|
| `configs/` | Chứa `experiment_config.yaml` — nơi tập trung toàn bộ đường dẫn, seed ngẫu nhiên, tỷ lệ chia tập và lưới siêu tham số. |
| `data/raw/` | Chứa tệp dữ liệu thô `power645.jsonl` tải từ kho mở `vietvudanh/vietlott-data`. |
| `data/processed/` | Chứa dữ liệu đã làm sạch (`mega645_clean.csv`) và ma trận nhãn nhị phân `T × 45` (`mega645_labels.npz`). |
| `src/` | Toàn bộ mã nguồn thư viện cốt lõi, chia theo chức năng (`data/`, `features/`, `evaluation/`, `models/`). |
| `scripts/` | Các kịch bản chạy thực nghiệm cho từng giai đoạn (`run_phase1_data.py` … `run_phase5_summary.py` và `run_all.py`). |
| `tests/` | Bộ kiểm thử tự động `pytest`, đặc biệt có bài test chống rò rỉ dữ liệu tương lai (zero data leakage). |
| `results/` | Lưu toàn bộ bảng kết quả `.csv`, báo cáo `.json`, dự đoán `.npz` và biểu đồ `.png` của từng giai đoạn. |
| `notebooks/` | Notebook `01_eda_mega645.ipynb` phục vụ phân tích khám phá dữ liệu (EDA) và kiểm định $\chi^2$, tự tương quan. |

---

## 3. Chi tiết từng tệp mã nguồn & nhiệm vụ các hàm chính

### 3.1. Cấu hình & Hằng số toán học — `src/config.py`
- **`N_NUMBERS = 45`, `K_DRAWN = 6`, `UNIFORM_PROB = 6/45`**: Thông số cơ bản của Mega 6/45.
- **`THEORETICAL_AVG_HITS_AT_6 = 0.80`**: Kỳ vọng số bóng trùng khi chọn ngẫu nhiên 6 bóng (phân phối siêu bội).
- **`THEORETICAL_HIT_RATE_GE_3 ≈ 2.3834%`**: Xác suất lý thuyết trúng từ 3 bóng trở lên (tính bởi `_compute_theoretical_hit_rate_ge_3()`).
- **`THEORETICAL_UNIFORM_LOG_LOSS ≈ 0.392674`** và **`THEORETICAL_UNIFORM_BRIER ≈ 0.115556`**: Ngưỡng lỗi chuẩn khi dự đoán đều `6/45`.
- **`load_config()` / `resolve_path()`**: Đọc `configs/experiment_config.yaml` và quy đổi đường dẫn tương đối về thư mục gốc dự án.

### 3.2. Thu thập & Tiền xử lý dữ liệu (GĐ 1)
- **`src/data/fetch.py`**:
  - `sha256_file()`: Tính mã băm SHA-256 bằng vòng lặp `while` đọc từng khối 64KB để kiểm tra tính toàn vẹn tệp.
  - `fetch_github_jsonl()`: Tải dữ liệu thô từ GitHub và chuẩn hóa dấu xuống dòng.
  - `cross_check_vietlott_official()`: Đối soát chỉ đọc kỳ mới nhất trên `vietlott.vn` để xác nhận dữ liệu GitHub là chính xác.
  - `load_raw_jsonl()`: Đọc từng dòng JSON thành danh sách dictionary.
- **`src/data/preprocess.py`**:
  - `validate_record()`: Kiểm tra mỗi kỳ quay phải có mã kỳ dương, ngày hợp lệ, đúng 6 số nguyên phân biệt từ 1 đến 45.
  - `encode_binary_labels()`: Chuyển 6 số kết quả mỗi kỳ thành vector nhị phân 45 chiều (cột `j` là bóng số `j + 1`, tổng mỗi hàng luôn bằng 6).
  - `clean_and_audit()`: Loại bỏ bản ghi lỗi/trùng (giữ bản ghi cập nhật mới nhất `keep="last"`), sắp xếp tăng dần theo thời gian, kiểm tra kỳ bị thiếu và tính thống kê mô tả cho EDA.
  - `load_processed_dataset()`: Nạp lại bảng CSV sạch và ma trận nhãn `T × 45` cho các giai đoạn sau.

### 3.3. Khung chia tập & Độ đo đánh giá (GĐ 2)
- **`src/evaluation/split.py`**:
  - `ChronologicalSplit` & `create_chronological_split()`: Chia tuần tự 75% Train (`1.049` kỳ) / 10% Val (`140` kỳ) / 15% Test (`210` kỳ), **không xáo trộn ngẫu nhiên**.
  - Lưu ý quan trọng: 100 kỳ đầu tiên (`min_history = 100`) dùng làm vùng khởi động lịch sử (burn-in), nên mọi mô hình đều được chấm điểm thống nhất trên **949 kỳ Train / 140 kỳ Val / 210 kỳ Test**.
- **`src/evaluation/metrics.py`**:
  - `select_top_k()`: Chọn 6 bóng có xác suất cao nhất mỗi kỳ, dùng khóa phụ ngẫu nhiên cố định seed (`np.lexsort`) để phá đồng hạng công bằng (tránh trường hợp xác suất bằng nhau bị luôn chọn 6 bóng `01..06`).
  - `compute_hits_per_draw()`: Đếm số bóng trúng trong Top-6 ở từng kỳ.
  - `compute_draw_log_losses()` / `compute_log_loss()`: Tính Binary Cross-Entropy (cắt chặn bằng `eps = 1e-15` để tránh `log(0)`).
  - `compute_brier_score()`: Tính sai số bình phương trung bình `(p - y)^2`.
  - `bootstrap_ci()`: Tính khoảng tin cậy 95% bằng phương pháp lấy mẫu lặp lại Bootstrap.
  - `evaluate_predictions()`: Gom toàn bộ các độ đo thành 1 dictionary thống nhất.
- **`src/evaluation/pipeline.py`**:
  - `evaluate_model_splits()`: Chấm điểm 1 mô hình trên cả 3 tập Train / Val / Test và tính độ chênh lệch quá khớp (`Test Log Loss - Train Log Loss`).
  - `save_prediction_artifact()`: Lưu 3 ma trận xác suất `p_train_ml` (`949×45`), `p_val` (`140×45`), `p_test` (`210×45`) vào tệp `.npz` để Giai đoạn 4 và 5 dùng lại.
  - `persist_phase_results()`: Xuất bảng tổng hợp `.csv` và báo cáo chi tiết `.json`.

### 3.4. Trích xuất 228 đặc trưng nhân quả (GĐ 3)
- **`src/features/builder.py`**:
  - `build_causal_features()`: Tạo 228 đặc trưng cho kỳ $t$ **chỉ từ các kỳ $0 \dots t-1$**:
    1. **Tần suất trượt (180 đặc trưng)**: Dùng mảng cộng dồn `prefix_counts` để tính tỷ lệ xuất hiện của 45 bóng trong 10, 30, 50 và 100 kỳ liền trước.
    2. **Độ trễ xuất hiện — Recency/Gap (45 đặc trưng)**: Duyệt tuần tự theo thời gian; luôn **ghi nhận độ trễ trước** khi cập nhật kết quả kỳ $t$ để tuyệt đối không rò rỉ dữ liệu.
    3. **Tổng hợp kỳ liền trước $t-1$ (3 đặc trưng)**: Tổng 6 số, tỷ lệ số chẵn, tỷ lệ số nhỏ (01–22) của kỳ $t-1$.
  - `FeatureDataset.get_ml_splits()`: Cắt thành `(X_train, y_train)`, `(X_val, y_val)`, `(X_test, y_test)` và kiểm tra chắc chắn không có `NaN`/`Inf`.

### 3.5. Các họ mô hình
- **`src/models/base.py`**: Lớp cha trừu tượng `BaseLotteryModel` quy định giao diện chung và hàm `_validate_probs()` kiểm tra xác suất hợp lệ.
- **`src/models/baseline.py`**: `UniformRandomBaseline` dự đoán hằng số `6/45` và chạy mô phỏng Monte Carlo 1.000 lượt để đo độ dao động tự nhiên trên tập hữu hạn.
- **`src/models/probabilistic.py`**:
  - `SmoothedFrequencyModel`: Tần suất lịch sử làm mượt Dirichlet $p_i = (c_i + \alpha) / (N + 7.5\alpha)$, hỗ trợ cả chế độ `static` (học cố định trên Train) và `expanding` (cập nhật cuốn chiếu theo từng kỳ $1 \dots t-1$).
  - `FirstOrderMarkovModel`: Ma trận chuyển tiếp $45 \times 45$ có làm mượt Dirichlet, hỗ trợ `static` và `expanding`.
- **`src/models/ml_models.py`**:
  - `OneVsRestLogisticModel`: Pipeline gồm `StandardScaler` (chỉ fit trên Train) + 45 bộ Logistic Regression.
  - `OneVsRestRandomForestModel`: 45 bộ Random Forest độc lập (1 rừng cho mỗi quả bóng), chạy song song bằng `joblib.Parallel`.
  - `MultiLabelLightGBMModel`: 45 bộ LightGBM nhị phân chạy song song trên CPU.
- **`src/models/dl_models.py` (GĐ 3B — PyTorch trên CPU)**:
  - `build_causal_sequence_windows()`: Cắt cửa sổ $W$ kỳ quay liền trước `(W, 45)` cho kỳ $t$ từ `y_all[t-W : t]`, đảm bảo tuyệt đối không nhìn kỳ $t$ trở về sau.
  - `compute_prior_logit_bias()`: Khởi tạo bias lớp đầu ra bằng $\ln(p/(1-p)) \approx -1.8718$ tính từ tập Train giúp mạng bắt đầu hiệu chuẩn ngay từ epoch đầu tiên.
  - `SequenceLSTMModel` (`SequenceLSTMNet`): `LSTM(45 -> H)` lấy trạng thái bước cuối -> `Dropout` -> `Linear(H -> 45)`, huấn luyện bằng `BCEWithLogitsLoss`, `AdamW`, `clip_grad_norm_` và `EarlyStopping` theo Val Log Loss.
  - `TabularMLPModel` (`TabularMLPNet`): Nhận đúng 228 đặc trưng nhân quả (chuẩn hóa `StandardScaler` chỉ fit trên Train), đi qua `Linear -> LayerNorm -> ReLU -> Dropout -> Linear(..., 45)`.
  - `scripts/run_phase3b_dl.py`: Dò lưới siêu tham số gọn trên CPU, huấn luyện lại cấu hình thắng cuộc của LSTM và MLP trên 3 seed `[42, 102, 202]` (lưu trung bình xác suất vào `.npz`), kèm 2 bản đối chứng quá khớp không điều chuẩn (`dropout=0, weight_decay=0`, 120 epochs).
- **`src/models/ensemble.py` (GĐ 4 — Soft Voting & Stacking)**:
  - `compute_weighted_average_probs()`: Tính trung bình có trọng số các ma trận xác suất `(N, 45)`.
  - `optimize_soft_voting_weights()`: Dùng `scipy.optimize.minimize(..., method="SLSQP")` đa điểm khởi tạo để tìm trọng số không âm ($\sum w_m = 1$) cực tiểu hóa **Val Log Loss**.
  - `BallLevelStackingModel`: Huấn luyện `LogisticRegression` (phạt L2) **hoàn toàn trên tập Validation** (trải phẳng `140 kỳ × 45 bóng = 6.300 mẫu` với $M$ đầu vào), chọn siêu tham số `C` bằng `TimeSeriesSplit(5)` theo kỳ quay, so sánh hai không gian đầu vào: xác suất (`probability`) và log-odds (`logit`).
  - `scripts/run_phase4_ensemble.py`: Chạy 2 tổ hợp (`All 9 Base` và `Top-3 Diverse` chọn theo Val Log Loss), lưu trọng số & ma trận tương quan vào `phase4_weights_and_meta.json` và vẽ 3 biểu đồ phân tích.
- **`src/evaluation/statistics.py` & `scripts/run_phase5_summary.py` (GĐ 5 — Tổng hợp & Kiểm định)**:
  - `holm_bonferroni_correction()`: Hiệu chỉnh đa kiểm định Holm-Bonferroni kiểm soát sai lầm loại I khi so sánh đồng thời 17 mô hình.
  - `paired_bootstrap_mean_diff()` & `test_model_vs_uniform_on_test()`: Tính Paired Bootstrap 5.000 lần, kiểm định Wilcoxon signed-rank và paired t-test trên hiệu số Log Loss và Hits@6 của 210 kỳ Test so với mốc đều `p = 6/45`.
  - `scripts/run_phase5_summary.py`: Tổng hợp `master_benchmark.csv/.md`, `statistical_significance.csv/.json` và xuất 4 biểu đồ 300 DPI (`01_master_logloss_comparison.png` → `04_calibration_and_prob_distribution.png`).
  - `scripts/run_all.py`: Chạy tự động toàn bộ các giai đoạn trên CPU và đo thời gian từng bước.

---

## 4. Các câu hỏi thường gặp khi bảo vệ đồ án

1. **Tại sao không dùng Accuracy để đánh giá?**
   Vì mỗi kỳ chỉ có 6/45 nhãn là `1` (13,3%) và 39/45 nhãn là `0` (86,7%). Một mô hình "lười" luôn đoán toàn số 0 vẫn đạt Accuracy = 86,7% nhưng vô nghĩa. Vì vậy đồ án dùng **Log Loss**, **Brier Score**, **Average Hits@6** và **Hit Rate >= 3**.
2. **Làm sao chứng minh không có rò rỉ dữ liệu (Data Leakage)?**
   - Chia tập theo trình tự thời gian nghiêm ngặt, không dùng `train_test_split(..., shuffle=True)`.
   - `StandardScaler` chỉ `fit` trên tập Train rồi `transform` trên Val và Test.
   - Tệp `tests/test_feature_leakage.py` chủ động làm hỏng (ghi đè) dữ liệu từ kỳ $t$ trở về tương lai và khẳng định đặc trưng lẫn dự đoán tại kỳ $t$ vẫn giống hệt nhau từng bit.
3. **Tại sao kết quả các mô hình đã tinh chỉnh đều xấp xỉ mốc ngẫu nhiên đều (`Log Loss ≈ 0.39267`)?**
   Vì dữ liệu Vietlott Mega 6/45 thực tế rất gần nhiễu trắng độc lập đồng phân phối (i.i.d.). Khi mô hình bị thả lỏng (bản *Overfit Diagnostic*), nó học thuộc lòng nhiễu tập Train (Train Log Loss rất thấp) nhưng bị vỡ trận nặng trên tập Test. Ngược lại, khi được điều chuẩn tốt trên tập Validation, mô hình tự động co xác suất về gần `6/45` — đây là bằng chứng cho thấy quy trình chống quá khớp hoạt động đúng bản chất khoa học.
