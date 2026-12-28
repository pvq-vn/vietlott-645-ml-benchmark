# Báo cáo Nghiên cứu Giai đoạn 4C (Phase 4C): Khảo sát 105 Mô hình GBDT × Cửa sổ Trượt → Top-15 Nhân quả → Tổ hợp $C_{15}^3$ → Top-12 Voting

- **Bộ dữ liệu:** Vietlott Mega 6/45 sạch gồm **1.404 kỳ quay** (`#00198` ngày `2017-10-25` → `#01601` ngày `2026-12-13`), nguồn `data/processed/mega645_labels.npz`.
- **Khung thời gian thực nghiệm chính (Phase 4C):**
  - **Vùng khởi động ma trận điểm lịch sử (Warm-up):** 60 kỳ quay (`#01442` → `#01501`, chỉ số `1244..1303`) — dùng làm vùng thí nghiệm Pilot Bước 1 (50 kỳ `#01452–#01501`) và tích lũy ma trận lịch sử trước kỳ `#01502`.
  - **Vùng đánh giá chính (Target Eval — trùng khớp tuyệt đối Phase 4B):** 100 kỳ quay cuối (`#01502` → `#01601`, chỉ số `1304..1403`, mỗi chiến lược chốt 6 số/kỳ = **600 lượt dự báo**).
  - **Vùng kiểm chứng ngoại cửa sổ độc lập (Out-of-Window Stress Test):** 200 kỳ quay liền trước vùng warm-up (`#01242` → `#01441`, chỉ số `1044..1243`, **1.200 lượt dự báo/mô hình**) để kiểm tra tính bền vững ngoài mẫu.
- **Mốc chuẩn ngẫu nhiên đều (Uniform Baseline):**
  - Top-6 Hit Precision: $p_0 = 6/45 = \mathbf{13{,}3333\%}$ (`Avg Hits@6 = 0,8000`, `Hit Rate >= 3 = 2,3834%`).
  - Top-12 Recall ($\text{số bóng trúng trong Top-12} / 6$): $12/45 = \mathbf{26{,}6667\%}$.
  - Binary Log Loss (Entropy đều): $\mathbf{0{,}392674}$.
- **Kỷ luật chống rò rỉ dữ liệu:** 0% Data Leakage, đã kiểm toán **bit-identical** trên file cache `.npz` (`max_abs_diff = 0.00e+00` với XGBoost; `6.74e-09` với LightGBM do ép kiểu lưu trữ `float32`) và bằng **40/40 unit tests pass** (`pytest`).

---

## 1. Tóm tắt Điều hành — Trả lời thẳng 4 Câu hỏi Nghiên cứu

1. **Cửa sổ `20–60` có thực sự tốt hơn `1–20` trên dữ liệu sạch không?**
   - **Không có bằng chứng cải tiến bền vững, dù có chênh lệch cục bộ nhỏ ở chế độ `moderate`.**
   - Ở **Pilot 50 kỳ** (`#01452–#01501`), Cách hiểu A (`Feature Lookback W`) cho thấy dải `20–60` cao hơn `1–20` (`14,28%` vs `13,24%`, `+1,04` điểm %, Log Loss `0,39275` vs `0,39381`), khớp với cảm quan ban đầu của giảng viên.
   - Tuy nhiên, khi mở rộng sang **100 kỳ đánh giá chính** (`#01502–#01601`), chênh lệch co hẹp mạnh chỉ còn `+0,30` điểm % ở chế độ `moderate` (`21–60`: `14,21%` vs `1–20`: `13,91%`, Log Loss `0,39416` vs `0,39403`), và thậm chí **đảo chiều** ở chế độ điều chuẩn mạnh `strong` (`1–20`: `13,62%` > `21–60`: `13,52%`).
   - Quan trọng hơn: ở phép **kiểm chứng ngoại cửa sổ 200 kỳ trước đó** (`#01242–#01441`), chính 3 mô hình trung tâm dải `20–60` là `XGBoost_W30`, `LightGBM_W30` (từng đạt `17,17%` ở kỳ `#01502–#01601`) và `CatBoost_W30` lần lượt rơi về **`12,50%`**, **`12,92%`** và **`13,33%`** (trung bình **`12,92%`** trên 3.600 dự báo — thấp hơn nhẹ so với mốc đều `13,33%`).

2. **Pipeline `105 model → Top-15 → 455 tổ hợp → Top-12 Voting → Top-6` (và các cải tiến) có tạo ra lợi thế thực sự ngoài mẫu so với mốc `13,33%` và Phase 4B không?**
   - **Có điểm số cao hơn Phase 4B trên lát cắt `#01502–#01601` (`14,5%–16,3%` vs `11,0%–12,8%`), NHƯNG KHÔNG chứng minh được lợi thế thống kê thực sự vượt mốc ngẫu nhiên đều `13,33%`.**
   - Trong toàn bộ **30 chiến lược nhân quả chuẩn** (gồm 105-Pool `full_1_60`, 75-Pool `21–60`, Cross-Family 5/5/5, Diversity MMR, các hàm tie-break và đối chứng `Expanding`), **0/30 chiến lược vượt mốc `13,33%` có ý nghĩa thống kê sau hiệu chỉnh đa kiểm định Holm-Bonferroni** (tất cả 30 chiến lược đều có `p_binom_holm = 1,0000` và `p_boot_holm = 1,0000`).
   - **Không một chiến lược nào vượt được Entropy lý thuyết `0,392674` về Log Loss** (Log Loss tốt nhất là `0,39280` — vẫn cao hơn mốc đều `+0,00012`).
   - Trên kiểm chứng tách đôi **50/50 chống Data Snooping**, chiến lược thắng trên 50 kỳ đầu (`Cross-Family 5/5/5 -> Best 1X+1L+1C Triplet`, `17,67%`) suy giảm `-3,00` điểm % xuống **`14,67%`** (`p = 0,4966`) ở 105-Pool và giảm `-4,33` điểm % về đúng **`13,33%`** (`p = 1,0000`) ở 75-Pool trên 50 kỳ sau độc lập. Ở cấp độ 455 bộ ba cố định từ Warm-up Top-15, tương quan phong độ giữa 50 kỳ đầu và 50 kỳ sau là **`r = -0,097`** (hoàn toàn không duy trì phong độ).
   - Sự chênh lệch giữa Phase 4C (`14,13%` trung bình 105 model) và Phase 4B (`11,76%` trung bình 7 model) trên cùng 100 kỳ `#01502–#01601` đến từ **sự khác biệt kiến trúc (`pooled_ball` vs `45-OvR`) gặp đúng dao động cục bộ ngắn hạn** của 100 kỳ này (mục 3.4 phân tích chi tiết), không phải tín hiệu dự báo dài hạn.

3. **Cơ chế nào (chọn Top-15, ma trận đa dạng, tie-break) hoạt động ổn định nhất?**
   - **Chọn Top-15 & Ma trận đa dạng:** Các cửa sổ liền kề cùng họ có độ trùng Top-12 rất cao (`Jaccard = 0,469` ở `moderate` và `0,563` ở `strong`, so với `0,306` và `0,241` giữa các họ khác nhau). Ép cân bằng họ **`Cross-Family Quota (5 XGB + 5 LGBM + 5 CatBoost)`** giảm độ trùng Top-15 xuống thấp nhất (`0,326`), cho Log Loss tốt nhất trong toàn bộ các biến thể (`0,39280`–`0,39285`) và tránh hiện tượng 1 họ độc chiếm danh sách Top-15. So sánh trực tiếp giữa lọc từ **105-Pool (`full_1_60`)** và **75-Pool (`21–60`)** cho kết quả gần như tương đương (`Top-1 Triplet`: `15,33%` vs `15,67%`; `All-455`: `15,00%` vs `15,83%`), vì ma trận điểm lịch sử ở `L ≥ 30` vốn đã tự động loại dần 79%–90% mô hình dải `1–20`.
   - **Tiêu chí lịch sử:** `Neg Log Loss` và `Top-12 Hits (L=30..50)` cho Log Loss ổn định nhất (`0,39276`–`0,39313`); `ExpDecay (0,92)` bám sát dao động gần đây nhưng tăng độ biến động.
   - **Phá đồng hạng (Tie-break):** **`History-Weighted Probs`** (`15,33%–16,00%`, trung bình `15,60%`) và **`Mean Probs`** (`15,00%–16,00%`, trung bình `15,57%`) ổn định hơn rõ rệt so với `Borda Rank` (`14,00%–15,33%`), `Weighted Borda` (`13,67%–15,17%`) và `Historical Ball Matrix` (`12,83%–15,00%` — việc trộn thêm tần suất biên của bóng kéo độ chính xác tụt xuống giống hiệu ứng `Hot` ở Phase 4B).

4. **Giải thích định lượng nguồn gốc các con số `16%–20%+`:**
   - Thí nghiệm đối chứng trên **40 thế giới Nhiễu thuần giả lập** (105 mô hình chọn Top-12 hoàn toàn ngẫu nhiên, 0% tín hiệu) chạy qua **y hệt pipeline `105 → Top-15 → 455 tổ hợp`** đã chứng minh kết quả mang tính quyết định: **ở mọi độ dài cửa sổ đánh giá (`T = 100, 50, 30`), `Max(455 tổ hợp)` trên NHIỄU THUẦN ĐỀU CAO HƠN cả trên dữ liệu Mega 6/45 thật!**
     - `T = 100` kỳ: Nhiễu thuần đạt `Max(455) = 16,95%` (Top-15 nhân quả, **97,5%** khả năng ≥ `16%`) và **`18,91%`** (Top-15 in-sample, **100%** ≥ `17%`); dữ liệu thật lần lượt là `16,50%` và `18,83%`.
     - `T = 50` kỳ: Nhiễu thuần đạt **`18,56%`** (nhân quả) và **`21,42%`** (in-sample, **100%** ≥ `20%`); dữ liệu thật là `18,00%` và `19,00%`.
     - `T = 30` kỳ: Nhiễu thuần đạt **`20,26%`** (nhân quả, **65%** ≥ `20%`) và **`23,94%`** (in-sample, **100%** ≥ `20%`); dữ liệu thật là `19,44%` và `20,00%`.
   - Do đó, các mức `16%–20%+` được lý giải hoàn toàn bởi **4 cơ chế thống kê cộng hưởng**: (i) **Thiên lệch chọn lọc đa kiểm định (*Selection Bias*)** khi quét cực đại trên 105 mô hình và 455 tổ hợp, (ii) **Rò rỉ chọn Top-15 trên cùng cửa sổ đánh giá (*In-Sample Top-15 Bias*)** làm phình ngay cả giá trị trung bình của 455 bộ ba nhiễu từ `13,22%` lên `15,78%–17,97%`, (iii) **Phương sai cỡ mẫu ngắn** ($T = 30$ có sai số chuẩn $\pm 2{,}53\%$), và (iv) **Nguy cơ nhầm định nghĩa tỷ lệ trúng** nếu so sánh nhầm với `Top-12 Recall` (vốn có mốc ngẫu nhiên là **`26,67%`**, gấp đôi `13,33%`).

---

## 2. Thiết kế Thực nghiệm, Benchmark Tốc độ CPU & Kiến trúc `pooled_ball` vs `45-OvR`

### 2.1. Benchmark tốc độ CPU & Lý do chọn `pooled_ball`
Môi trường thực nghiệm: **CPU Intel 16 luồng, không GPU** (`xgboost 3.5.0`, `lightgbm 4.7.0`, `catboost 1.2.10`). Kết quả đo tốc độ 1 bước `fit + predict` cho cả 45 bóng (tệp `phase4c_speed_benchmark.csv`) và thời gian ước lượng cho toàn kho `35 cửa sổ × 160 kỳ = 5.600 lần fit/họ` trên 14 tiến trình song song:

| Kiến trúc & Cách hiểu | Họ GBDT | 1 lần fit+predict (giây) | Ước lượng `35W × 160 kỳ` (14 workers) | Tổng 3 họ (1 chế độ reg) |
|---|---|---:|---:|---:|
| Cách hiểu B (`Sliding Train W=30`) — **`45-OvR`** | XGBoost / LightGBM / CatBoost | `7,98` / `1,21` / `21,97` | `53,2` / `8,0` / `146,4` phút | **~207,7 phút (3,46 giờ)** |
| Cách hiểu A (`Lookback W=30, N=400`) — **`45-OvR`** | XGBoost / LightGBM / CatBoost | `10,39` / `2,32` / `18,23` | `69,3` / `15,4` / `121,6` phút | **~206,3 phút (3,44 giờ)** |
| Cách hiểu A (`Lookback W=30, N=200`) — **`pooled_ball`** | XGBoost / LightGBM / CatBoost | `0,53` / `0,31` / `0,56` | `3,6` / `2,1` / `3,8` phút | **~9,4 phút (nhanh hơn 22×)** |

**Thời gian chạy thực tế toàn bộ Bước 2–5 trên CPU (`scripts/run_phase4c_research.py`):**
- Kho 105 mô hình `moderate` (`160` kỳ): **`544,19 giây` (~9,07 phút)**.
- Kho 105 mô hình `strong` (`160` kỳ): **`427,51 giây` (~7,13 phút)**.
- 3 mô hình đối chứng `Expanding` (`100` kỳ): `120,90 giây` (`moderate`) và `87,49 giây` (`strong`).
- Tổng toàn bộ pipeline (huấn luyện + lưu cache `.npz` + 50 cấu hình ablation + 30 chiến lược nhân quả + 40 thế giới Monte Carlo + vẽ 3 biểu đồ 300 DPI): **`2.161,74 giây` (~36,0 phút)**; khi chạy lại phân tích bằng cờ `--use-cache` chỉ tốn vài chục giây.

### 2.2. Giải thích rõ sự khác biệt giữa `pooled_ball` (Phase 4C) và `45-OvR` (Phase 3 / Phase 4B)
Đây là điểm kiến trúc quan trọng để lý giải vì sao hành vi của GBDT ở Phase 4C khác rõ rệt so với Phase 3 và Phase 4B:

| Tiêu chí | Kiến trúc `45-OvR` (Phase 3 & Phase 4B) | Kiến trúc `pooled_ball` (Phase 4C) |
|---|---|---|
| **Số mô hình GBDT cho mỗi kỳ** | **45 cây độc lập** (mỗi bóng $b \in \{1..45\}$ có 1 bộ cây nhị phân riêng). | **1 mô hình GBDT dùng chung** cho cả 45 bóng (mỗi mẫu huấn luyện là cặp `(kỳ s, bóng b)`). |
| **Kích thước tập huấn luyện mỗi bước** | `(N_train, 228)` — mỗi mô hình chỉ thấy khoảng `1.200` dòng (cấp kỳ) với ~160 mẫu dương. | `(N_train × 45, 14)` — với `N_train = 200` kỳ có ngay **`9.000` dòng** (`1.200` mẫu dương, gấp **7,5×** số mẫu dương/cây). |
| **Bộ đặc trưng đầu vào** | **228 đặc trưng toàn cục** đa thang thời gian (`W = 5, 10, 20, 50, 100`, tần suất, độ gan, bộ 6 kỳ trước...). | **14 đặc trưng tương đối cấp từng bóng theo đúng cửa sổ trượt $W$**: tần suất $W$, tần suất $W/2$, $W/4$, momentum ngắn/dài, trung bình suy giảm mũ theo $W$, độ gan cắt theo $W$, trạng thái `lag-1`, `lag-2`, độ nâng đồng xuất hiện (`co-occurrence lift` trong $W$ kỳ với 6 bóng kỳ $t-1$), tổng/chẵn/nhỏ của kỳ $t-1$, `ball_id_norm` và `parity_zone`. |
| **Cơ chế học & Thiên lệch** | Mỗi cây có thể học **xác suất tiên nghiệm riêng của từng bóng** (bóng nào lịch sử ra nhiều → xác suất cao đều đặn) ⇒ 5/7 mô hình ở Phase 4B dễ đồng thuận vào cùng một nhóm bóng `Hot` dài hạn. | Chia sẻ cùng luật quyết định trên 45 bóng theo trạng thái trượt $W$ kỳ gần nhất (`freq_w`, `cooc_lift`, `ball_id`, `lag1`). Do chỉ huấn luyện trên `200` kỳ gần nhất nên nhạy hơn với dao động ngắn hạn nhưng tốc độ nhanh gấp **20×–70×** để chạy được 105 mô hình. |

### 2.3. Thiết kế 35 cửa sổ trượt (`full_1_60`) và Kiểm toán Chống rò rỉ dữ liệu
- **35 cửa sổ trượt (`full_1_60`):**
  - **10 cửa sổ thuộc dải `1–20`:** `[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]` (30 mô hình = `28,57%` kho).
  - **25 cửa sổ thuộc dải `21–60`:** `[21, 22, 23, 24, 25, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 55, 56, 58, 59, 60]` (75 mô hình = `71,43%` kho).
- **2 chế độ điều chuẩn song song:**
  - `moderate` (điều chuẩn vừa phải để tạo xếp hạng Top-12 đa dạng): `max_depth=3`, `n_estimators/iterations=55–60`, `lr=0,04–0,05`, `reg_lambda=10–15`, `subsample/colsample=0,8`.
  - `strong` (điều chuẩn mạnh tương đương LightGBM Tuned Phase 3): `max_depth=2–3`, `n_estimators/iterations=45`, `lr=0,01`, `reg_lambda=50`, `min_child=30–60`.
- **Kiểm toán chống rò rỉ dữ liệu *bit-identical* trên file `.npz` đã lưu:**
  - So sánh trực tiếp vector xác suất đọc từ `phase4c_105models_A_full_1_60_moderate.npz` với phép gọi cô lập `fit_predict_single_gbdt_window_step(y_all[:t])` (cắt bỏ hoàn toàn nhãn từ kỳ `t` trở đi):
    - Kỳ `#01502` (`t = 1304`): `XGBoost_W30` `max_abs_diff = 0.00e+00`, `LightGBM_W30` `max_abs_diff = 6.74e-09`.
    - Kỳ `#01552` (`t = 1354`): `XGBoost_W30` `max_abs_diff = 0.00e+00`, `LightGBM_W30` `max_abs_diff = 7.15e-09`.
  - Sai khác `~7e-9` hoàn toàn là sai số làm tròn khi lưu cache ở định dạng `float32` thay vì `float64`. Toàn bộ bộ test nhân quả trong `tests/test_phase4c.py` (sửa loạn nhãn `Y[t:]` và kiểm tra đầu ra đặc trưng, GBDT, Top-15 và chốt Top-6 không đổi từng bit) đều pass 100%.

---

## 3. Kết quả Bước 1 (Pilot `1–20` vs `20–60`) và Bước 2 (105 Mô hình trên 100 Kỳ chính & Kiểm chứng Ngoại cửa sổ)

### 3.1. Kết quả Pilot Bước 1 trên 50 kỳ Warm-up (`#01452–#01501`) — Lý do chọn Cách hiểu A và loại Cách hiểu B
Thí nghiệm Pilot khảo sát 12 mốc cửa sổ (6 mốc `1–20`: `{2, 5, 8, 10, 15, 20}` và 6 mốc `20–60`: `{25, 30, 35, 40, 50, 60}`) × 3 họ GBDT cho cả Cách hiểu A, Cách hiểu B và 3 mô hình đối chứng `Expanding` (`phase4c_pilot_results.csv`):

| Cách hiểu & Dải cửa sổ | Số mô hình | Mean Top-6 Precision (%) | Max Top-6 Precision (%) | Mean Top-12 Recall (%) | Mean Log Loss | Nhận xét chính |
|---|---:|---:|---:|---:|---:|---|
| **Cách hiểu A** (`Feature Lookback W`) — `1–20` | 18 | `13,24%` | `16,00%` | `27,96%` | `0,39381` | Sát mốc ngẫu nhiên đều `13,33%` |
| **Cách hiểu A** (`Feature Lookback W`) — `20–60` | 18 | **`14,28%`** | **`16,67%`** | **`29,61%`** | **`0,39275`** | Cao hơn `1–20` (`+1,04` pp), LL tốt nhất |
| Cách hiểu B (`Sliding Train W`) — `1–20` | 18 | `11,94%` | `14,00%` | `25,80%` | `0,40607` | Quá khớp nặng do cỡ mẫu train quá bé (`90–900` dòng) |
| Cách hiểu B (`Sliding Train W`) — `20–60` | 18 | `12,80%` | `15,67%` | `26,26%` | `0,39781` | Vẫn thua mốc đều `13,33%` và kém Cách hiểu A |
| **Đối chứng `Expanding`** (toàn lịch sử, đa thang) | 3 | **`14,67%`** | `16,33%` | `29,22%` | `0,39300` | Cao hơn cả trung bình `20–60` ở Pilot |

- **Lý do loại Cách hiểu B:** Khi chỉ huấn luyện GBDT trên đúng $W$ kỳ gần nhất (`W ∈ [2, 60]`), tập train chỉ có $45W \in [90, 2.700]$ mẫu bóng với nhiễu nhãn cực lớn, khiến Log Loss vọt lên `0,40607` (`1–20`) và `0,39781` (`20–60`), đồng thời Top-6 Precision đều dưới mốc ngẫu nhiên (`11,94%` và `12,80%`).
- Do đó, **Cách hiểu A (`Feature Lookback W`, `N_train = 200`, `pooled_ball`)** được chốt cho Bước 2–5, kèm theo 3 mô hình `Expanding` làm đối chứng bắt buộc.

![Pilot và đối chiếu dải cửa sổ 1-20 vs 20-60](phase4c_01_pilot_windows_1_20_vs_20_60.png)

### 3.2. Kết quả 105 mô hình đơn lẻ & 3 mô hình `Expanding` trên 100 kỳ đánh giá chính (`#01502–#01601`)
Tổng hợp từ `phase4c_eval100_band_comparison.csv`, `phase4c_105models_summary.csv` và `phase4c_expanding_ref_summary.csv`:

| Nhóm mô hình (100 kỳ `#01502–#01601`) | Số mô hình | Mean Top-6 Prec (%) | Max Top-6 Prec (%) | Min Top-6 Prec (%) | Mean Top-12 Recall (%) | Mean Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| **105-Pool `moderate` — Toàn kho** | 105 | `14,13%` | `17,17%` (`LightGBM_W30`) | `10,67%` (`CatBoost_W60`) | `27,64%` | `0,39412` |
| ↳ Dải `1–20` (`moderate`) | 30 | `13,91%` | `15,33%` (`CatBoost_W16`) | `11,50%` | `27,57%` | `0,39403` |
| ↳ Dải `21–60` (`moderate`) | 75 | **`14,21%`** | **`17,17%`** (`LightGBM_W30`) | `10,67%` | `27,67%` | `0,39416` |
| **105-Pool `strong` — Toàn kho** | 105 | `13,55%` | `16,17%` (`LightGBM_W23`) | `11,33%` (`CatBoost_W44`) | `27,16%` | `0,44166`* |
| ↳ Dải `1–20` (`strong`) | 30 | **`13,62%`** | `15,33%` (`XGBoost_W08`) | `12,00%` | `27,38%` | `0,44161`* |
| ↳ Dải `21–60` (`strong`) | 75 | `13,52%` | `16,17%` (`LightGBM_W23`) | `11,33%` | `27,07%` | `0,44168`* |
| **Đối chứng `Expanding` (`moderate`) — 3 họ** | 3 | `13,39%` | `14,17%` (`CatBoost_Exp`) | `12,67%` (`XGB_Exp`) | `28,17%` | `0,39350` |
| ↳ `Expanding` 3-Family Ensemble (`moderate`) | 1 | `13,50%` (`81/600`) | — | — | `28,67%` | `0,39303` |
| **Đối chứng `Expanding` (`strong`) — 3 họ** | 3 | `12,72%` | `13,17%` (`XGB`/`LGBM`) | `11,83%` (`CatBoost`) | `25,44%` | `0,43892`* |

*\*Ghi chú kỹ thuật minh bạch về chế độ `strong`:* Với `XGBoost` và `LightGBM`, chế độ `strong` hiệu chuẩn rất tốt (`LL = 0,3926–0,3928`, sát ngưỡng đều `0,39267`). Riêng `CatBoost` mặc định khởi tạo biên thô ở `0,0` ($p = 0{,}50$) thay vì $\operatorname{logit}(6/45) = -1{,}872$; do đó với cấu hình `strong` quá ít bước (`iterations = 45, lr = 0,01`), xác suất dự báo của CatBoost chưa kịp hội tụ về `0,1333`, làm Log Loss riêng của CatBoost ở mức `~0,539` (kéo trung bình `strong` lên `0,4417`). Ở chế độ `moderate` (`iterations = 55, lr = 0,05`), CatBoost hội tụ hoàn chỉnh (`LL = 0,3947–0,3952`).

**Nhận xét quan trọng về `1–20` vs `21–60` trên 100 kỳ chính:**
- Khi chuyển từ 50 kỳ Pilot sang 100 kỳ đánh giá chính, lợi thế của `21–60` so với `1–20` thu hẹp từ `+1,04` điểm % xuống còn **`+0,30` điểm %** ở `moderate` (`14,21%` vs `13,91%`) và **đảo dấu thành `-0,10` điểm %** ở `strong` (`13,52%` vs `13,62%`).
- `Max` của dải `21–60` cao hơn `1–20` (`17,17%` vs `15,33%`) một phần tự nhiên vì dải `21–60` có **75 mô hình** (gấp **2,5 lần** số mô hình của dải `1–20` là 30 mô hình → xác suất rút trúng cực trị cao hơn).

### 3.3. Kiểm chứng ngoại cửa sổ độc lập trên 200 kỳ trước đó (`#01242 → #01441`) — Phép thử quyết định
Để kiểm tra xem mức trung bình `14,13%` (và đỉnh `17,17%` của `LightGBM_W30`) ở `#01502–#01601` là **tín hiệu dự báo thực sự** hay **dao động cục bộ ngắn hạn** của lát cắt 100 kỳ cuối, chúng tôi chạy lại nguyên bản 3 mô hình tâm dải `20–60` (`W = 30`, `pooled_ball moderate`) trên **200 kỳ độc lập hoàn toàn trước đó** (`#01242 → #01441`, `1.200` dự báo/mô hình):

| Mô hình (`W = 30`, `pooled_ball moderate`) | Trên 100 kỳ `#01502–#01601` (600 dự báo) | Trên 200 kỳ trước `#01242–#01441` (1.200 dự báo) | Chênh lệch (pp) | Top-12 Recall (200 kỳ) | `p-value` nhị thức (200 kỳ) |
|---|---:|---:|---:|---:|---:|
| `XGBoost_W30` | `16,50%` (`99/600`) | **`12,50%`** (`150/1200`) | **`-4,00`** | `26,25%` | `0,4198` |
| `LightGBM_W30` *(số 1 trên 100 kỳ cuối)* | `17,17%` (`103/600`) | **`12,92%`** (`155/1200`) | **`-4,25`** | `24,17%` | `0,7024` |
| `CatBoost_W30` | `15,83%` (`95/600`) | **`13,33%`** (`160/1200`) | **`-2,50`** | `25,92%` | `1,0000` |
| **Trung bình 3 họ (3.600 dự báo)** | **`16,50%`** | **`12,92%`** (`465/3600`) | **`-3,58`** | **`25,44%`** | Không có tín hiệu |

> **Kết luận dứt khoát:** Toàn bộ mức vượt `+3,17` điểm % của nhóm `W = 30` trên lát cắt 100 kỳ `#01502–#01601` **biến mất hoàn toàn** khi đưa sang 200 kỳ độc lập ngay trước đó (`12,92%` vs mốc đều `13,33%`, Top-12 Recall `25,44%` vs `26,67%`).

### 3.4. Lý giải vì sao Phase 4C đạt `14,13%` trong khi Phase 4B chỉ đạt `11,76%` trên cùng 100 kỳ `#01502–#01601`
Kiểm toán cơ chế chọn bóng trên 100 kỳ `#01502–#01601` cho thấy sự đối lập thú vị giữa hai kiến trúc:
- Ở **Phase 4B (`45-OvR` + 228 đặc trưng dài hạn)**, 5/7 mô hình đồng loạt hội tụ vào các bóng `Hot` có tần suất dài hạn cao; không may đúng trên 100 kỳ `#01502–#01601`, nhóm `Votes >= 4 AND Hot` bị sập xuống **`4,89%`** (`9/184`), kéo trung bình 7 mô hình xuống `11,76%` và `Votes Top-6` xuống `11,33%` (trong khi tập `Gan >= 10` đứng một mình lại tình cờ tăng lên `15,77%`).
- Ở **Phase 4C (`pooled_ball` trên 200 kỳ gần nhất + 14 đặc trưng tương đối)**, phân bố chọn Top-6 của 105 mô hình `moderate` đặt **`29,23%`** tỷ trọng vào `Gan` (cao hơn mốc đều `26,67%`), **`24,65%`** vào `Gan >= 10` (so với `21,84%`), tránh `Cold` (`17,41%` vs `26,67%`) và tránh lặp ngay kỳ trước (`Corr(prob, lag1) = -0,074`), đồng thời gán tương quan dương với `ball_id` (`+0,232`), `freq_w` (`+0,187`) và `cooc_lift` (`+0,120`).
- Trên đúng lát cắt `#01502–#01601`, việc tránh hiện tượng cộng hưởng `Hot` quá đà của `45-OvR` và phân bổ nhiều hơn sang nhóm `Gan` / `ball_id` cao tình cờ trùng khớp thuận chiều (`+0,80` pp trên trung bình 105 model), nhưng **ngay ở 200 kỳ liền trước (`#01242–#01441`) lợi thế này đảo chiều về `12,92%`**. Điều này minh họa kinh điển cho dao động mẫu hữu hạn trong chuỗi i.i.d.

---

## 4. Kết quả Bước 3 & Bước 4: Ma trận Lịch sử, Đa dạng Jaccard, Tie-Break & Kiểm chứng 3 Lớp

### 4.1. Chẩn đoán trùng lặp cửa sổ liền kề (`Jaccard Overlap`) và tỷ lệ tự lọc dải `1–20`
Ma trận tương đồng Jaccard trên Top-12 giữa 105 mô hình (`phase4c_full_report.json`) xác nhận đúng giả thuyết về độ trùng lặp giữa các cửa sổ sát nhau:

| Nhóm cặp mô hình trong kho 105 | Jaccard Top-12 (`moderate`) | Jaccard Top-12 (`strong`) | Ý nghĩa |
|---|---:|---:|---|
| Cùng họ, cửa sổ liền kề (`\|ΔW\| ≤ 2`) | **`0,469`** | **`0,563`** | Trùng gần 1/2 đến quá 1/2 danh sách Top-12! |
| Cùng họ, cửa sổ xa (`\|ΔW\| ≥ 20`) | `0,331` | `0,375` | Đa dạng hơn rõ rệt so với cửa sổ sát nhau |
| Khác họ (`XGB` vs `LGBM` vs `CatBoost`) | **`0,306`** | **`0,241`** | Đa dạng cao nhất → nên ưu tiên kết hợp chéo họ |
| Toàn bộ cặp trong 105 mô hình | `0,323` | `0,299` | Mức trùng nền trung bình |

**Khả năng tự động lọc bỏ dải `1–20` trong Top-15 nhân quả** (tỷ lệ gốc trong kho 105 là `28,6%` cho `1–20` và `71,4%` cho `21–60`, tệp `phase4c_top15_matrix_ablation.csv`):
- Theo tiêu chí **`Top-12 Hits`** (`pure_score`): tỷ lệ mô hình `1–20` lọt vào Top-15 giảm đều từ `25,8%` (`L=10`) → `23,8%` (`L=20`) → `20,4%` (`L=30`) → `15,7%` (`L=50`) → **`10,6%`** (`Expanding`, tức `89,4%` đến từ `21–60`).
- Theo tiêu chí **`Neg Log Loss`**: giảm mạnh hơn nữa còn `13,2%` (`L=30`) → `10,4%` (`L=50`) → **`9,8%`** (`Expanding`, `90,2%` từ `21–60`).
- Theo tiêu chí **`Top-6 Hits` (`Expanding`)**: giảm xuống chỉ còn **`5,9%`** (`94,1%` từ `21–60`).
- Như vậy, khi dùng kho đủ `full_1_60`, ma trận điểm lịch sử đã **tự động loại bỏ phần lớn mô hình dải `1–20`** mà không cần cắt tay.

### 4.2. So sánh 5 cơ chế Phá đồng hạng (Tie-break) trên cấu hình chuẩn (`105-Pool Mod, Top-12 Hits, L=30`)
Tổng hợp từ `phase4c_tiebreak_comparison.csv`:

| Cơ chế Tie-break (tầng 3/3 > 2/3 > 1/3) | Top-1 Triplet (%) | Top-5 Triplets (%) | All-455 Ensemble (%) | Cross-Family Triplet (%) | Diverse Triplet (%) | Trung bình 5 cách (%) |
|---|---:|---:|---:|---:|---:|---:|
| **`History-Weighted Probs`** | `15,50%` | **`16,00%`** | **`15,67%`** | `15,33%` | **`15,50%`** | **`15,60%`** |
| **`Mean Probs (3 models)`** | `15,33%` | **`16,00%`** | `15,00%` | **`16,00%`** | **`15,50%`** | **`15,57%`** |
| `Borda Rank (12..1)` | `15,00%` | `14,00%` | `15,33%` | `14,17%` | `15,33%` | `14,77%` |
| `Weighted Borda Rank` | `13,67%` | `14,33%` | `15,17%` | `14,17%` | `14,00%` | `14,27%` |
| `Historical Ball Matrix + Probs` | `15,00%` | `14,67%` | `13,33%` | `12,83%` | `14,83%` | `14,13%` |

Nhận xét: Hai cơ chế dùng trực tiếp xác suất liên tục (`History-Weighted Probs` và `Mean Probs`) giữ được thông tin độ tin cậy tốt hơn xếp hạng rời rạc `Borda`, đồng thời tránh được nhiễu tụt điểm của `Historical Ball Matrix`.

### 4.3. Bảng tổng hợp các Chiến lược Nhân quả tiêu biểu & Kiểm chứng 3 Lớp (30 chiến lược)
Toàn bộ 30 chiến lược trong `phase4c_causal_strategies_summary.csv` đều chạy **nhân quả hoàn toàn** (chọn Top-15 và chọn bộ ba/ensemble ở kỳ $t$ chỉ dùng dữ liệu $\le t-1$). Dưới đây là các đại diện tiêu biểu thuộc đầy đủ 5 nhóm (so sánh trực diện 105-Pool vs 75-Pool `21–60` vs Cross-Family/MMR vs `Expanding`):

| Chiến lược Nhân quả (100 kỳ `#01502–#01601`, 600 dự báo) | Hits | Hit Prec (%) | 95% Bootstrap CI | Avg Hits@6 | HR≥3 (%) | Top-12 Rec (%) | Log Loss | `p_binom` (thô) | **`p_binom` (Holm)** | First-50 → Last-50 (%) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| *Mốc lý thuyết đều (Uniform 6/45)* | *80* | *13,33%* | *—* | *0,80* | *2,38%* | *26,67%* | ***0,39267*** | *1,0000* | *1,0000* | *13,33% → 13,33%* |
| *Phase 4B: Votes Top-6 (đối chiếu)* | *68* | *11,33%* | *[8,83%, 13,83%]* | *0,68* | *3,0%* | *—* | *—* | *0,1669* | *1,0000* | *—* |
| `Ref Expanding (Mod): 3-Family Ensemble` | 81 | `13,50%` | `[11,17%, 16,00%]` | `0,81` | `3,0%` | `28,67%` | `0,39303` | `0,9044` | `1,0000` | `14,33% → 12,67%` |
| `105-Pool [Mod, Top12, L=30, Pure] -> Top-1 Single` | **98** | **`16,33%`** | `[13,67%, 19,17%]` | `0,98` | `5,0%` | `29,00%` | `0,39338` | `0,0353` | **`1,0000`** | `17,67% → 15,00%` |
| `105-Pool [Mod, Top12, L=30, Pure] -> Top-1 Triplet` | 92 | `15,33%` | `[12,50%, 18,33%]` | `0,92` | `8,0%` | `28,83%` | `0,39365` | `0,1496` | **`1,0000`** | `16,00% → 14,67%` |
| `105-Pool [Mod, Top12, L=30, Pure] -> Top-5 Triplets` | 96 | `16,00%` | `[13,17%, 19,00%]` | `0,96` | `5,0%` | `27,33%` | `0,39344` | `0,0623` | **`1,0000`** | `16,00% → 16,00%` |
| `105-Pool [Mod, Top12, L=30, Pure] -> All-455 Ensemble` | 90 | `15,00%` | `[12,50%, 17,67%]` | `0,90` | `3,0%` | `27,50%` | `0,39313` | `0,2297` | **`1,0000`** | `16,00% → 14,00%` |
| `105-Pool [Mod, ExpDecay 0.92, Pure] -> Top-1 Triplet` | 97 | `16,17%` | `[13,50%, 19,00%]` | `0,97` | `4,0%` | **`30,67%`** | `0,39331` | `0,0472` | **`1,0000`** | `16,00% → 16,33%` |
| `105-Pool [Str, Top12, L=30, Pure] -> Top-1 Triplet` | 84 | `14,00%` | `[11,33%, 17,00%]` | `0,84` | `5,0%` | `24,50%` | `0,41861` | `0,6308` | **`1,0000`** | `13,00% → 15,00%` |
| `75-Pool 21-60 [Mod, Top12, L=30, Pure] -> Top-1 Triplet` | 94 | `15,67%` | `[13,00%, 18,50%]` | `0,94` | `5,0%` | `28,67%` | `0,39320` | `0,0928` | **`1,0000`** | `16,33% → 15,00%` |
| `75-Pool 21-60 [Mod, Top12, L=30, Pure] -> All-455 Ensemble` | 95 | `15,83%` | `[13,17%, 18,50%]` | `0,95` | `3,0%` | `27,33%` | `0,39291` | `0,0812` | **`1,0000`** | `16,67% → 15,00%` |
| **`105-Pool [Mod, Cross-Family 5/5/5] -> Best 1X+1L+1C`** | **97** | **`16,17%`** | `[13,17%, 19,33%]` | `0,97` | `7,0%` | `29,17%` | `0,39285` | `0,0472` | **`1,0000`** | `17,67% → 14,67%` |
| `75-Pool 21-60 [Mod, Cross-Family 5/5/5] -> Best 1X+1L+1C` | 93 | `15,50%` | `[12,67%, 18,50%]` | `0,93` | `7,0%` | `28,17%` | **`0,39280`** | `0,1185` | **`1,0000`** | `17,67% → 13,33%` |
| `105-Pool [Mod, Diversity MMR] -> All-455 Ensemble` | 93 | `15,50%` | `[12,83%, 18,33%]` | `0,93` | `4,0%` | `28,50%` | `0,39313` | `0,1185` | **`1,0000`** | `16,33% → 14,67%` |

**Kết quả Kiểm chứng 3 lớp bắt buộc:**
1. **Lớp 1 — Cluster Bootstrap 95% CI (5.000 lần) & Holm-Bonferroni:** Toàn bộ **0/30 chiến lược** vượt mốc `13,33%` sau hiệu chỉnh đa kiểm định (`p_binom_holm = 1,0000`, `p_boot_holm = 1,0000`). Ngay cả 3 chiến lược có `p_binom` thô ở biên `0,035–0,047` cũng mất hoàn toàn ý nghĩa khi tính đến việc đã quét 30 phương án (và 50 cấu hình ở bảng ablation). Đáng chú ý, bản đơn giản **`Top-1 Single` (`16,33%`)** thậm chí cao hơn cả `Top-1 Triplet` (`15,33%`) và `All-455 Ensemble` (`15,00%`), cho thấy tầng tổ hợp `C(15, 3) = 455` không tạo ra lợi thế cộng thêm rõ ràng.
2. **Lớp 2 — Tách đôi thời gian 50/50 chống Data Snooping:**
   - Khóa cứng phương án dẫn đầu trên 50 kỳ đầu (`105-Pool Cross-Family 5/5/5 -> Best 1X+1L+1C Triplet`, `17,67%`), mang sang chấm 1 lần duy nhất trên 50 kỳ sau độc lập: rơi `-3,00` điểm % xuống **`14,67%`** (`44/300`, `p_binom = 0,4966`).
   - Cùng quy tắc khóa trên `75-Pool 21-60`: thắng 50 kỳ đầu ở `17,67%` nhưng rơi `-4,33` điểm % về đúng mốc đều **`13,33%`** (`40/300`, `p_binom = 1,0000`) trên 50 kỳ sau.
   - Trên toàn bộ 455 bộ ba cố định tạo từ Causal Warm-up Top-15, bộ ba thắng 50 kỳ đầu (`LightGBM_W38 + LightGBM_W06 + LightGBM_W54`, `17,00%`) rơi `-4,33` điểm % xuống **`12,67%`** trên 50 kỳ sau; hệ số tương quan Pearson giữa 50 kỳ đầu và 50 kỳ sau của cả 455 bộ ba là **`r = -0,097`** (ở 75-Pool là **`r = -0,095`**).
3. **Lớp 3 — Đối chiếu đa thước đo (`Hit Precision`, `Avg Hits@6`, `Log Loss`):** Không có bất kỳ chiến lược nào đạt `Log Loss < 0,392674`, khẳng định không tồn tại thông tin tương hỗ (*mutual information*) dự báo được kết quả kỳ quay kế tiếp.

![So sánh chiến lược nhân quả và kiểm chứng tách đôi 50-50](phase4c_02_causal_strategies_and_split50.png)

---

## 5. Giải mã Định lượng Hiện tượng `16%–20%+` — Dữ liệu Thật vs. 40 Thế giới Nhiễu thuần

Để kiểm chứng xem mức `16%`, `17%`, thậm chí `>20%` mà giảng viên từng quan sát có thể xuất hiện tự nhiên trong **hệ thống hoàn toàn ngẫu nhiên** hay không, chúng tôi mô phỏng **40 thế giới Nhiễu thuần** (mỗi thế giới có 105 mô hình chọn Top-12 hoàn toàn ngẫu nhiên độc lập, 0% tín hiệu), chạy y hệt quy trình `105 → Top-15 → 455 tổ hợp C(15,3) → Top-12 Voting → Top-6` dưới **2 kịch bản chọn Top-15**:
- **Kịch bản A (Nhân quả sạch — Causal Warm-up Top-15):** Chọn Top-15 hoàn toàn trên 60 kỳ warm-up trước đó, rồi khóa Top-15 mang sang chấm 455 tổ hợp trên `T` kỳ đánh giá.
- **Kịch bản B (In-Sample Top-15 Bias):** Chấm điểm 105 mô hình để chọn Top-15 ngay trên cùng `T` kỳ đánh giá (lỗi dễ vô tình mắc phải khi lập ma trận điểm một lần trên toàn tập đánh giá), rồi quét 455 tổ hợp.

Tổng hợp đối chiếu trực diện (`phase4c_455_distribution.csv` và `phase4c_full_report.json`):

| Cửa sổ đánh giá (`T`) | Dữ liệu thật `Max(455)` — Causal Top-15 | **Nhiễu thuần `Mean Max(455)` — Causal Top-15** | Nhiễu thuần `P(Max ≥ 16% / ≥ 17% / ≥ 20%)` (Causal) | Dữ liệu thật `Max(455)` — In-Sample Top-15 | **Nhiễu thuần `Mean Max(455)` — In-Sample Top-15** | Nhiễu thuần `P(Max ≥ 16% / ≥ 17% / ≥ 20%)` (In-Sample) |
|---|---:|---:|---:|---:|---:|---:|
| **`T = 100` kỳ** (600 dự báo) | `16,50%` *(mean `14,24%`)* | **`16,95%`** *(mean `13,22%`)* | `97,5%` / `55,0%` / `0,0%` | `18,83%` *(mean `16,23%`)* | **`18,91%`** *(mean `15,78%`)* | `100%` / `100%` / `2,5%` |
| **`T = 50` kỳ** (300 dự báo) | `18,00%` *(mean `14,58%`)* | **`18,56%`** *(mean `13,27%`)* | `100%` / `100%` / `12,5%` | `19,00%` *(mean `15,49%`)* | **`21,42%`** *(mean `16,83%`)* | `100%` / `100%` / **`100%`** |
| **`T = 30` kỳ** (180 dự báo) | `19,44%` *(mean `14,75%`)* | **`20,26%`** *(mean `13,32%`)* | `100%` / `100%` / **`65,0%`** | `20,00%` *(mean `15,35%`)* | **`23,94%`** *(mean `17,97%`)* | `100%` / `100%` / **`100%`** |

![Giải mã hiện tượng 16-20% qua đối chứng Nhiễu thuần và Selection Bias](phase4c_03_selection_bias_decoding.png)

**4 phát hiện cốt lõi giải mã triệt để các con số `16%–20%+`:**
1. **Nhiễu thuần còn tạo `Max(455)` CAO HƠN cả dữ liệu Mega 6/45 thật ở mọi chân trời (`T = 100, 50, 30`)!** Nguyên nhân toán học: 105 mô hình nhiễu độc lập có độ trùng Jaccard thấp hơn (`~0,15`) so với 105 cửa sổ GBDT tương quan (`0,32–0,47`), nên tập 455 tổ hợp nhiễu có số bậc tự do hiệu dụng lớn hơn → đuôi phân bố cực trị (*extreme-value tail*) vươn xa hơn.
2. **Hiệu ứng đa kiểm định (*Selection Bias*) trên 455 tổ hợp cực kỳ mạnh:** Ngay cả khi Top-15 được chọn **hoàn toàn nhân quả không rò rỉ**, chỉ cần quét lấy bộ ba cao nhất trong 455 tổ hợp trên **nhiễu thuần** là đã có **`97,5%`** cơ hội chạm `≥ 16%` ở `T = 100` kỳ, **`100%`** cơ hội chạm `≥ 17%` ở `T = 50` kỳ, và **`65,0%`** cơ hội vượt **`≥ 20%`** ở `T = 30` kỳ.
3. **Rò rỉ chọn Top-15 trên tập đánh giá (*In-Sample Top-15 Bias*) khuếch đại ảo thêm `+2,0` đến `+3,7` điểm %:** Nếu vô tình dùng kết quả của chính `T` kỳ đang đánh giá để chấm 105 mô hình rồi lấy Top-15, ngay cả **trung bình của toàn bộ 455 bộ ba nhiễu** đã vọt từ `13,22%` lên `15,78%` (`T=100`) và `17,97%` (`T=30`), còn `Max(455)` đạt **`21,42%`** (`T=50`) và **`23,94%`** (`T=30`) với xác suất vượt `20%` là **`100%`**.
4. **Cảnh báo nhầm lẫn thước đo (`Top-12 Recall` vs `Top-6 Precision`):** Mỗi mô hình chọn 12 số mỗi kỳ có tỷ lệ bắt trúng bóng (`hits_in_top12 / 6`) mang mốc ngẫu nhiên là **`26,67%`** (trên dữ liệu thật các mô hình đạt `27,2%–30,7%`). Nếu tính nhầm `hits_in_top12 / 6` hoặc chia sai mẫu số, các con số `16%–20%+` xuất hiện rất dễ dàng và thực chất còn thấp hơn mốc ngẫu nhiên của Top-12.

---

## 6. Kết luận Khoa học & Danh mục Đầu ra Đã kiểm chứng

1. **Khẳng định nhất quán xuyên suốt cả 5 giai đoạn + 4B + 4C:** Sau khi mở rộng từ 7 mô hình (Phase 4B) lên kho **105 mô hình GBDT (`XGBoost`, `LightGBM`, `CatBoost` × 35 cửa sổ)**, ma trận điểm lịch sử nhân quả, Top-15 đa dạng (Cross-Family / MMR) và quét toàn bộ **455 tổ hợp $C_{15}^3$**, không có bất kỳ phương pháp nhân quả nào vượt mốc ngẫu nhiên đều `13,33%` hay Entropy `0,392674` một cách có ý nghĩa thống kê (`0/30` chiến lược qua Holm-Bonferroni; kiểm chứng ngoại cửa sổ 200 kỳ trước `#01242–#01441` cho `12,92%`).
2. **Giá trị khoa học lớn nhất của Phase 4C:** Không dừng ở việc thử nghiệm ý tưởng mới, Phase 4C đã **giải mã định lượng hoàn chỉnh** nguồn gốc của hiện tượng `16%–20%+` bằng thí nghiệm đối chứng Monte Carlo 40 thế giới nhiễu thuần, chỉ ra rằng việc quét cực đại trên 105 mô hình và 455 tổ hợp dễ dàng tạo ra ảo giác hiệu năng `17%–24%` ngay cả trên dữ liệu ngẫu nhiên tuyệt đối nếu thiếu kỷ luật nhân quả, kiểm chứng tách đôi 50/50 và hiệu chỉnh đa kiểm định.
3. **Trạng thái kiểm thử tự động (`pytest`):** Toàn bộ **40/40 unit tests** của repo (35 test nền Phases 1–4B + 5 test mới của Phase 4C trong `tests/test_phase4c.py`) đều **PASS 100%**, không phá vỡ bất kỳ giai đoạn cũ nào.

### Danh mục tệp kết quả đã tạo trong `results/phase4c/`
- **Cache mô hình (`.npz`):**
  - `phase4c_105models_A_full_1_60_moderate.npz` & `phase4c_105models_A_full_1_60_strong.npz`
  - `phase4c_expanding_ref_moderate.npz` & `phase4c_expanding_ref_strong.npz`
- **Bảng số liệu (`.csv`, `.json`):**
  - `phase4c_speed_benchmark.csv`, `phase4c_pilot_results.csv`, `phase4c_pilot_summary.json`
  - `phase4c_105models_summary.csv`, `phase4c_expanding_ref_summary.csv`, `phase4c_eval100_band_comparison.csv`
  - `phase4c_top15_matrix_ablation.csv`, `phase4c_tiebreak_comparison.csv`
  - `phase4c_causal_strategies_summary.csv`, `phase4c_455_distribution.csv`, `phase4c_full_report.json`
- **Biểu đồ 300 DPI:**
  - `phase4c_01_pilot_windows_1_20_vs_20_60.png`
  - `phase4c_02_causal_strategies_and_split50.png`
  - `phase4c_03_selection_bias_decoding.png`
