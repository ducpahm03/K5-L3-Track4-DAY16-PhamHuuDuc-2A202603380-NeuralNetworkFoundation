# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** 2A202603380 · **Mã phiên:** `D16-KFQ7RNPNJJ` (hash `351b05ab`) · **Seed (in từ `set_student`):** `2079565978`

## 0. Kết quả
- Accuracy val của bản nộp (`final`): **93,00%** (train **100,00%**, macro-F1 **90,23%**; biển STOP lớp 14: precision **0,99**, recall **0,99**).
- Số lần chạy trong `runs.csv`: **22** lần (tất cả đều có `L.predict` trước khi chạy; sai lệch dự đoán trung bình **-0,3 điểm %**).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0:** `check_step0` đo được **3,76**, khớp đúng với $\ln(43) = 3{,}76$. Kết quả này **loại trừ** lỗi khởi tạo lệch, lỗi sai nhãn hoặc lỗi tính cross-entropy loss.
- **Overfit một batch (16 ảnh, 200 bước):** Cấu hình A (chưa chuẩn hoá) chỉ giảm loss từ `3,7681` xuống `2,0010` — không học thuộc nổi 16 ảnh. Khi chỉ bật `normalize=True`, loss giảm nhanh từ `3,7308` xuống `0,0182`. Điều này **loại trừ** lỗi trong code huấn luyện/backprop và chỉ ra nguyên nhân nằm ở **thang đo đặc trưng đầu vào** kết hợp bước học SGD chưa phù hợp.
- **Thống kê đặc trưng (`feature_stats`):** 1764 cột HOG có trung bình `0,019…0,318` (độ lệch chuẩn `0,047…0,205`) và 48 cột màu có trung bình `0,267…0,390` (độ lệch chuẩn `0,186…0,275`) — tất cả đều lệch dương và khác thang đo giữa các cột.
- **So sánh trước/sau (B so với A):** Chỉ bật chuẩn hoá `normalize=True` (tính mean/std trên tập train để tránh rò rỉ dữ liệu), accuracy val tăng vọt từ **43,59%** (A) lên **88,27%** (B), train tăng từ **51,17%** lên **97,53%**.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| A | Khởi điểm | — | 45,0 | 43,59 | Underfit | Đặc trưng chưa chuẩn hoá, SGD không momentum, 10 epoch nên hội tụ chậm |
| B | A | `normalize=True` | 87,0 | 88,27 | Ổn | Đưa đầu vào về mean 0, std 1 giúp gradient cân bằng hơn |
| C | B | `momentum=0.9` | 90,5 | 91,16 | Ổn (chớm overfit) | Quán tính tích luỹ theo hướng nhất quán giúp train đạt 100% |
| D-low | C | `lr=1e-4` | 52,0 | 51,47 | Underfit | Learning rate giảm 100 lần nên cập nhật quá nhỏ |
| D-high | C | `lr=2.0` | 3,0 | 2,33 | Phân kỳ / Gradient nổ | Learning rate quá lớn làm cập nhật vượt đáy, loss phân kỳ |
| E | C | `optimizer="adamw"` | 88,0 | 87,62 | Dao động | `lr=0.01` quá lớn đối với AdamW |
| E-lr | E | `lr=1e-3` | 91,5 | 91,71 | Ổn | `1e-3` nằm đúng vùng tối ưu của AdamW |
| F | C | `batch_size=1024` | 88,5 | 88,97 | Hội tụ chậm | Batch lớn làm số bước cập nhật mỗi epoch giảm 8 lần |
| F-lr | F | `lr=0.05` | 90,5 | 90,59 | Ổn | Tăng `lr` để bù lại batch size lớn |
| G | C | `hidden=(512, 256)` | 91,0 | 91,19 | Overfit nhẹ | Mạng rộng/sâu hơn tăng dung lượng, train 100%, val tăng ít |
| H | G | `epochs=25` | 91,5 | 91,19 | Overfit | Train đã 100%, tăng epoch chỉ làm val loss xấu hơn |
| M-relu | C | `hidden=(256,)*6` | 84,0 | 82,09 | Khó tối ưu (sâu) | Mạng 6 lớp không skip connection với SGD truyền tín hiệu kém hơn |
| M-sig | M-relu | `activation="sigmoid"` | 5,0 | 4,65 | Gradient biến mất | Tỉ số gradient lớp đầu/cuối chỉ `6.19e-05` do $\sigma' \le 0{,}25$ qua 6 lớp |
| M-tanh | M-relu | `activation="tanh"` | 87,0 | 87,36 | Ổn | $\tanh'(0)=1$ và đối xứng qua 0 nên giữ gradient tốt hơn sigmoid |
| G2 | E-lr | `hidden=(512, 256)` | 91,0 | 89,28 | Overfit | AdamW với mạng lớn nhanh nhớ tập train nếu chưa regularize |
| I | G2 | `dropout=0.4` | 91,0 | 90,70 | Giảm overfit | Dropout hạn chế đồng thích nghi giữa các nơ-ron |
| J | I | `weight_decay=1e-2` | 91,2 | 89,74 | Cần thêm epoch | Regularize mạnh (dropout + WD) làm mô hình học chậm hơn trong 10 epoch |
| H2 | J | `epochs=25` | 91,5 | 89,97 | Dao động cuối | Train đủ lâu hơn nhưng `lr` cố định `1e-3` còn dao động ở cuối |
| K | H2 | `scheduler="cosine"` | 92,0 | 92,22 | Ổn | Giảm dần `lr` theo cosine giúp hội tụ vào vùng đáy phẳng hơn |
| L1 | K | `label_smoothing=0.1` | 92,5 | 92,79 | Tổng quát hoá tốt | Giảm tự tin quá mức trên nhãn cứng, tăng val thêm +0,57% |
| L2 | L1 | `input_noise=0.05` | 93,0 | 93,00 | Ổn định | Nhiễu Gaussian nhỏ ở đầu vào hoạt động như tăng cường dữ liệu |
| final | L2 | Chạy lại (`seed_offset=0`) | 93,1 | 93,00 | Ổn | Khớp hoàn toàn với L2, đạt 93,00% trên val |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit — Thí nghiệm `A` (`L.viz.curves(rA)`):** Thấy cả train loss và val loss đều giảm đều nhưng dừng ở mức cao (val 43,59% ở epoch 10). Vì đầu vào chưa chuẩn hoá và SGD không momentum nên bước cập nhật quá kém hiệu quả. Sửa bằng bật `normalize=True` (B) và `momentum=0.9` (C).
2. **Phân kỳ / Gradient nổ — Thí nghiệm `D-high` (`L.viz.gradients(rD_high)`):** Thấy val accuracy tụt xuống 2,33% (bằng đoán ngẫu nhiên). Vì `lr=2.0` quá lớn khiến bước cập nhật nhảy vọt qua vùng tối ưu và làm gradient mất ổn định. Sửa bằng giảm `lr` về `0.01` (SGD) hoặc `1e-3` (AdamW).
3. **Gradient biến mất — Thí nghiệm `M-sig` (`L.viz.gradients(rM_sig)`):** Thấy đường gradient của các lớp phân tầng rõ rệt theo bậc thang, tỉ số gradient `lớp đầu / lớp cuối = 6.19e-05` và val chỉ đạt 4,65%. Vì đạo hàm sigmoid $\le 0{,}25$ nhân qua 6 lớp làm gradient triệt tiêu trước khi về tới lớp đầu. Sửa bằng đổi sang `relu`/`tanh` hoặc dùng khởi tạo đúng thang / BatchNorm / skip connection.

*(Phân tích lớp yếu trên `final`: lớp yếu nhất là lớp 40 `Roundabout mandatory` (F1 `0,00`) và lớp 37 `Go straight or left` (recall `0,23`, F1 `0,38`), chủ yếu do mất cân bằng số lượng mẫu và các biển chỉ dẫn mũi tên/vòng xuyến khá giống nhau ở ảnh 32×32.)*

## 3. Cấu hình cuối
- **Cấu hình `final`:** `hidden=(512, 256)` (1.070.635 tham số $\le 2$ triệu), `activation="relu"`, `normalize=True`, `optimizer="adamw"`, `lr=1e-3`, `weight_decay=0.01`, `dropout=0.4`, `epochs=25`, `batch_size=128`, `scheduler="cosine"`, `label_smoothing=0.1`, `input_noise=0.05`.
- **Lý do chọn:** Mạng 2 lớp ẩn đủ dung lượng học đặc trưng HOG+màu 1812 chiều; AdamW + Cosine scheduler giúp hội tụ ổn định; bộ 4 kỹ thuật regularization (`dropout=0.4`, `weight_decay=0.01`, `label_smoothing=0.1`, `input_noise=0.05`) kiểm soát overfit rõ rệt và đưa val từ 89,28% (`G2`) lên **93,00%**.
- **3 lần chạy tốt nhất:** `L2` (**93,00%**), `final` (**93,00%**), `L1` (**92,79%**).
- **3 lần chạy tệ nhất:** `D-high` (**2,33%**), `M-sig` (**4,65%**), `A` (**43,59%**).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Kết quả `93,00%` đo trên một `seed_offset=0`; như phần Xổ số seed minh hoạ, chỉ đổi seed có thể làm val dao động khoảng 0,2–0,5 điểm %, nên chênh lệch nhỏ giữa các cấu hình (như +0,21% từ `L1` lên `L2`) chưa chắc mang ý nghĩa thống kê tuyệt đối.
- **Giới hạn của tập `val`:** Tập `val` (3.870 ảnh) có một số lớp hiếm rất ít mẫu (như lớp 40 `Roundabout mandatory`), nên macro-F1 trên `val` nhạy cảm mạnh với vài ảnh và thứ tự tốt nhất trên `val` có thể hơi khác trên `test` (12.630 ảnh).
- **Điều chưa thử:** Chưa thử tách riêng mức đóng góp của `label_smoothing=0.05` so với `0.1`, chưa thử `onecycle` scheduler hoặc tăng `epochs` lên 35–40 kèm early stopping.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
- Giữ cấu hình `L2`, đổi `scheduler` sang `"onecycle"` hoặc tăng `epochs=35` (giữ nguyên các tham số còn lại mỗi lần đổi 1 thứ), đồng thời thử giảm `label_smoothing` về `0.05` để kiểm tra xem lớp hiếm (lớp 40, 37) có cải thiện recall hay không.
- **Dự đoán:** val accuracy đạt khoảng **93,2% – 93,6%** và macro-F1 tăng từ 90,23% lên khoảng **91%**.
