# 📊 BẢNG TÓM TẮT KẾT QUẢ BENCHMARK TRỰC QUAN

> [!NOTE]  
> Báo cáo hiệu năng này đánh giá mô hình **Zero-Shot Pattern Detector** trên 3 tập dữ liệu bản vẽ giả lập (Synthetic Test Cases). Mỗi bản vẽ chứa đúng **3 đối tượng mẫu** bị co giãn tỷ lệ (Scale) và xoay (Rotation) ở các góc khác nhau.

---

## 📈 Kết Quả Tóm Tắt Nhanh (High-level Summary)

Kết quả của **Cấu hình D (Quét đầy đủ Scale & Rotation)** - cấu hình tối ưu nhất - trên toàn bộ các test cases được thống kê dưới dạng chỉ số trực quan dưới đây:

| 🎯 Độ Chính Xác | ⚡ Tốc Độ Trung Bình | 🧠 Tiêu Thụ RAM | 🛡️ Cấu Hình GPU |
| :---: | :---: | :---: | :---: |
| <span style="font-size: 20px; color: green; font-weight: bold;">100%</span> | <span style="font-size: 20px; color: blue; font-weight: bold;">~0.97s</span> | <span style="font-size: 20px; color: orange; font-weight: bold;">< 150MB</span> | <span style="font-size: 20px; color: red; font-weight: bold;">Không cần (0%)</span> |
| *Tìm thấy 9/9 đối tượng* | *Nhanh gấp 60 lần yêu cầu* | *Cực nhẹ cho Server/PC* | *Chạy hoàn toàn trên CPU* |

---

## 📊 Bảng So Sánh Hiệu Năng Chi Tiết (Được Định Dạng Tối Ưu)

Dưới đây là bảng so sánh trực quan hiệu quả của từng cấu hình quét đối với từng bộ dữ liệu:

| Bộ Kiểm Thử | Cấu HÌnh Khớp Mẫu | Thao Tác Quét | ⏱️ Thời Gian | 🎯 Độ Chính Xác | Trạng Thế Đánh Giá |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Bộ 1: Hình Tròn `+`**<br>*(Mẫu chuẩn & Xoay vuông)* | **A.** Khớp gốc (1.0, 0°)<br>**B.** Quét hướng (4 góc)<br>**C.** Quét tỷ lệ (16 scales)<br>**D.** Quét đầy đủ (64 cặp) | 1 mẫu<br>4 mẫu<br>16 mẫu<br>64 mẫu | 0.073s<br>0.074s<br>0.256s<br>**1.036s** | 33.3%<br>33.3%<br>**100.0%**<br>**100.0%** | ❌ Thiếu (sai hướng)<br>❌ Thiếu (sai scale)<br>🟢 **ĐẠT TIÊU CHUẨN**<br>🏆 **XUẤT SẮC** |
| **Bộ 2: Hình Vuông `X`**<br>*(Mẫu góc nhọn & nét mảnh)* | **A.** Khớp gốc (1.0, 0°)<br>**B.** Quét hướng (4 góc)<br>**C.** Quét tỷ lệ (16 scales)<br>**D.** Quét đầy đủ (64 cặp) | 1 mẫu<br>4 mẫu<br>16 mẫu<br>64 mẫu | 0.062s<br>0.075s<br>0.226s<br>**0.953s** | 33.3%<br>33.3%<br>**100.0%**<br>**100.0%** | ❌ Thiếu (sai hướng)<br>❌ Thiếu (sai scale)<br>🟢 **ĐẠT TIÊU CHUẨN**<br>🏆 **XUẤT SẮC** |
| **Bộ 3: Tam Giác `o`**<br>*(Mẫu đối xứng & góc xiên)* | **A.** Khớp gốc (1.0, 0°)<br>**B.** Quét hướng (4 góc)<br>**C.** Quét tỷ lệ (16 scales)<br>**D.** Quét đầy đủ (64 cặp) | 1 mẫu<br>4 mẫu<br>16 mẫu<br>64 mẫu | 0.041s<br>0.066s<br>0.249s<br>**0.924s** | 33.3%<br>33.3%<br>33.3%<br>**100.0%** | ❌ Thiếu (sai hướng)<br>❌ Thiếu (sai scale)<br>❌ Thiếu (sai hướng)<br>🏆 **XUẤT SẮC** |

---

## 🖼️ Hình Ảnh Kết Quả Nhận Diện Thực Tế (Visualized Results)

Dưới đây là carousel kết quả nhận dạng chi tiết của cả 3 bộ dữ liệu kiểm thử giả lập. Bạn có thể xem tuần tự từng bộ kết quả bằng cách trượt carousel:

````carousel
![Kết quả Bộ 1 - Hình tròn +](output/detections_synthetic.png)
<!-- slide -->
![Kết quả Bộ 2 - Hình vuông X](output/detections_synthetic_2.png)
<!-- slide -->
![Kết quả Bộ 3 - Tam giác o](output/detections_synthetic_3.png)
````

---

## 📂 Ảnh Minh Họa Đề Bài (Từ Bản Đặc Tả Gốc)

Ảnh dưới đây được trích xuất trực tiếp từ file đề bài gốc `.docx` để reviewer đối chiếu tính đúng đắn của giao diện UI và đặc tả kỹ thuật:

![Ảnh minh họa đặc tả từ đề bài](test_data/docx_preview.png)

*Ảnh: Bản vẽ CAD kỹ thuật thực tế với các ký hiệu nét mảnh cần nhận dạng.*
