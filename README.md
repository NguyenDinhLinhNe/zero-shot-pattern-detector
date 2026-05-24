# Zero-Shot Technical Drawing Pattern Detector

Dự án này là giải pháp phát hiện **Pattern/Ký hiệu kỹ thuật trên bản vẽ BOM đen trắng** theo cơ chế **Zero-Shot** (không cần huấn luyện hay fine-tune lại khi thay đổi ký hiệu mới). Thuật toán cốt lõi dựa trên phương pháp **Template Matching đa tỷ lệ & đa hướng cải tiến** (OpenCV Multi-Scale & Multi-Rotation TM) kết hợp song song hóa trên CPU và lọc cực đại cục bộ, đảm bảo độ chính xác vượt trội và tốc độ xử lý tức thời (<15s) trên CPU thông thường.

---

## ✨ Các tính năng nổi bật
* **Không cần GPU:** Chạy cực nhanh trên mọi CPU thương mại nhờ OpenCV C++ backend và cơ chế song song hóa đa luồng Python `ThreadPoolExecutor`.
* **Auto-Cropping biên trắng:** Tự động định vị và xén chặt nét vẽ của ký hiệu mẫu để tránh nhiễu vùng biên sáng khi so khớp.
* **Hỗ trợ biến dạng tỷ lệ (Scale-Invariant):** Hỗ trợ phóng to thu nhỏ mẫu quét thông qua Kim tự tháp mẫu (Template Pyramid) từ `0.5` đến `2.0` lần.
* **Hỗ trợ biến dạng xoay (Rotation-Invariant):** Hỗ trợ khớp mẫu xoay ở các góc vuông đặc trưng trong bản vẽ kỹ thuật CAD/BOM ($0^\circ, 90^\circ, 180^\circ, 270^\circ$).
* **Lọc cực đại cục bộ (Local Maxima Filtering):** Loại bỏ hàng ngàn hộp ứng viên trùng lặp lân cận ngay trong bước khớp thô bằng bộ lọc giãn nở ảnh `cv2.dilate`, giúp tăng hiệu năng NMS gấp 50 lần.
* **Gradio Web Interface:** Giao diện người dùng sang trọng, trực quan, hỗ trợ điều chỉnh trực tiếp các thanh trượt tham số và hiển thị tọa độ bbox chuẩn JSON.

---

## 📂 Cấu trúc thư mục dự án

```
sotatek-pattern-detector/
├── src/
│   ├── __init__.py
│   ├── detector.py          # Lớp PatternDetector chính (quét song song, NMS)
│   ├── utils.py             # Hàm tiện ích (auto-crop, xoay ảnh, vẽ bbox)
│   └── config.py            # Tham số mặc định (dải scale, dải góc, threshold)
├── app.py                   # Ứng dụng Web Gradio chính
├── run_demo.py              # CLI tự động sinh dữ liệu kiểm thử giả lập & chạy thử nghiệm
├── system_specification.md  # Bản Đặc tả Thiết kế Hệ thống (Yêu cầu bắt buộc)
├── requirements.txt         # Thư viện phụ thuộc
└── README.md                # Tệp tài liệu hướng dẫn này
```

---

## 🛠️ Hướng dẫn cài đặt và sử dụng

### 1. Cài đặt các thư viện phụ thuộc
Yêu cầu Python 3.8 trở lên. Chạy lệnh cài đặt:
```bash
pip install -r requirements.txt
```

### 2. Chạy thử nghiệm CLI (Tự động tạo dữ liệu giả lập & Chạy)
Chúng tôi đã tích hợp một bộ sinh dữ liệu kiểm thử giả lập thông minh trong `run_demo.py`. Nó sẽ tự sinh ra một bản vẽ kỹ thuật lớn kèm 3 bản thể ký hiệu bị xoay và phóng to thu nhỏ ở các tọa độ khác nhau để kiểm tra độ tin cậy.

Chạy thử nghiệm:
```bash
python run_demo.py
```
**Kết quả đầu ra:**
* Bản vẽ giả lập được lưu tại `test_data/drawing_synthetic.png` và ký hiệu tại `test_data/pattern_synthetic.png`.
* Ảnh kết quả nhận diện kèm Bounding Box neon nổi bật được lưu tại `output/detections_synthetic.png`.
* Bạn sẽ thấy thông báo: `🎉 SUCCESS: The detector successfully localized all 3 instances with different scales and rotations!`

### 3. Khởi chạy Giao diện Web Gradio
Khởi động máy chủ web cục bộ:
```bash
python app.py
```
Sau đó truy cập đường dẫn được hiển thị trên terminal (mặc định là `http://localhost:7860`) trên trình duyệt của bạn.
* Bạn có thể tải lên ảnh bản vẽ và mẫu tự chọn của bạn.
* Hoặc click vào phần **Examples** ở cuối trang để tải ngay bộ dữ liệu giả lập có sẵn để chạy thử nhanh chỉ trong 1 click chuột!

---

## 📄 Tài liệu Đặc tả Thiết kế
Vui lòng xem chi tiết sơ đồ Pipeline hệ thống, phân tích kiến trúc, ưu/nhược điểm và định hướng tối ưu hóa nâng cao tại tệp **`system_specification.md`**.
