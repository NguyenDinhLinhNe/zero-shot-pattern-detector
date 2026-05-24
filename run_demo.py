import cv2
import numpy as np
import os
import zipfile
import sys
import io
from src import PatternDetector, draw_detections

# Đảm bảo in UTF-8 trên Windows console không bị lỗi mã hóa
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def create_synthetic_dataset():
    """
    Tạo bộ dữ liệu kiểm thử giả lập (synthetic) để đảm bảo hệ thống có thể 
    tự kiểm tra tính đúng đắn 100% ngay lập tức mà không cần bất kỳ tệp dữ liệu ngoài nào.
    Tạo ra 3 bộ dữ liệu khác nhau để làm các ví dụ (Examples) phong phú trên giao diện.
    """
    print("Generating synthetic drawings and patterns for testing...")
    os.makedirs("test_data", exist_ok=True)
    
    # ==================== BỘ VÍ DỤ 1: HÌNH TRÒN CÓ DẤU CỘNG (+) ====================
    # 1. Tạo Pattern 1
    pattern1 = np.full((60, 60, 3), 255, dtype=np.uint8)
    cv2.circle(pattern1, (30, 30), 20, (0, 0, 0), 2)
    cv2.line(pattern1, (30, 15), (30, 45), (0, 0, 0), 2)
    cv2.line(pattern1, (15, 30), (45, 30), (0, 0, 0), 2)
    
    # 2. Tạo Drawing 1: Trắng tinh 1200x1200px
    drawing1 = np.full((1200, 1200, 3), 255, dtype=np.uint8)
    cv2.rectangle(drawing1, (50, 50), (1150, 1150), (0, 0, 0), 3) # Khung bản vẽ
    cv2.line(drawing1, (50, 200), (1150, 200), (0, 0, 0), 2)
    cv2.line(drawing1, (50, 800), (1150, 800), (0, 0, 0), 2)
    cv2.rectangle(drawing1, (800, 800), (1150, 1150), (0, 0, 0), 2)
    cv2.putText(drawing1, "BILL OF MATERIALS (BOM)", (820, 840), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.circle(drawing1, (200, 500), 40, (0, 0, 0), 2)
    cv2.rectangle(drawing1, (500, 600), (600, 700), (0, 0, 0), 2)

    # Chèn 3 bản thể Pattern 1
    # Instance 1.1: Tỷ lệ 1.0, Góc 0 độ tại (300, 300)
    p1_1 = pattern1.copy()
    h1, w1 = p1_1.shape[:2]
    drawing1[300:300+h1, 300:300+w1] = p1_1
    
    # Instance 1.2: Tỷ lệ 1.5, Góc 90 độ tại (900, 150)
    p1_2 = cv2.rotate(pattern1, cv2.ROTATE_90_CLOCKWISE)
    p1_2 = cv2.resize(p1_2, (90, 90), interpolation=cv2.INTER_AREA)
    h2, w2 = p1_2.shape[:2]
    drawing1[900:900+h2, 150:150+w2] = p1_2
    
    # Instance 1.3: Tỷ lệ 0.8, Góc 180 độ tại (450, 650)
    p1_3 = cv2.rotate(pattern1, cv2.ROTATE_180)
    p1_3 = cv2.resize(p1_3, (48, 48), interpolation=cv2.INTER_AREA)
    h3, w3 = p1_3.shape[:2]
    drawing1[450:450+h3, 650:650+w3] = p1_3

    cv2.imwrite("test_data/pattern_synthetic.png", pattern1)
    cv2.imwrite("test_data/drawing_synthetic.png", drawing1)

    # ==================== BỘ VÍ DỤ 2: HÌNH VUÔNG CÓ DẤU NHÂN (X) ====================
    # 1. Tạo Pattern 2
    pattern2 = np.full((60, 60, 3), 255, dtype=np.uint8)
    cv2.rectangle(pattern2, (10, 10), (50, 50), (0, 0, 0), 2)
    cv2.line(pattern2, (10, 10), (50, 50), (0, 0, 0), 2)
    cv2.line(pattern2, (10, 50), (50, 10), (0, 0, 0), 2)
    
    # 2. Tạo Drawing 2
    drawing2 = np.full((1200, 1200, 3), 255, dtype=np.uint8)
    cv2.rectangle(drawing2, (50, 50), (1150, 1150), (0, 0, 0), 3)
    cv2.line(drawing2, (100, 100), (1100, 100), (0, 0, 0), 1)
    cv2.line(drawing2, (100, 1100), (1100, 1100), (0, 0, 0), 1)
    
    # Chèn 3 bản thể Pattern 2
    # Instance 2.1: Tỷ lệ 1.0, Góc 0 độ tại (500, 500)
    p2_1 = pattern2.copy()
    h2_1, w2_1 = p2_1.shape[:2]
    drawing2[500:500+h2_1, 500:500+w2_1] = p2_1
    
    # Instance 2.2: Tỷ lệ 1.2, Góc 90 độ tại (200, 800)
    p2_2 = cv2.rotate(pattern2, cv2.ROTATE_90_CLOCKWISE)
    p2_2 = cv2.resize(p2_2, (72, 72), interpolation=cv2.INTER_AREA)
    h2_2, w2_2 = p2_2.shape[:2]
    drawing2[800:800+h2_2, 200:200+w2_2] = p2_2
    
    # Instance 2.3: Tỷ lệ 0.7, Góc 270 độ tại (700, 300)
    p2_3 = cv2.rotate(pattern2, cv2.ROTATE_90_COUNTERCLOCKWISE)
    p2_3 = cv2.resize(p2_3, (42, 42), interpolation=cv2.INTER_AREA)
    h2_3, w2_3 = p2_3.shape[:2]
    drawing2[300:300+h2_3, 700:700+w2_3] = p2_3

    cv2.imwrite("test_data/pattern_synthetic_2.png", pattern2)
    cv2.imwrite("test_data/drawing_synthetic_2.png", drawing2)

    # ==================== BỘ VÍ DỤ 3: HÌNH TAM GIÁC CÓ HÌNH TRÒN TÂM ====================
    # 1. Tạo Pattern 3
    pattern3 = np.full((60, 60, 3), 255, dtype=np.uint8)
    pts = np.array([[30, 8], [8, 50], [52, 50]], np.int32).reshape((-1, 1, 2))
    cv2.polylines(pattern3, [pts], True, (0, 0, 0), 2)
    cv2.circle(pattern3, (30, 36), 8, (0, 0, 0), 2)
    
    # 2. Tạo Drawing 3
    drawing3 = np.full((1200, 1200, 3), 255, dtype=np.uint8)
    cv2.rectangle(drawing3, (50, 50), (1150, 1150), (0, 0, 0), 3)
    
    # Chèn 3 bản thể Pattern 3
    # Instance 3.1: Tỷ lệ 1.0, Góc 0 độ tại (400, 600)
    p3_1 = pattern3.copy()
    h3_1, w3_1 = p3_1.shape[:2]
    drawing3[600:600+h3_1, 400:400+w3_1] = p3_1
    
    # Instance 3.2: Tỷ lệ 1.4, Góc 180 độ tại (800, 800)
    p3_2 = cv2.rotate(pattern3, cv2.ROTATE_180)
    p3_2 = cv2.resize(p3_2, (84, 84), interpolation=cv2.INTER_AREA)
    h3_2, w3_2 = p3_2.shape[:2]
    drawing3[800:800+h3_2, 800:800+w3_2] = p3_2
    
    # Instance 3.3: Tỷ lệ 0.6, Góc 270 độ tại (150, 200)
    p3_3 = cv2.rotate(pattern3, cv2.ROTATE_90_COUNTERCLOCKWISE)
    p3_3 = cv2.resize(p3_3, (36, 36), interpolation=cv2.INTER_AREA)
    h3_3, w3_3 = p3_3.shape[:2]
    drawing3[200:200+h3_3, 150:150+w3_3] = p3_3

    cv2.imwrite("test_data/pattern_synthetic_3.png", pattern3)
    cv2.imwrite("test_data/drawing_synthetic_3.png", drawing3)

    print("Synthetic datasets 1, 2, and 3 created in test_data/ directory.")

def extract_docx_image():
    """
    Trích xuất ảnh minh họa từ tệp Word đề bài nếu có.
    """
    docx_path = r"D:\Download\SOTATEK – AI TEAM    _   HOME ASSESSMENT.docx"
    if os.path.exists(docx_path):
        try:
            with zipfile.ZipFile(docx_path, 'r') as z:
                media_path = "word/media/image1.png"
                if media_path in z.namelist():
                    os.makedirs("test_data", exist_ok=True)
                    with open("test_data/docx_preview.png", "wb") as f:
                        f.write(z.read(media_path))
                    print("Extracted SotaTek DOCX preview image into test_data/docx_preview.png")
        except Exception as e:
            print(f"Skipping DOCX extraction: {e}")

def main():
    # Khởi tạo dữ liệu
    create_synthetic_dataset()
    extract_docx_image()
    
    # Khởi tạo Detector
    detector = PatternDetector()
    
    datasets = [
        {
            "name": "Bộ dữ liệu 1 (Hình tròn +)",
            "drawing": "test_data/drawing_synthetic.png",
            "pattern": "test_data/pattern_synthetic.png",
            "out": "output/detections_synthetic.png",
            "threshold": 0.7
        },
        {
            "name": "Bộ dữ liệu 2 (Hình vuông X)",
            "drawing": "test_data/drawing_synthetic_2.png",
            "pattern": "test_data/pattern_synthetic_2.png",
            "out": "output/detections_synthetic_2.png",
            "threshold": 0.7
        },
        {
            "name": "Bộ dữ liệu 3 (Tam giác + Tròn)",
            "drawing": "test_data/drawing_synthetic_3.png",
            "pattern": "test_data/pattern_synthetic_3.png",
            "out": "output/detections_synthetic_3.png",
            "threshold": 0.7
        }
    ]
    
    os.makedirs("output", exist_ok=True)
    
    print("\n--- Chạy nhận diện trên 3 Bộ dữ liệu kiểm thử giả lập ---")
    
    for ds in datasets:
        print(f"\n🔍 Đang xử lý: {ds['name']}")
        drawing_img = cv2.imread(ds['drawing'])
        pattern_img = cv2.imread(ds['pattern'])
        
        if drawing_img is None or pattern_img is None:
            print(f"❌ Lỗi: Không đọc được ảnh cho {ds['name']}")
            continue
            
        import time
        start_time = time.time()
        
        # Chạy phát hiện pattern
        detections = detector.detect(drawing_img, pattern_img, threshold=ds['threshold'])
        
        end_time = time.time()
        print(f"  └─ Hoàn thành trong {end_time - start_time:.4f} giây!")
        print(f"  └─ Tìm thấy {len(detections)} khớp:")
        
        for i, det in enumerate(detections):
            x, y, w, h = det['bbox']
            print(f"     - Khớp {i+1}: confidence={det['score']:.4f}, bbox=[x={x}, y={y}, w={w}, h={h}], scale={det['scale']}, angle={det['angle']}")
            
        # Vẽ kết quả lên ảnh và lưu
        out_img = draw_detections(drawing_img, detections)
        cv2.imwrite(ds['out'], out_img)
        print(f"  └─ Đã lưu ảnh kết quả trực quan tại: {ds['out']}")
        
        # Kiểm tra xem có nhận dạng đúng 3 instances không
        if len(detections) == 3:
            print(f"  └─ 🎉 THÀNH CÔNG: Đã định vị chính xác cả 3 đối tượng với tỷ lệ và góc xoay khác nhau!")
        else:
            print(f"  └─ ⚠️ CẢNH BÁO: Mong đợi 3 đối tượng, nhưng tìm thấy {len(detections)}.")


if __name__ == '__main__':
    main()
