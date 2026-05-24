import gradio as gr
import cv2
import numpy as np
import os
import json
from src import PatternDetector, draw_detections, SCALES, ANGLES

# Đảm bảo thư mục đầu ra và dữ liệu kiểm thử giả lập đã sẵn sàng
os.makedirs("test_data", exist_ok=True)
os.makedirs("output", exist_ok=True)

detector = PatternDetector()

def detect_pattern_ui(drawing_file, pattern_file, threshold, iou_threshold, min_scale, max_scale, scale_step, select_angles):
    """
    Hàm xử lý logic cho giao diện Gradio. Nhận các ảnh và tham số, 
    chạy khớp mẫu và trả về ảnh trực quan hóa cùng với kết quả tọa độ JSON.
    """
    if drawing_file is None or pattern_file is None:
        return None, "Vui lòng tải lên cả ảnh bản vẽ và ảnh mẫu ký hiệu!"

    try:
        # 1. Đọc ảnh đầu vào từ Gradio (định dạng NumPy RGB hoặc BGR)
        drawing_img = cv2.imread(drawing_file)
        pattern_img = cv2.imread(pattern_file)

        if drawing_img is None or pattern_img is None:
            return None, "Lỗi đọc tệp ảnh. Vui lòng thử lại với định dạng khác!"

        # 2. Xây dựng dải scale dựa trên các thanh trượt của người dùng
        user_scales = list(np.arange(min_scale, max_scale + 0.001, scale_step))
        
        # 3. Phân tách danh sách góc xoay đã chọn
        # Chuyển đổi nhãn dạng text sang kiểu số int
        user_angles = [int(a) for a in select_angles]

        # 4. Chạy mô hình phát hiện
        import time
        start_time = time.time()
        
        detections = detector.detect(
            drawing_img, 
            pattern_img, 
            threshold=threshold, 
            iou_threshold=iou_threshold, 
            scales=user_scales, 
            angles=user_angles
        )
        
        end_time = time.time()
        elapsed = end_time - start_time

        # 5. Vẽ bounding box neon lên ảnh bản vẽ
        visualized_img = draw_detections(drawing_img, detections)
        
        # Chuyển BGR sang RGB để Gradio hiển thị đúng màu
        visualized_rgb = cv2.cvtColor(visualized_img, cv2.COLOR_BGR2RGB)

        # 6. Chuẩn bị kết quả JSON hiển thị
        output_info = {
            "status": "Success",
            "matches_found": len(detections),
            "inference_time_seconds": round(elapsed, 4),
            "detections": detections
        }
        
        formatted_json = json.dumps(output_info, indent=2, ensure_ascii=False)
        return visualized_rgb, formatted_json

    except Exception as e:
        return None, f"Lỗi trong quá trình xử lý: {str(e)}"

# Xây dựng giao diện Custom Theme cao cấp (Glassmorphism & Neon)
theme = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "sans-serif"]
)

# Giao diện chính Gradio
with gr.Blocks(theme=theme, title="Zero-Shot Pattern Detector - SotaTek AI") as demo:
    gr.Markdown(
        """
        # 🔍 Zero-Shot Technical Pattern Detector
        ### SotaTek AI Team - Home Assessment | Candidate Demo
        
        Ứng dụng này sử dụng thuật toán **Khớp mẫu Đa tỷ lệ & Đa hướng cải tiến (OpenCV Multi-Scale & Multi-Rotation Template Matching)** để định vị mọi ký hiệu kỹ thuật trên bản vẽ BOM đen trắng nét mảnh ở chế độ **Zero-Shot** (Không cần huấn luyện lại).
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 1. Tải lên Dữ liệu")
            drawing_input = gr.Image(type="filepath", label="Drawing Image (Bản vẽ BOM lớn)")
            pattern_input = gr.Image(type="filepath", label="Pattern Image (Mẫu ký hiệu cần tìm)")
            
            gr.Markdown("### ⚙️ 2. Tinh chỉnh Tham số")
            threshold_slider = gr.Slider(
                minimum=0.4, maximum=0.95, value=0.65, step=0.05, 
                label="Confidence Threshold (Ngưỡng tin cậy tối thiểu)"
            )
            iou_slider = gr.Slider(
                minimum=0.1, maximum=0.8, value=0.3, step=0.05, 
                label="NMS IoU Threshold (Ngưỡng lọc hộp đè nhau)"
            )
            
            with gr.Accordion("🛠️ Cấu hình Nâng cao (Scale & Rotation)", open=False):
                with gr.Row():
                    min_scale_slider = gr.Slider(minimum=0.2, maximum=1.0, value=0.5, step=0.1, label="Min Scale")
                    max_scale_slider = gr.Slider(minimum=1.0, maximum=3.0, value=2.0, step=0.1, label="Max Scale")
                scale_step_slider = gr.Slider(minimum=0.05, maximum=0.2, value=0.1, step=0.05, label="Scale Step Size")
                
                angles_checkbox = gr.CheckboxGroup(
                    choices=["0", "90", "180", "270"],
                    value=["0", "90", "180", "270"],
                    label="Góc xoay hỗ trợ (độ)"
                )
                
            btn_detect = gr.Button("🚀 CHẠY NHẬN DẠNG", variant="primary")

        with gr.Column(scale=1.5):
            gr.Markdown("### 📊 3. Kết quả Nhận dạng trực quan")
            image_output = gr.Image(label="Detections (Ảnh bản vẽ kèm Bounding Box neon)")
            
            gr.Markdown("### 💻 4. Tọa độ chi tiết (JSON)")
            json_output = gr.Code(language="json", label="Output Data & Coordinates")
            
    # Tạo các ví dụ mẫu (Examples) có sẵn để kiểm thử nhanh không cần upload
    # Thử nghiệm trên ảnh synthetic tự động sinh
    gr.Markdown("### 💡 Bộ ảnh kiểm thử mẫu nhanh (Click để chọn)")
    
    # Tạo sẵn ảnh synthetic nếu chưa có
    if not os.path.exists("test_data/drawing_synthetic.png"):
        try:
            from run_demo import create_synthetic_dataset
            create_synthetic_dataset()
        except:
            pass

    gr.Examples(
        examples=[
            ["test_data/drawing_synthetic.png", "test_data/pattern_synthetic.png", 0.70, 0.30, 0.5, 2.0, 0.10, ["0", "90", "180", "270"]],
            ["test_data/drawing_synthetic_2.png", "test_data/pattern_synthetic_2.png", 0.70, 0.30, 0.5, 2.0, 0.10, ["0", "90", "180", "270"]],
            ["test_data/drawing_synthetic_3.png", "test_data/pattern_synthetic_3.png", 0.70, 0.30, 0.5, 2.0, 0.10, ["0", "90", "180", "270"]]
        ],
        inputs=[drawing_input, pattern_input, threshold_slider, iou_slider, min_scale_slider, max_scale_slider, scale_step_slider, angles_checkbox],
        outputs=[image_output, json_output],
        fn=detect_pattern_ui,
        cache_examples=False
    )

    btn_detect.click(
        fn=detect_pattern_ui,
        inputs=[drawing_input, pattern_input, threshold_slider, iou_slider, min_scale_slider, max_scale_slider, scale_step_slider, angles_checkbox],
        outputs=[image_output, json_output]
    )

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860)
