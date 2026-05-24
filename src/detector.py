import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from .config import SCALES, ANGLES, DEFAULT_THRESHOLD, DEFAULT_IOU_THRESHOLD
from .utils import auto_crop_template, rotate_image, non_maximum_suppression

class PatternDetector:
    """
    Lớp PatternDetector triển khai công cụ phát hiện pattern zero-shot.
    Tự động áp dụng quét đa tỷ lệ (Multi-scale) và đa góc xoay (Multi-rotation) 
    kết hợp xử lý đa luồng song song trên CPU và bộ lọc cực đại cục bộ tối ưu.
    """
    def __init__(self):
        pass

    def _match_single_config(self, drawing_gray, template_cropped, scale, angle, threshold):
        """
        Thực hiện khớp mẫu cho một cấu hình tỷ lệ (Scale) và góc xoay (Angle) cụ thể.
        """
        # 1. Xoay mẫu ký hiệu
        rotated = rotate_image(template_cropped, angle)
        
        # 2. Thay đổi tỷ lệ (Scale) của mẫu
        orig_h, orig_w = rotated.shape[:2]
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        # Đảm bảo mẫu sau scale không lớn hơn bản vẽ tìm kiếm và không quá nhỏ
        draw_h, draw_w = drawing_gray.shape[:2]
        if new_w > draw_w or new_h > draw_h or new_w < 5 or new_h < 5:
            return []

        # Resize mẫu
        scaled_template = cv2.resize(rotated, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 3. Khớp mẫu bằng OpenCV TM_CCOEFF_NORMED
        res = cv2.matchTemplate(drawing_gray, scaled_template, cv2.TM_CCOEFF_NORMED)
        
        # 4. Tìm các điểm cực đại cục bộ (Local Maxima) để lọc trước các box lân cận thừa thãi
        # Dùng phép giãn nở Morphological Dilate để tìm đỉnh cao nhất trong lân cận 5x5
        kernel_size = 5
        dilated = cv2.dilate(res, np.ones((kernel_size, kernel_size), dtype=np.uint8))
        local_maxima = (res == dilated)
        
        # Lọc ra các điểm đạt ngưỡng tối thiểu và là cực đại cục bộ
        loc = np.where((res >= threshold) & local_maxima)
        
        candidates = []
        for y, x in zip(*loc):
            score = float(res[y, x])
            candidates.append({
                'box': [int(x), int(y), int(x + new_w), int(y + new_h)],
                'score': score,
                'scale': scale,
                'angle': angle
            })
            
        return candidates

    def detect(self, drawing_img, pattern_img, threshold=None, iou_threshold=None, scales=None, angles=None):
        """
        Phát hiện toàn bộ ký hiệu khớp trên bản vẽ.
        - drawing_img: Ảnh bản vẽ kỹ thuật (grayscale hoặc color)
        - pattern_img: Ảnh mẫu ký hiệu cần phát hiện
        - threshold: Ngưỡng tin cậy (Mặc định lấy từ config)
        - iou_threshold: Ngưỡng IoU cho NMS (Mặc định lấy từ config)
        - scales: Danh sách tỉ lệ scale quét (Mặc định lấy từ config)
        - angles: Danh sách góc xoay quét (Mặc định lấy từ config)
        """
        # Thiết lập tham số mặc định nếu chưa truyền
        threshold = threshold if threshold is not None else DEFAULT_THRESHOLD
        iou_threshold = iou_threshold if iou_threshold is not None else DEFAULT_IOU_THRESHOLD
        scales = scales if scales is not None else SCALES
        angles = angles if angles is not None else ANGLES

        # Đưa bản vẽ về dạng Grayscale để khớp mẫu ổn định
        if len(drawing_img.shape) == 3:
            drawing_gray = cv2.cvtColor(drawing_img, cv2.COLOR_BGR2GRAY)
        else:
            drawing_gray = drawing_img.copy()

        # Tiền xử lý mẫu ký hiệu: Chuyển xám + Tự động cắt bỏ viền trắng thừa sát sườn
        if len(pattern_img.shape) == 3:
            pattern_gray = cv2.cvtColor(pattern_img, cv2.COLOR_BGR2GRAY)
        else:
            pattern_gray = pattern_img.copy()
            
        pattern_cropped = auto_crop_template(pattern_gray)

        # Chạy khớp mẫu đa luồng song song trên CPU
        all_candidates = []
        tasks = []
        
        with ThreadPoolExecutor() as executor:
            for scale in scales:
                for angle in angles:
                    tasks.append(
                        executor.submit(
                            self._match_single_config, 
                            drawing_gray, 
                            pattern_cropped, 
                            scale, 
                            angle, 
                            threshold
                        )
                    )
            
            # Gom tất cả các ứng viên phát hiện được
            for task in tasks:
                all_candidates.extend(task.result())

        if not all_candidates:
            return []

        # Trích xuất dạng mảng numpy để chạy thuật toán NMS lọc chồng chéo
        boxes = np.array([c['box'] for c in all_candidates], dtype=np.int32)
        scores = np.array([c['score'] for c in all_candidates], dtype=np.float32)
        
        # Áp dụng NMS
        keep_indices = non_maximum_suppression(boxes, scores, iou_threshold)
        
        # Định dạng lại kết quả trả về
        final_detections = []
        for idx in keep_indices:
            cand = all_candidates[idx]
            x1, y1, x2, y2 = cand['box']
            w = x2 - x1
            h = y2 - y1
            final_detections.append({
                'bbox': [x1, y1, w, h],
                'score': cand['score'],
                'scale': cand['scale'],
                'angle': cand['angle']
            })

        # Sắp xếp kết quả theo điểm tin cậy giảm dần
        final_detections.sort(key=lambda x: x['score'], reverse=True)
        return final_detections
