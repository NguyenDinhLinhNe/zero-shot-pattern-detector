import cv2
import numpy as np

def auto_crop_template(img):
    """
    Tự động cắt bỏ phần viền trắng dư thừa xung quanh mẫu ký hiệu (Pattern).
    Chỉ giữ lại vùng chứa nét vẽ để tăng độ chính xác khi khớp mẫu.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Tìm các điểm ảnh nét vẽ (màu tối, nhỏ hơn ngưỡng 200)
    # Vì nét vẽ trên bản vẽ BOM kỹ thuật thường là màu đen/xám tối trên nền trắng.
    non_white = np.argwhere(gray < 200)
    
    if non_white.size == 0:
        return img # Nếu ảnh trắng hoàn toàn, trả lại ảnh gốc

    # Tìm giới hạn biên ngoài cùng của nét vẽ
    y_min, x_min = non_white.min(axis=0)
    y_max, x_max = non_white.max(axis=0)

    # Thêm chút lề đệm (padding) nhẹ 2px để nét vẽ biên không bị mất sát sườn
    h, w = gray.shape
    y_min = max(0, y_min - 2)
    x_min = max(0, x_min - 2)
    y_max = min(h, y_max + 3)
    x_max = min(w, x_max + 3)

    return img[y_min:y_max, x_min:x_max]

def rotate_image(img, angle):
    """
    Xoay ảnh theo góc vuông (0, 90, 180, 270) một cách nhanh chóng và chính xác.
    """
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img

def non_maximum_suppression(boxes, scores, iou_threshold):
    """
    Thuật toán lọc trùng lặp Non-Maximum Suppression (NMS).
    - boxes: mảng numpy kích thước (N, 4), định dạng [x1, y1, x2, y2]
    - scores: mảng numpy chứa confidence score tương ứng của mỗi box
    - iou_threshold: ngưỡng diện tích chồng lấn IoU để lọc
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # Tính diện tích các hộp
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    
    # Sắp xếp các hộp theo điểm tin cậy giảm dần
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        # Tính tọa độ vùng chồng lấn lớn nhất
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        # Tính chiều rộng và chiều cao của vùng chồng lấn
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        
        # Diện tích vùng chồng lấn
        inter = w * h
        
        # Chỉ số IoU
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        # Giữ lại các hộp có mức độ chồng lấn nhỏ hơn ngưỡng IoU
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep

def draw_detections(img, detections):
    """
    Vẽ các bounding box được phát hiện lên ảnh kết quả với phong cách chuyên nghiệp.
    Màu sắc rực rỡ (Neon Cyan/Blue), góc bo, hiển thị điểm tin cậy rõ ràng.
    """
    out_img = img.copy()
    if len(out_img.shape) == 2:
        out_img = cv2.cvtColor(out_img, cv2.COLOR_GRAY2BGR)

    # Sử dụng bảng màu Neon Cyan nổi bật trên bản vẽ đen trắng
    box_color = (255, 128, 0)  # Neon Orange/Blue quyến rũ
    text_color = (255, 255, 255)
    bg_color = (255, 128, 0)

    for i, det in enumerate(detections):
        x, y, w, h = det['bbox']
        score = det['score']
        angle = det['angle']
        scale = det['scale']

        # Vẽ hình chữ nhật nét dày 2px
        cv2.rectangle(out_img, (x, y), (x + w, y + h), box_color, 2)

        # Chuẩn bị nhãn hiển thị thông tin
        label = f"Match {i+1}: {score:.2f} ({angle}deg, x{scale:.1f})"
        
        # Lấy kích thước hộp chữ
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # Tọa độ hộp nền nhãn (đặt phía trên box, nếu sát viền trên thì đặt phía trong box)
        label_y = max(y, text_height + 5)
        
        # Vẽ hộp nền nhãn
        cv2.rectangle(out_img, (x, label_y - text_height - 5), (x + text_width + 4, label_y + baseline), bg_color, cv2.FILLED)
        
        # Vẽ văn bản lên nhãn
        cv2.putText(out_img, label, (x + 2, label_y - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return out_img
