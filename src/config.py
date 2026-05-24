import numpy as np

# Cấu hình phạm vi tỉ lệ quét (Scale)
# Quét từ tỉ lệ 0.5 (nhỏ hơn một nửa) đến 2.0 (gấp đôi) với bước nhảy 0.05
SCALES = list(np.arange(0.5, 2.05, 0.05))

# Cấu hình góc xoay quét (Rotation)
# Mặc định quét các góc vuông trong bản vẽ kỹ thuật BOM
ANGLES = [0, 90, 180, 270]

# Ngưỡng tin cậy tối thiểu để nhận dạng khớp mẫu (Confidence score threshold)
DEFAULT_THRESHOLD = 0.65

# Ngưỡng IoU tối đa của thuật toán lọc trùng lặp NMS
DEFAULT_IOU_THRESHOLD = 0.3
