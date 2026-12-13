import cv2
import numpy as np

# 5 tọa độ chuẩn của ArcFace trên ảnh đầu vào 112x112
ARCFACE_DST = np.array([
    [38.2946, 51.6963],  # Mắt trái
    [73.5318, 51.5014],  # Mắt phải
    [56.0252, 71.7366],  # Đầu mũi
    [41.5493, 92.3655],  # Khóe miệng trái
    [70.7299, 92.2041],  # Khóe miệng phải
], dtype=np.float32)

def align_face_112(frame, kps):
    """
    Căn chỉnh khuôn mặt từ frame gốc về kích thước chuẩn 112x112 bằng 5 keypoints của SCRFD.
    kps: numpy array shape (5, 2)
    """
    src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    # Tính ma trận biến đổi đồng dạng (chỉ xoay, thu phóng và tịnh tiến, không làm méo mặt)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
    if M is None:
        return None
    aligned = cv2.warpAffine(frame, M, (112, 112), borderValue=0.0)
    return aligned