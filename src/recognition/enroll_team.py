# File: enroll_team.py
import os
import cv2
import numpy as np
from src.recognition.face_align import align_face_112
from src.anti_spoof_predict import Detection
from src.recognition.recognizer import ArcFaceRecognizer
DATASET_DIR = "team_photos"  # Cấu trúc: team_photos/Ten_Thanh_Vien/img1.jpg
OUTPUT_DB = "team_db.npz"

def build_database(recognizer):
    member_names = []
    member_embs = []

    for name in sorted(os.listdir(DATASET_DIR)):
        folder = os.path.join(DATASET_DIR, name)
        if not os.path.isdir(folder):
            continue

        embs_for_person = []
        for fname in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue

            # Gọi SCRFD bạn đã làm để lấy bbox và 5 keypoints
            bboxes, kpss = Detection.detect(img)
            if len(bboxes) == 0:
                continue

            # Chọn khuôn mặt có diện tích lớn nhất trong ảnh mẫu
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            main_idx = int(np.argmax(areas))

            aligned = align_face_112(img, kpss[main_idx])
            if aligned is None:
                continue

            emb = recognizer.get_embedding(aligned)
            embs_for_person.append(emb)

        if embs_for_person:
            # Tính vector tâm cụm (Mean Embedding) rồi chuẩn hóa L2 lại
            mean_emb = np.mean(embs_for_person, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-6)
            member_names.append(name)
            member_embs.append(mean_emb)
            print(f"[OK] {name}: đã gộp từ {len(embs_for_person)} ảnh mẫu.")

    np.savez(
        OUTPUT_DB,
        names=np.array(member_names),
        embeddings=np.array(member_embs, dtype=np.float32)
    )
    print(f"[DONE] Đã lưu cơ sở dữ liệu nhóm vào {OUTPUT_DB}")
if __name__ == "__main__":
    recognizer = ArcFaceRecognizer(use_cuda=False)
    build_database(recognizer)