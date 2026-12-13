
db = np.load("team_db.npz", allow_pickle=True)
DB_NAMES = db["names"]
DB_EMBS = db["embeddings"]

recognizer = ArcFaceRecognizer("w600k_mbf.onnx", use_cuda=True)

PASS_STREAK_REQ = 10   # Đúng 10 frames liên tiếp mới mở khóa động cơ
FAIL_STREAK_REQ = 15   # Sai/giả mạo 15 frames liên tiếp thì kích hoạt cảnh báo
COSINE_THRESH = 0.45   # Ngưỡng phân biệt thành viên nhóm và người lạ

pass_streak = 0
fail_streak = 0
last_candidate = None

# --- BÊN TRONG VÒNG LẶP TRẠNG THÁI XÁC THỰC (STATE_FACE_AUTH) ---
bboxes, kpss = scrfd_detector.detect(frame)

if len(bboxes) == 0:
    pass_streak = 0
    fail_streak = 0
else:
    # Lấy người đứng gần camera nhất (khung mặt lớn nhất) để xác thực
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    idx = int(np.argmax(areas))
    bbox = bboxes[idx]
    kps = kpss[idx]
    x1, y1, x2, y2 = map(int, bbox[:4])

    # 1. Kiểm tra Anti-Spoofing (MiniFASNetV2 bạn đã làm)
    is_real, fas_score = anti_spoof_predictor.predict(frame, bbox)

    if not is_real:
        # Chặn sớm: Không chạy ArcFace khi phát hiện giả mạo
        pass_streak = 0
        fail_streak += 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"FAKE ({fas_score:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        # 2. Người thật -> Căn chỉnh mặt 112x112 và chạy ArcFace
        aligned = align_face_112(frame, kps)
        if aligned is not None:
            emb = recognizer.get_embedding(aligned)
            is_member, name, sim_score = recognizer.match(
                emb, DB_NAMES, DB_EMBS, threshold=COSINE_THRESH
            )

            if is_member:
                # Đảm bảo cùng 1 thành viên được nhận diện ổn định liên tiếp
                if name == last_candidate:
                    pass_streak += 1
                else:
                    last_candidate = name
                    pass_streak = 1
                fail_streak = 0

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ({sim_score:.2f}) [{pass_streak}/{PASS_STREAK_REQ}]",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                if pass_streak >= PASS_STREAK_REQ:
                    # MỞ KHÓA THÀNH CÔNG -> Lưu lại thông tin User A cho giai đoạn vẽ kí hiệu đa người
                    active_user_name = name
                    active_user_emb = emb
                    active_user_bbox = (x1, y1, x2, y2)
                    current_state = STATE_AIR_WRITING
                    pass_streak = 0
            else:
                pass_streak = 0
                fail_streak += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, f"STRANGER ({sim_score:.2f})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    if fail_streak >= FAIL_STREAK_REQ:
        cv2.putText(frame, "CANH BAO: KHONG CO QUYEN DIEU KHIEN!", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 3)
        # Bật còi cảnh báo / giữ khóa động cơ tại đây