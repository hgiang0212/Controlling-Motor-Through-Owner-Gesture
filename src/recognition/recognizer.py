import cv2
import numpy as np
import onnxruntime as ort

class ArcFaceRecognizer:
    def __init__(self, model_path="./resources/recognition_models/w600k_mbf.onnx", use_cuda=True):
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, aligned_face_bgr):
        """Nhận ảnh mặt 112x112 (BGR), trả về vector 512 chiều đã chuẩn hóa L2."""
        # swapRB=True để đổi BGR -> RGB và chuẩn hóa về [-1, 1] cùng lúc
        blob = cv2.dnn.blobFromImage(
            aligned_face_bgr,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True
        )
        emb = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        # Chuẩn hóa L2
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-6)

    @staticmethod
    def match(query_emb, db_names, db_embs, threshold=0.45):
        """
        So khớp vector hiện tại với toàn bộ database của nhóm.
        Trả về: (is_member, best_name, best_score)
        """
        # Tính Cosine Similarity với toàn bộ thành viên bằng 1 phép nhân ma trận
        scores = np.dot(db_embs, query_emb)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= threshold:
            return True, str(db_names[best_idx]), best_score
        return False, "Unknown", best_score