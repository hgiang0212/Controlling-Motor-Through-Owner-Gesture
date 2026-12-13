
import os
import torch
import torch.nn.functional as F
import numpy as np
from insightface.model_zoo import get_model

from src.model_lib.MiniFASNet import MiniFASNetV2
from src.data_io import transform as trans
from src.utility import get_kernel, parse_model_name





class Detection:
    """
    Face detector dùng SCRFD_2.5G_KPS (qua insightface).
    Tự động tải model về ~/.insightface/models/ lần đầu chạy.

    - get_bbox(img)   -> [x, y, w, h]      (tương thích code cũ, 1 mặt)
    - get_bboxes(img) -> [[x, y, w, h], ...]  (nhiều mặt)
    - detect(img)     -> bboxes(N,5), kpss(N,5,2)
    """

    def __init__(self, det_size=(640, 640), ctx_id=0, det_thresh=0.5,
                 model_path = "./resources/detection_models/scrfd_2.5g_bnkps.onnx"):
        # Dùng get_model() trỏ file ONNX local — KHÔNG tải qua mạng
        self.detector = get_model(model_path)
        self.detector.prepare(ctx_id=ctx_id, input_size=det_size)

        self.det_size   = det_size
        self.det_thresh = det_thresh
        self.detector_confidence = det_thresh   # giữ tên cũ để tương thích

    # ---------------- Public API ----------------
    def detect(self, img):
        """Trả về bboxes (N,5) [x1,y1,x2,y2,score] và kpss (N,5,2)."""
        bboxes, kpss = self.detector.detect(
            img, input_size=self.det_size, max_num=0
        )
        return bboxes, kpss

    def get_bbox(self, img):
        """
        Tương thích code cũ: trả về [x, y, w, h] của mặt có score cao nhất.
        Nếu không có mặt nào -> trả None.
        """
        bboxes, _ = self.detect(img)
        if bboxes is None or len(bboxes) == 0:
            return None

        idx = int(np.argmax(bboxes[:, 4]))
        if bboxes[idx, 4] < self.detector_confidence:
            return None

        x1, y1, x2, y2 = bboxes[idx, :4]
        bbox = [int(x1), int(y1), int(x2 - x1 + 1), int(y2 - y1 + 1)]
        return bbox

    def get_bboxes(self, img):
        """Trả về list [[x, y, w, h], ...] cho tất cả khuôn mặt (dùng cho video)."""
        bboxes, _ = self.detect(img)
        if bboxes is None or len(bboxes) == 0:
            return []
        return [[int(x1), int(y1), int(x2 - x1 + 1), int(y2 - y1 + 1)]
                for x1, y1, x2, y2, _ in bboxes]


class AntiSpoofPredict(Detection):
    def __init__(self,
                 model_path="./resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth",
                 det_size=(640, 640),
                 det_thresh=0.6):
        # --- Device ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ctx_id = 0 if self.device.type == "cuda" else -1

        # --- Detector ---
        super().__init__(det_size=det_size, ctx_id=ctx_id, det_thresh=det_thresh)

        # --- Load MiniFASNetV2 (1 lần duy nhất) ---
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

        h_input, w_input, model_type, self.scale = parse_model_name(
            os.path.basename(model_path)
        )
        if model_type != "MiniFASNetV2":
            raise ValueError(
                f"Class này chỉ hỗ trợ MiniFASNetV2, nhận được: {model_type}"
            )

        self.input_size = h_input
        self.model_path = model_path
        self.model = self._load_model(model_path, h_input, w_input)

        # Transform 1 lần duy nhất
        self._transform = trans.Compose([trans.ToTensor()])

    def _load_model(self, model_path,h_input,w_input):
        self.kernel_size = get_kernel(h_input, w_input,)
        self.model = MiniFASNetV2(conv6_kernel=self.kernel_size).to(self.device)

        # load model weight
        state_dict = torch.load(model_path, map_location=self.device)
        keys = iter(state_dict)
        first_layer_name = keys.__next__()
        if first_layer_name.find('module.') >= 0:
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for key, value in state_dict.items():
                name_key = key[7:]
                new_state_dict[name_key] = value
            self.model.load_state_dict(new_state_dict)
        else:
            self.model.load_state_dict(state_dict)
        return self.model

    def predict(self, img):
        test_transform = trans.Compose([
            trans.ToTensor(),
        ])
        img = test_transform(img)
        img = img.unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            result = self.model.forward(img)
            result = F.softmax(result).cpu().numpy()
        return result










