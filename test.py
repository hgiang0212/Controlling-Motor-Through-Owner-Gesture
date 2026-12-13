# -*- coding: utf-8 -*-
# @File : test.py

import os
import cv2
import time
import argparse
import warnings
import numpy as np

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage

warnings.filterwarnings('ignore')

MODEL_PATH = "./resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"


def draw_result(frame, bbox, label, score):
    """Vẽ bbox + text kết quả lên frame."""
    x, y, w, h = bbox

    if label == 1:                              # index 1 = Real
        color = (255, 0, 0)                     # Xanh dương
        text  = f"Real: {score:.2f}"
    else:                                       # 0 hoặc 2 = Fake
        color = (0, 0, 255)                     # Đỏ
        text  = f"Fake: {score:.2f}"

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        frame, text,
        (x, max(y - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )


def process_frame(frame, model_test, image_cropper):
    """Detect + anti-spoof tất cả khuôn mặt trong frame. Trả về frame đã vẽ."""
    # --- 1. Detect tất cả khuôn mặt ---
    bboxes = model_test.get_bboxes(frame)
    if not bboxes:
        return frame

    # --- 2. Với từng khuôn mặt: crop + inference ---
    for bbox in bboxes:
        param = {
            "org_img": frame,
            "bbox": bbox,
            "scale": model_test.scale,
            "out_w": model_test.input_size,
            "out_h": model_test.input_size,
            "crop": True,
        }
        try:
            crop = image_cropper.crop(**param)
        except Exception:
            continue

        prediction = model_test.predict(crop)   # (1, 3)
        label = int(np.argmax(prediction))
        score = float(prediction[0][label])

        draw_result(frame, bbox, label, score)

    return frame


def run_video_stream(source, model_path=MODEL_PATH,
                     save_video=None, show_fps=True):
    # --- 1. Khởi tạo detector + anti-spoof (1 lần duy nhất) ---
    print("[INFO] Loading models...")
    model_test = AntiSpoofPredict(model_path=model_path, det_thresh=0.6)
    image_cropper = CropImage()
    print(f"[INFO] Device: {model_test.device}")
    print(f"[INFO] Model : {os.path.basename(model_path)}  "
          f"scale={model_test.scale}  size={model_test.input_size}")

    # --- 2. Mở nguồn video ---
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được nguồn video: {source}")
        return

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Source: {src_w}x{src_h} @ {src_fps:.1f} FPS")

    # --- 3. (Tuỳ chọn) Writer để lưu video output ---
    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video, fourcc, src_fps, (src_w, src_h))
        print(f"[INFO] Saving to: {save_video}")

    # --- 4. Vòng lặp xử lý ---
    prev_time = time.time()
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            frame = cv2.flip(frame, 1)
            frame = process_frame(frame, model_test, image_cropper)

            # FPS
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            if show_fps:
                cv2.putText(
                    frame, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

            if writer is not None:
                writer.write(frame)

            cv2.imshow("Anti-Spoofing Video Stream", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"[INFO] Done. Processed {frame_count} frames.")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0",
                        help="0 = webcam, hoặc đường dẫn file video")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--save_video", type=str, default=None,
                        help="Đường dẫn file output (vd: out.mp4)")
    parser.add_argument("--no_fps", action="store_true",
                        help="Ẩn FPS overlay")
    args = parser.parse_args()

    # Chuyển "0" → int 0, còn lại giữ str (đường dẫn)
    src = int(args.source) if args.source.isdigit() else args.source

    run_video_stream(
        source=src,
        model_path=args.model_path,
        save_video=args.save_video,
        show_fps=not args.no_fps,
    )