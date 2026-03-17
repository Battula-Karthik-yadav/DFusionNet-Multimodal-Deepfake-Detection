# import shutil
# import torch
# import torch.nn.functional as F
# from PIL import Image, ImageEnhance
# import numpy as np
# import random
# from utils.transforms import tmp_dir, preprocess_image_pil, extract_frames_with_ffmpeg
# from pipelines.image_pipeline import get_model
# from config.settings import DEVICE
#
# from facenet_pytorch import MTCNN
# import cv2
#
# LABEL_MAP = {0: "Real", 1: "Fake"}
# TARGET_SIZE = (224, 224)
# MIN_FACE_SIDE = 64
# AUGMENT = True
#
# # -----------------------------
# # Face detection setup
# # -----------------------------
# try:
#     mtcnn = MTCNN(keep_all=False, device=DEVICE, post_process=False)
# except Exception as e:
#     print(f"[WARN] GPU MTCNN init failed ({e}), switching to CPU.")
#     mtcnn = MTCNN(keep_all=False, device="cpu", post_process=False)
#
# FACE_CASCADE = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# )
#
# # -----------------------------
# # FPS logic
# # -----------------------------
# FPS_SHORT = 5
# FPS_MED = 2
# FPS_LONG = 1
# SHORT_SECONDS = 8
# MED_SECONDS = 60
#
#
# def choose_fps(duration_seconds):
#     if duration_seconds <= SHORT_SECONDS:
#         return FPS_SHORT
#     if duration_seconds <= MED_SECONDS:
#         return FPS_MED
#     return FPS_LONG
#
#
# # -----------------------------
# # Simple augmentation
# # -----------------------------
# def augment_pil(img_pil):
#     if random.random() < 0.5:
#         img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)
#     if random.random() < 0.35:
#         img_pil = ImageEnhance.Brightness(img_pil).enhance(random.uniform(0.92, 1.08))
#     if random.random() < 0.25:
#         img_pil = ImageEnhance.Contrast(img_pil).enhance(random.uniform(0.92, 1.08))
#     return img_pil
#
#
# # -----------------------------
# # Face detection + cropping
# # -----------------------------
# def detect_and_crop(img: Image.Image):
#     boxes, _ = mtcnn.detect(img)
#     if boxes is None or len(boxes) == 0:
#         gray = np.array(img.convert("L"))
#         faces = FACE_CASCADE.detectMultiScale(
#             gray, scaleFactor=1.08, minNeighbors=4, minSize=(48, 48)
#         )
#         if len(faces) > 0:
#             x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
#             boxes = np.array([[x, y, x + w, y + h]])
#         else:
#             boxes = None
#
#     if boxes is None or len(boxes) == 0:
#         crop = img.resize(TARGET_SIZE, Image.BICUBIC)
#     else:
#         x1, y1, x2, y2 = boxes[0].astype(int)
#         pad = int(0.18 * max(x2 - x1, y2 - y1))
#         x0 = max(0, x1 - pad)
#         y0 = max(0, y1 - pad)
#         x3 = min(img.width, x2 + pad)
#         y3 = min(img.height, y2 + pad)
#         crop = img.crop((x0, y0, x3, y3))
#         if crop.width < MIN_FACE_SIDE or crop.height < MIN_FACE_SIDE:
#             crop = img.resize(TARGET_SIZE, Image.BICUBIC)
#         else:
#             crop = crop.resize(TARGET_SIZE, Image.BICUBIC)
#
#     if AUGMENT:
#         crop = augment_pil(crop)
#     return crop
#
#
# # -----------------------------
# # Main video inference
# # -----------------------------
# def infer_video(video_path: str, duration_sec=None, fps=None, max_frames=16):
#     td = tmp_dir()
#     try:
#         fps_final = fps if fps else choose_fps(duration_sec if duration_sec else 30)
#         frames = extract_frames_with_ffmpeg(video_path, td, fps=fps_final, max_frames=max_frames)
#
#         if len(frames) == 0:
#             return {"error": "no_frames"}
#
#         model = get_model()  # ✅ load model properly
#         processed_imgs = []
#
#         for f in frames:
#             try:
#                 img = Image.open(f).convert("RGB")
#                 img = detect_and_crop(img)
#                 t = preprocess_image_pil(img).to(DEVICE)  # ✅ consistent preprocessing
#                 processed_imgs.append(t)
#             except Exception:
#                 continue
#
#         if len(processed_imgs) == 0:
#             return {"error": "no_valid_frames"}
#
#         imgs_tensor = torch.cat(processed_imgs).to(DEVICE)
#
#         with torch.no_grad():
#             logits = model(imgs_tensor)
#             probs = F.softmax(logits, dim=1)
#             mean_prob = probs.mean(dim=0)
#             conf, pred = torch.max(mean_prob.unsqueeze(0), dim=1)
#
#         return {"label": LABEL_MAP[int(pred.item())], "confidence": float(conf.item())}
#
#     finally:
#         try:
#             shutil.rmtree(td)
#         except Exception:
#             pass
# pipelines/video_pipeline.py
# Video inference pipeline that uses shared detect_and_crop and shared transforms.

import shutil
import torch
import torch.nn.functional as F
from PIL import Image
import logging

from utils.transforms import tmp_dir, preprocess_image_pil, extract_frames_with_ffmpeg
from utils.preprocess_shared import detect_and_crop
from pipelines.image_pipeline import get_model  # reuse ModelA loader
from config.settings import DEVICE

logger = logging.getLogger("uvicorn.error")

LABEL_MAP = {0: "Real", 1: "Fake"}


# FPS heuristics
FPS_SHORT = 5
FPS_MED = 2
FPS_LONG = 1
SHORT_SECONDS = 8
MED_SECONDS = 60


def choose_fps(duration_seconds):
    if duration_seconds is None:
        return FPS_MED
    if duration_seconds <= SHORT_SECONDS:
        return FPS_SHORT
    if duration_seconds <= MED_SECONDS:
        return FPS_MED
    return FPS_LONG


def infer_video(video_path: str, duration_sec=None, fps=None, max_frames=16):
    td = tmp_dir()
    try:
        fps_final = fps if fps else choose_fps(duration_sec)
        frames = extract_frames_with_ffmpeg(video_path, td, fps=fps_final, max_frames=max_frames)
        if not frames:
            logger.warning("No frames extracted from %s", video_path)
            return {"error": "no_frames"}

        model = get_model()
        processed_imgs = []

        for f in frames:
            try:
                img = Image.open(f).convert("RGB")
                # use shared crop with augmentation off for video inference
                crop = detect_and_crop(img, augment=False)
                t = preprocess_image_pil(crop).to(DEVICE)
                processed_imgs.append(t)
                # close image to avoid file handle problems
                img.close()
            except Exception as e:
                logger.debug("Skipping frame %s due to %s", f, e)
                continue

        if len(processed_imgs) == 0:
            logger.warning("No valid frames after preprocessing for %s", video_path)
            return {"error": "no_valid_frames"}

        imgs_tensor = torch.cat(processed_imgs).to(DEVICE)

        with torch.no_grad():
            logits = model(imgs_tensor)
            probs = F.softmax(logits, dim=1)
            # average probs across frames for robust decision
            mean_prob = probs.mean(dim=0)
            conf, pred = torch.max(mean_prob.unsqueeze(0), dim=1)

        return {"label": LABEL_MAP[int(pred.item())], "confidence": float(conf.item())}

    except Exception as e:
        logger.exception("Video inference failed for %s: %s", video_path, e)
        return {"error": f"inference_error: {str(e)}"}
    finally:
        shutil.rmtree(td, ignore_errors=True)
