# utils/preprocess_shared.py
# Shared face detection, cropping, and augmentation for image & video pipelines.

from PIL import Image, ImageEnhance
import numpy as np
import random
import cv2
from facenet_pytorch import MTCNN
from config.settings import DEVICE

TARGET_SIZE = (224, 224)
MIN_FACE_SIDE = 64
AUGMENT = True

# Initialize detectors once.
try:
    mtcnn = MTCNN(keep_all=False, device=DEVICE, post_process=False)
except Exception as e:
    # fallback to CPU if GPU init fails.
    print(f"[WARN] MTCNN init failed ({e}), switching to CPU.")
    mtcnn = MTCNN(keep_all=False, device="cpu", post_process=False)

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _augment_pil(img_pil: Image.Image) -> Image.Image:
    """Small photometric augmentations used during training."""
    if random.random() < 0.5:
        img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.35:
        img_pil = ImageEnhance.Brightness(img_pil).enhance(random.uniform(0.92, 1.08))
    if random.random() < 0.25:
        img_pil = ImageEnhance.Contrast(img_pil).enhance(random.uniform(0.92, 1.08))
    return img_pil


def detect_and_crop(img: Image.Image, augment: bool = AUGMENT) -> Image.Image:
    """
    Detect the largest face and crop with padding.
    Falls back to Haarcascade if MTCNN finds nothing.
    If no face found, returns a resized full-image crop.
    `augment=False` should be used for inference when you want deterministic outputs.
    """
    try:
        boxes, _ = mtcnn.detect(img)
    except Exception:
        boxes = None

    if boxes is None or len(boxes) == 0:
        # Haarcascade fallback
        gray = np.array(img.convert("L"))
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=4, minSize=(48, 48)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            boxes = np.array([[x, y, x + w, y + h]])
        else:
            boxes = None

    if boxes is None or len(boxes) == 0:
        # no face found -> center resize
        crop = img.resize(TARGET_SIZE, Image.BICUBIC)
    else:
        x1, y1, x2, y2 = boxes[0].astype(int)
        pad = int(0.18 * max(x2 - x1, y2 - y1))
        x0 = max(0, x1 - pad)
        y0 = max(0, y1 - pad)
        x3 = min(img.width, x2 + pad)
        y3 = min(img.height, y2 + pad)
        crop = img.crop((x0, y0, x3, y3))
        # if crop is too small, fallback to full image resize
        if crop.width < MIN_FACE_SIDE or crop.height < MIN_FACE_SIDE:
            crop = img.resize(TARGET_SIZE, Image.BICUBIC)
        else:
            crop = crop.resize(TARGET_SIZE, Image.BICUBIC)

    if augment:
        crop = _augment_pil(crop)

    return crop
