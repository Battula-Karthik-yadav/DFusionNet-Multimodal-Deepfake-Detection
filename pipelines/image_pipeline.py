# # pipelines/image_pipeline.py
# # Image inference pipeline (lazy model load for faster startup)
#
# from pathlib import Path
# import torch
# import torch.nn.functional as F
#
# from utils.transforms import (
#     preprocess_image_pil,
#     preprocess_image_path,
#     image_from_bytes,
# )
# from config.settings import DEVICE
#
# from models.modelA_loader import load_modelA
#
# MODEL = None  # Model will be loaded only when needed
# LABEL_MAP = {0: "Real", 1: "Fake"}
#
#
# def get_model():
#     """Load the model once when first used."""
#     global MODEL
#     if MODEL is None:
#         print("🔄 Loading Model A (Image)...")
#         MODEL = load_modelA()
#     return MODEL
#
#
# def infer_image_from_path(path: str):
#     model = get_model()
#     t = preprocess_image_path(path).to(DEVICE)
#     with torch.no_grad():
#         logits = model(t)
#         probs = F.softmax(logits, dim=1)
#         conf, pred = torch.max(probs, dim=1)
#     return {
#         "label": LABEL_MAP[int(pred.item())],
#         "confidence": float(conf.item()),
#     }
#
#
# def infer_image_from_bytes(data: bytes):
#     pil = image_from_bytes(data)
#     return infer_image_from_pil(pil)
#
#
# def infer_image_from_pil(pil_img):
#     model = get_model()
#     t = preprocess_image_pil(pil_img).to(DEVICE)
#     with torch.no_grad():
#         logits = model(t)
#         probs = F.softmax(logits, dim=1)
#         conf, pred = torch.max(probs, dim=1)
#     return {
#         "label": LABEL_MAP[int(pred.item())],
#         "confidence": float(conf.item()),
#     }
# pipelines/image_pipeline.py
# Image inference pipeline.
# Uses shared detect_and_crop to match ModelA training preprocessing.

from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import logging

from utils.transforms import preprocess_image_pil, image_from_bytes
from utils.preprocess_shared import detect_and_crop
from config.settings import DEVICE
from models.modelA_loader import load_modelA

logger = logging.getLogger("uvicorn.error")

MODEL = None
LABEL_MAP = {0: "Real", 1: "Fake"}


def get_model():
    """Lazy-load Model A once."""
    global MODEL
    if MODEL is None:
        logger.info("Loading Model A (Image).")
        MODEL = load_modelA()
    return MODEL


def _run_model_on_tensor(tensor: torch.Tensor):
    """Helper that runs the model and returns label/confidence."""
    model = get_model()
    tensor = tensor.to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return {"label": LABEL_MAP[int(pred.item())], "confidence": float(conf.item())}


def infer_image_from_path(path: str):
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        logger.exception("Failed to open image %s: %s", path, e)
        return {"error": f"failed_to_open_image: {str(e)}"}

    # deterministic inference by default (no augmentation)
    crop = detect_and_crop(img, augment=False)
    t = preprocess_image_pil(crop)
    return _run_model_on_tensor(t)


def infer_image_from_bytes(data: bytes):
    try:
        pil = image_from_bytes(data)
    except Exception as e:
        logger.exception("Failed to read image from bytes: %s", e)
        return {"error": f"bad_image_bytes: {str(e)}"}
    return infer_image_from_pil(pil)


def infer_image_from_pil(pil_img: Image.Image):
    try:
        crop = detect_and_crop(pil_img, augment=False)
        t = preprocess_image_pil(crop)
        return _run_model_on_tensor(t)
    except Exception as e:
        logger.exception("Image inference failed: %s", e)
        return {"error": f"inference_error: {str(e)}"}
