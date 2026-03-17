# # pipelines/audio_pipeline.py
# # Audio inference pipeline (lazy model load for faster startup)
#
# from pathlib import Path
# import torch
# import torch.nn.functional as F
#
# from utils.transforms import load_audio_file, waveform_to_mel
# from config.settings import DEVICE
# from models.modelB_loader import load_modelB
#
# MODEL = None  # Will load only when needed
# LABEL_MAP = {0: "Real", 1: "Fake"}
#
#
# def get_model():
#     """Load Model B once on first use."""
#     global MODEL
#     if MODEL is None:
#         print("🔄 Loading Model B (Audio)...")
#         MODEL = load_modelB()
#     return MODEL
#
#
# def infer_audio_from_path(path: str):
#     model = get_model()
#     wav, sr = load_audio_file(path)
#     mel = waveform_to_mel(wav)  # [1, n_mels, T]
#     x = mel.unsqueeze(0).to(DEVICE)  # model expects [B, 1, n_mels, T]
#     with torch.no_grad():
#         logits = model(x)
#         probs = F.softmax(logits, dim=1)
#         conf, pred = torch.max(probs, dim=1)
#     return {
#         "label": LABEL_MAP[int(pred.item())],
#         "confidence": float(conf.item()),
#     }
#
#
# def infer_audio_from_waveform(waveform: torch.Tensor, sample_rate: int):
#     model = get_model()
#     mel = waveform_to_mel(waveform)
#     x = mel.unsqueeze(0).to(DEVICE)
#     with torch.no_grad():
#         logits = model(x)
#         probs = F.softmax(logits, dim=1)
#         conf, pred = torch.max(probs, dim=1)
#     return {
#         "label": LABEL_MAP[int(pred.item())],
#         "confidence": float(conf.item()),
#     }
# pipelines/audio_pipeline.py
# Audio inference pipeline (small hardening)

from pathlib import Path
import torch
import torch.nn.functional as F
import logging

from utils.transforms import load_audio_file, waveform_to_mel
from config.settings import DEVICE
from models.modelB_loader import load_modelB

logger = logging.getLogger("uvicorn.error")

MODEL = None
LABEL_MAP = {0: "Real", 1: "Fake"}


def get_model():
    global MODEL
    if MODEL is None:
        logger.info("Loading Model B (Audio).")
        MODEL = load_modelB()
    return MODEL


def _run_model_on_tensor(x: torch.Tensor):
    model = get_model()
    x = x.to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return {"label": LABEL_MAP[int(pred.item())], "confidence": float(conf.item())}


def infer_audio_from_path(path: str):
    try:
        wav, sr = load_audio_file(path)
        mel = waveform_to_mel(wav)  # [1, n_mels, T]
        x = mel.unsqueeze(0).to(DEVICE)  # [B, 1, n_mels, T]
        return _run_model_on_tensor(x)
    except Exception as e:
        logger.exception("Audio inference failed for %s: %s", path, e)
        return {"error": f"inference_error: {str(e)}"}


def infer_audio_from_waveform(waveform: torch.Tensor, sample_rate: int):
    try:
        mel = waveform_to_mel(waveform)
        x = mel.unsqueeze(0).to(DEVICE)
        return _run_model_on_tensor(x)
    except Exception as e:
        logger.exception("Audio inference from waveform failed: %s", e)
        return {"error": f"inference_error: {str(e)}"}
