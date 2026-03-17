#
# # pipelines/multimedia_pipeline.py
# # Multimedia (video + audio) inference pipeline with consistent preprocessing
#
# import shutil
# import subprocess
# from pathlib import Path
# import torch
# import torch.nn.functional as F
# from PIL import Image
#
# from utils.transforms import (
#     tmp_dir,
#     extract_frames_with_ffmpeg,
#     load_audio_file,
#     waveform_to_mel,
#     preprocess_image_pil,
# )
# from pipelines.video_pipeline import detect_and_crop
# from config.settings import DEVICE
# from models.modelC_loader import load_modelC
#
# # Lazy load
# MODEL_C = None
# LABEL_MAP = {0: "Real", 1: "Fake"}
#
#
# def get_model():
#     """Load Model C once on first use."""
#     global MODEL_C
#     if MODEL_C is None:
#         print("🔄 Loading Model C (Multimodal)...")
#         MODEL_C = load_modelC()
#     return MODEL_C
#
#
# def preprocess_frames(video_path: str, fps: int = 1, max_frames: int = 10):
#     """Extract frames and apply same preprocessing as modelA used in training."""
#     td = tmp_dir()
#     frames = extract_frames_with_ffmpeg(video_path, td, fps=fps, max_frames=max_frames)
#     if not frames:
#         shutil.rmtree(td, ignore_errors=True)
#         raise ValueError("No frames extracted from video")
#
#     processed = []
#     for f in frames:
#         img = Image.open(f).convert("RGB")
#         img = detect_and_crop(img)  # same crop used in video pipeline
#         # use preprocess_image_pil to get identical normalization and size
#         t = preprocess_image_pil(img)     # -> [1,3,224,224]
#         t = t.squeeze(0)                  # -> [3,224,224]
#         processed.append(t)
#
#     imgs_tensor = torch.stack(processed)  # [T, 3, 224, 224]
#     shutil.rmtree(td, ignore_errors=True)
#     return imgs_tensor
#
#
# def preprocess_audio(audio_path: str):
#     """Load and preprocess audio (same as modelB used in training)."""
#     waveform, sr = load_audio_file(audio_path)
#     mel = waveform_to_mel(waveform)  # waveform_to_mel returns [1, n_mels, T]
#     # ensure result shape is [1, n_mels, T]
#     if mel.dim() == 2:
#         mel = mel.unsqueeze(0)
#     return mel
#
#
# def infer_multimedia(video_path: str, audio_path: str = None, fps: int = 1, max_frames: int = 10):
#     """
#     If audio_path is None, extract audio from video using ffmpeg.
#     Otherwise, use the provided audio path.
#     """
#     model = get_model()
#     td = tmp_dir()
#
#     try:
#         # --- Video Preprocessing ---
#         frames_tensor = preprocess_frames(video_path, fps=fps, max_frames=max_frames)
#         # modelC expects [B, T, 3, 224, 224]
#         frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE)  # [1, T, 3, 224, 224]
#
#         # --- Audio Extraction ---
#         if audio_path is None:
#             wav_out = Path(td) / "extracted_audio.wav"
#             cmd = [
#                 "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
#                 "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_out),
#             ]
#             subprocess.run(cmd, check=False)
#             audio_path_use = str(wav_out)
#         else:
#             audio_path_use = audio_path
#
#         # --- Audio Preprocessing ---
#         mel = preprocess_audio(audio_path_use)  # [1, n_mels, T]
#         # modelB expects [B, 1, n_mels, T]
#         if mel.dim() == 3:
#             mels_tensor = mel.unsqueeze(0)       # -> [1, 1, n_mels, T]
#         elif mel.dim() == 4:
#             mels_tensor = mel                     # already batch+channel
#         else:
#             raise ValueError(f"Unexpected mel dim: {mel.shape}")
#
#         mels_tensor = mels_tensor.to(DEVICE).float()
#
#         # --- Inference ---
#         with torch.no_grad():
#             out = model(frames_tensor, mels_tensor)
#             # model may return logits or (logits, v_emb, a_emb)
#             logits = out[0] if isinstance(out, tuple) else out
#             probs = F.softmax(logits, dim=1)
#             conf, pred = torch.max(probs, dim=1)
#
#         # Debug info (optional)
#         print(f"[multimedia] Frames: {list(frames_tensor.shape)}, Audio: {list(mels_tensor.shape)}")
#         print(f"[multimedia] Pred: {int(pred.item())}, Conf: {float(conf.item()):.4f}")
#
#         return {
#             "label": LABEL_MAP[int(pred.item())],
#             "confidence": float(conf.item()),
#             "frames_shape": list(frames_tensor.shape),
#             "mel_shape": list(mels_tensor.shape),
#         }
#
#     except Exception as e:
#         return {"error": str(e)}
#
#     finally:
#         shutil.rmtree(td, ignore_errors=True)
# pipelines/multimedia_pipeline.py
# Multimedia inference using the same detect_and_crop and transforms as video/image.

import shutil
import subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import logging

from utils.transforms import (
    tmp_dir,
    extract_frames_with_ffmpeg,
    load_audio_file,
    waveform_to_mel,
    preprocess_image_pil,
)
from utils.preprocess_shared import detect_and_crop
from config.settings import DEVICE
from models.modelC_loader import load_modelC

logger = logging.getLogger("uvicorn.error")

MODEL_C = None
LABEL_MAP = {0: "Real", 1: "Fake"}


def get_model():
    global MODEL_C
    if MODEL_C is None:
        logger.info("Loading Model C (Multimodal).")
        MODEL_C = load_modelC()
    return MODEL_C


def preprocess_frames(video_path: str, fps: int = 1, max_frames: int = 10):
    td = tmp_dir()
    frames = extract_frames_with_ffmpeg(video_path, td, fps=fps, max_frames=max_frames)
    if not frames:
        shutil.rmtree(td, ignore_errors=True)
        raise ValueError("No frames extracted from video")

    processed = []
    for f in frames:
        img = Image.open(f).convert("RGB")
        crop = detect_and_crop(img, augment=False)
        t = preprocess_image_pil(crop)  # [1,3,224,224]
        t = t.squeeze(0)  # [3,224,224]
        processed.append(t)
        img.close()

    imgs_tensor = torch.stack(processed)  # [T, 3, 224, 224]
    shutil.rmtree(td, ignore_errors=True)
    return imgs_tensor


def preprocess_audio(audio_path: str):
    waveform, sr = load_audio_file(audio_path)
    mel = waveform_to_mel(waveform)  # [1, n_mels, T]
    if mel.dim() == 2:
        mel = mel.unsqueeze(0)
    return mel


def infer_multimedia(video_path: str, audio_path: str = None, fps: int = 1, max_frames: int = 10):
    model = get_model()
    td = tmp_dir()
    try:
        frames_tensor = preprocess_frames(video_path, fps=fps, max_frames=max_frames)
        frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE)  # [1, T, 3, 224, 224]

        if audio_path is None:
            wav_out = Path(td) / "extracted_audio.wav"
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_out),
            ]
            subprocess.run(cmd, check=False)
            audio_path_use = str(wav_out)
        else:
            audio_path_use = audio_path

        mel = preprocess_audio(audio_path_use)
        if mel.dim() == 3:
            mels_tensor = mel.unsqueeze(0)  # -> [1, 1, n_mels, T]
        elif mel.dim() == 4:
            mels_tensor = mel
        else:
            raise ValueError(f"Unexpected mel dim: {mel.shape}")

        mels_tensor = mels_tensor.to(DEVICE).float()

        with torch.no_grad():
            out = model(frames_tensor, mels_tensor)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)

        return {
            "label": LABEL_MAP[int(pred.item())],
            "confidence": float(conf.item()),
            "frames_shape": list(frames_tensor.shape),
            "mel_shape": list(mels_tensor.shape),
        }
    except Exception as e:
        logger.exception("Multimedia inference failed for %s: %s", video_path, e)
        return {"error": str(e)}
    finally:
        shutil.rmtree(td, ignore_errors=True)
