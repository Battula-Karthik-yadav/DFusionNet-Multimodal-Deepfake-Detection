# # utils/transforms.py
# from pathlib import Path
# from typing import Tuple, List
# import io
# import tempfile
# import subprocess
#
# from PIL import Image
# import numpy as np
# import torch
# import torchaudio
# import torchvision.transforms as T
#
# # ---- IMAGE PREPROCESS ----
# IMG_SIZE = 224
# _image_transform = T.Compose([
#     T.Resize((IMG_SIZE, IMG_SIZE)),
#     T.ToTensor(),
#     T.Normalize(mean=[0.485, 0.456, 0.406],
#                 std=[0.229, 0.224, 0.225])
# ])
#
# def image_from_bytes(data: bytes) -> Image.Image:
#     return Image.open(io.BytesIO(data)).convert("RGB")
#
# def preprocess_image_pil(img: Image.Image) -> torch.Tensor:
#     return _image_transform(img).unsqueeze(0)
#
# def preprocess_image_path(path: str) -> torch.Tensor:
#     img = Image.open(path).convert("RGB")
#     return preprocess_image_pil(img)
#
# # ---- AUDIO PREPROCESS ----
# TARGET_SR = 16000
# N_MELS = 80
# N_FFT = 512
# HOP_LENGTH = 160
#
# _mel_transform = torchaudio.transforms.MelSpectrogram(
#     sample_rate=TARGET_SR,
#     n_fft=N_FFT,
#     hop_length=HOP_LENGTH,
#     n_mels=N_MELS
# )
# _db = torchaudio.transforms.AmplitudeToDB()
#
# def load_audio_file(path: str) -> Tuple[torch.Tensor, int]:
#     wav, sr = torchaudio.load(path)
#     if wav.shape[0] > 1:
#         wav = wav.mean(dim=0, keepdim=True)
#     if sr != TARGET_SR:
#         wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
#         sr = TARGET_SR
#     wav = wav / (wav.abs().max() + 1e-6)
#     return wav, sr
#
# def waveform_to_mel(waveform: torch.Tensor) -> torch.Tensor:
#     mel = _mel_transform(waveform)
#     mel_db = _db(mel)
#     mel_db = (mel_db - mel_db.mean()) / (mel_db.std(unbiased=False) + 1e-6)
#     return mel_db
#
# # ---- VIDEO -> FRAMES ----
# def extract_frames_with_ffmpeg(video_path: str, out_dir: str, fps: int = 1, max_frames: int = 5) -> List[str]:
#     out_dir_p = Path(out_dir)
#     out_dir_p.mkdir(parents=True, exist_ok=True)
#     out_pattern = str(out_dir_p / "frame_%06d.jpg")
#     cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
#            "-vf", f"fps={fps}", "-qscale:v", "2", out_pattern]
#     subprocess.run(cmd, check=False)
#     frames = sorted([str(p) for p in out_dir_p.glob("*.jpg")])
#     if len(frames) > max_frames:
#         idxs = np.linspace(0, len(frames)-1, max_frames, dtype=int)
#         frames = [frames[i] for i in idxs]
#     return frames
#
# def frames_to_tensor(frame_paths: List[str]) -> torch.Tensor:
#     imgs = []
#     for p in frame_paths:
#         img = Image.open(p).convert("RGB")
#         t = _image_transform(img)
#         imgs.append(t)
#     return torch.stack(imgs)
#
# def tmp_dir():
#     return tempfile.mkdtemp(prefix="dfapi_")
# utils/transforms.py
# Image and audio preprocessing utilities with small hardening.

from pathlib import Path
from typing import Tuple, List
import io
import os
import tempfile
import subprocess

from PIL import Image
import numpy as np
import torch
import torchaudio
import torchvision.transforms as T
import soundfile as sf

# ---- IMAGE PREPROCESS ----
IMG_SIZE = 224
_image_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])


def image_from_bytes(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise ValueError(f"invalid_image_bytes: {e}")


def preprocess_image_pil(img: Image.Image) -> torch.Tensor:
    return _image_transform(img).unsqueeze(0)


def preprocess_image_path(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return preprocess_image_pil(img)


# ---- AUDIO PREPROCESS ----
TARGET_SR = 16000
N_MELS = 80
N_FFT = 512
HOP_LENGTH = 160

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SR,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)
_db = torchaudio.transforms.AmplitudeToDB()


def load_audio_file(path: str) -> Tuple[torch.Tensor, int]:
    # wav, sr = torchaudio.load(path)
    # # merge channels to mono
    # if wav.shape[0] > 1:
    #     wav = wav.mean(dim=0, keepdim=True)
    # if sr != TARGET_SR:
    #     wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    #     sr = TARGET_SR
    # # safe normalize
    # wav = wav / (wav.abs().max() + 1e-6)
    # return wav, sr
    try:
        # Try reading natively first (works for .wav, .flac, .ogg)
        audio_array, sr = sf.read(path, dtype='float32')
    except Exception:
        # Fallback for formats like .m4a or .mp3 using ffmpeg
        temp_wav = tempfile.mktemp(suffix=".wav", prefix="dfapi_audio_")
        try:
            # Use ffmpeg to convert the m4a/mp3 to a temporary wav file silently
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path, temp_wav],
                check=True
            )
            # Read the new temporary wav file
            audio_array, sr = sf.read(temp_wav, dtype='float32')
        except Exception as e:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
            raise RuntimeError(f"Failed to read audio file {path} even with ffmpeg fallback: {e}")

        # Clean up the temporary file
        if os.path.exists(temp_wav):
            os.remove(temp_wav)

    # Convert to PyTorch tensor
    if audio_array.ndim == 1:
        wav = torch.from_numpy(audio_array).unsqueeze(0)  # Shape: [1, T]
    else:
        wav = torch.from_numpy(audio_array).t()  # Shape: [C, T]

    # merge channels to mono
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Resample if necessary
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
        sr = TARGET_SR

    # safe normalize
    wav = wav / (wav.abs().max() + 1e-6)

    return wav, sr

def waveform_to_mel(waveform: torch.Tensor) -> torch.Tensor:
    mel = _mel_transform(waveform)
    mel_db = _db(mel)
    # Standardize per-sample
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std(unbiased=False) + 1e-6)
    return mel_db


# ---- VIDEO -> FRAMES ----
def extract_frames_with_ffmpeg(video_path: str, out_dir: str, fps: int = 1, max_frames: int = 5) -> List[str]:
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_pattern = str(out_dir_p / "frame_%06d.jpg")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
           "-vf", f"fps={fps}", "-qscale:v", "2", out_pattern]
    # run ffmpeg; ignore non-zero to avoid crashes in production. frames list will be empty on failure.
    subprocess.run(cmd, check=False)
    frames = sorted([str(p) for p in out_dir_p.glob("*.jpg")])
    if len(frames) > max_frames:
        idxs = np.linspace(0, len(frames)-1, max_frames, dtype=int)
        frames = [frames[i] for i in idxs]
    return frames


def frames_to_tensor(frame_paths: List[str]) -> torch.Tensor:
    imgs = []
    for p in frame_paths:
        img = Image.open(p).convert("RGB")
        t = _image_transform(img)
        imgs.append(t)
        img.close()
    return torch.stack(imgs)


def tmp_dir():
    return tempfile.mkdtemp(prefix="dfapi_")
