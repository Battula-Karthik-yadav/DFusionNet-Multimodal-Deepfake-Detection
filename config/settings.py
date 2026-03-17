#config/settings.py
import os
import torch
from pathlib import Path

# --- SAFETY PATCH: prevent torchcodec DLL import ---
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_LOGS"] = "off"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# optional: disable torchcodec loading (safe no-op if not installed)
try:
    import torchcodec
    del torchcodec
except Exception:
    pass

# --- PATH SETUP ---
BASE_DIR = Path(__file__).resolve().parent.parent

# --- MODEL CHECKPOINT PATHS ---
MODEL_A_PATH = BASE_DIR / "models" / "best_model.pth"
MODEL_B_PATH = BASE_DIR / "models" / "best_asvspoof.pth"
MODEL_C_PATH = BASE_DIR / "models" / "modelC_crossfusion_best.pth"

# --- DEVICE CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- UPLOADS DIRECTORY ---
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
