# models/modelB_loader.py
# Load Model B (Audio CNN + Transformer).

import torch
import torch.nn as nn
from pathlib import Path
from config.settings import DEVICE, MODEL_B_PATH
import logging

logger = logging.getLogger("uvicorn.error")


class SmallSpectroCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.conv(x)


class CNNTransformerAudio(nn.Module):
    def __init__(self, num_classes=2, target_n_mels=80):
        super().__init__()
        self.cnn = SmallSpectroCNN()
        self.conv_out_ch = 128
        self.target_n_mels = target_n_mels

        self.proj = nn.Conv1d(
            in_channels=self.conv_out_ch * (self.target_n_mels // 4),
            out_channels=256,
            kernel_size=1
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.2,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        feat = self.cnn(x)  # [B, 128, mel/4, T/4]
        B, C, M, T = feat.shape
        feat = feat.view(B, C * M, T)
        feat = self.proj(feat).permute(0, 2, 1)
        trans_out = self.transformer(feat)
        pooled = self.pool(trans_out.transpose(1, 2)).squeeze(-1)
        return self.classifier(pooled)


def load_modelB():
    model = CNNTransformerAudio(num_classes=2).to(DEVICE)
    try:
        if Path(MODEL_B_PATH).exists():
            ckpt = torch.load(MODEL_B_PATH, map_location=DEVICE)
            state = ckpt.get("model_state", ckpt.get("model", ckpt))
            model.load_state_dict(state, strict=False)
            logger.info("Model B loaded from %s", MODEL_B_PATH)
        else:
            logger.warning("Model B checkpoint not found at %s", MODEL_B_PATH)
    except Exception as e:
        logger.exception("Error loading Model B: %s", e)
    model.eval()
    return model
