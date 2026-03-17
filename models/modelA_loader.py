# models/modelA_loader.py
# Load Model A (CNN + Transformer fusion).
# Minor fixes: avoid hard-coded weight strings on older torchvision.

import torch
import torch.nn as nn
from torchvision import models
import timm
from pathlib import Path
from config.settings import DEVICE, MODEL_A_PATH
import logging

logger = logging.getLogger("uvicorn.error")


class CNN_Transformer_Fusion(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # EfficientNet backbone
        try:
            self.cnn = models.efficientnet_b4(weights="IMAGENET1K_V1")
            self.cnn.classifier = nn.Identity()
            cnn_out = 1792
        except Exception:
            # fallback in case torchvision version differs
            self.cnn = models.efficientnet_b4(pretrained=True)
            self.cnn.classifier = nn.Identity()
            cnn_out = 1792

        # transformer backbone
        self.transformer = timm.create_model("vit_base_patch16_224", pretrained=True)
        self.transformer.head = nn.Identity()
        trans_out = 768

        self.fusion = nn.Sequential(
            nn.Linear(cnn_out + trans_out, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        cnn_feat = self.cnn(x)
        trans_feat = self.transformer(x)
        fused = torch.cat([cnn_feat, trans_feat], dim=1)
        return self.fusion(fused)


def load_modelA():
    model = CNN_Transformer_Fusion(num_classes=2).to(DEVICE)
    try:
        if Path(MODEL_A_PATH).exists():
            ckpt = torch.load(MODEL_A_PATH, map_location=DEVICE)
            state = ckpt.get("model_state", ckpt.get("model", ckpt))
            model.load_state_dict(state, strict=False)
            logger.info("Model A loaded from %s", MODEL_A_PATH)
        else:
            logger.warning("Model A checkpoint not found at %s", MODEL_A_PATH)
    except Exception as e:
        logger.exception("Error loading Model A: %s", e)
    model.eval()
    return model
