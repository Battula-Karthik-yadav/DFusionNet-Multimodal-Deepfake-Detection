# models/modelC_loader.py
# Load Model C (Audio-Visual fusion).

import torch
import torch.nn as nn
from pathlib import Path
from config.settings import DEVICE, MODEL_C_PATH
from models.modelA_loader import CNN_Transformer_Fusion
from models.modelB_loader import CNNTransformerAudio
import logging

logger = logging.getLogger("uvicorn.error")


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=256, heads=4, dropout=0.1):
        super().__init__()
        self.attn_va = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.attn_av = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.norm_v = nn.LayerNorm(dim)
        self.norm_a = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, v_feat, a_feat):
        v_tok = v_feat.unsqueeze(1)
        a_tok = a_feat.unsqueeze(1)
        v2a, _ = self.attn_va(v_tok, a_tok, a_tok)
        a2v, _ = self.attn_av(a_tok, v_tok, v_tok)
        v_out = self.norm_v(v_tok + v2a).squeeze(1)
        a_out = self.norm_a(a_tok + a2v).squeeze(1)
        fused = (v_out + a_out) / 2
        return self.classifier(fused)


class AVFusionModel(nn.Module):
    def __init__(self, modelA, modelB, fusion):
        super().__init__()
        self.modelA = modelA
        self.modelB = modelB
        self.fusion = fusion

    def forward(self, frames, mels):
        # frames: [B, T, 3, 224, 224]
        B, T, C, H, W = frames.shape
        frames = frames.view(B * T, C, H, W)
        v = self.modelA(frames)  # returns features
        v = v.view(B, T, -1).mean(dim=1)  # [B, feat_dim]
        a = self.modelB(mels)  # [B, feat_dim]
        return self.fusion(v, a)


def load_modelC():
    modelA = CNN_Transformer_Fusion(num_classes=256)
    modelB = CNNTransformerAudio(num_classes=256)
    fusion = CrossAttentionFusion()
    model = AVFusionModel(modelA, modelB, fusion).to(DEVICE)

    try:
        if Path(MODEL_C_PATH).exists():
            ckpt = torch.load(MODEL_C_PATH, map_location=DEVICE)
            state = ckpt.get("model_state", ckpt.get("model", ckpt))
            model.load_state_dict(state, strict=False)
            logger.info("Model C loaded from %s", MODEL_C_PATH)
        else:
            logger.warning("Model C checkpoint not found at %s", MODEL_C_PATH)
    except Exception as e:
        logger.exception("Error loading Model C: %s", e)

    model.eval()
    return model
