"""
src/models/projection.py — Đầu chiếu (projection head) dùng chung cho cả nhánh ảnh và văn bản.

Đầu vào : vector đặc trưng thô từ backbone, FloatTensor [B, in_dim] (768 cho cả CLIP và PhoBERT,
          xem encoders.py). Mỗi nhánh (ảnh/văn bản) dùng MỘT instance ProjectionHead riêng,
          không chia sẻ trọng số (xem model.py: visual_proj và text_proj tách biệt).
Đầu ra  : FloatTensor [B, EMBED_DIM] đã L2-normalize — bắt buộc normalize ở đây vì loss.py
          (InfoNCE) giả định image_embeds/text_embeds là vector đơn vị để tích vô hướng = cosine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import EMBED_DIM, PROJECTION_DROPOUT


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
            nn.Dropout(PROJECTION_DROPOUT),
            nn.Linear(EMBED_DIM, EMBED_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return F.normalize(x, p=2, dim=-1)  # L2-normalize vector đầu ra