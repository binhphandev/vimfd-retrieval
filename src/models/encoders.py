"""
src/models/encoders.py — Backbone ảnh (CLIP ViT-B/32) và văn bản (PhoBERT-base) của ViMFR.

Đầu vào:
    VisualEncoder.forward(pixel_values)             : FloatTensor [B, 3, 224, 224] đã chuẩn hóa
                                                        theo IMAGE_MEAN/IMAGE_STD của config.py.
    TextEncoder.forward(input_ids, attention_mask)   : LongTensor [B, MAX_TEXT_LENGTH], cùng kích
                                                        thước, sinh bởi tokenizer PhoBERT.
Đầu ra: cả hai trả vector đặc trưng thô (chưa L2-normalize) — VisualEncoder trả (B, 768) từ
    pooler_output của CLIP, TextEncoder trả (B, 768) từ CLS token. ProjectionHead (projection.py)
    chịu trách nhiệm đưa về EMBED_DIM và L2-normalize, không làm ở đây (single responsibility).

Cả hai encoder đều freeze toàn bộ backbone rồi chỉ unfreeze UNFREEZE_LAST_N block cuối + layer-norm
liên quan (config.UNFREEZE_LAST_N) — tiết kiệm VRAM/thời gian train vì backbone đã pretrain tốt,
chỉ cần fine-tune nông để khớp miền dữ liệu thời trang tiếng Việt.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, CLIPVisionModel

from config import CLIP_MODEL, PHOBERT_MODEL, UNFREEZE_LAST_N


def _freeze_all(module: nn.Module) -> None:
    """Đóng băng toàn bộ tham số của module (bước 1 của mọi encoder ở đây)."""
    for param in module.parameters():
        param.requires_grad = False


def _unfreeze_blocks(blocks, extra_layernorms: list[nn.Module], n_last: int) -> None:
    """Mở lại N block cuối (bước 2) cùng các layer-norm liên quan.

    Dùng chung cho VisualEncoder và TextEncoder để tránh hai bản sao logic lệch nhau
    khi sửa sau này (mục 5, rule_code_writing.txt).
    """
    if n_last <= 0:
        return
    for block in blocks[-n_last:]:
        for param in block.parameters():
            param.requires_grad = True
    for ln in extra_layernorms:
        for param in ln.parameters():
            param.requires_grad = True


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CLIPVisionModel.from_pretrained(CLIP_MODEL)
        self._freeze_then_unfreeze()

    def _freeze_then_unfreeze(self) -> None:
        _freeze_all(self.backbone)
        # CLIPVisionModel có thể trả về trực tiếp (encoder/post_layernorm ở gốc) hoặc
        # lồng trong .vision_model tùy phiên bản transformers — xử lý cả hai dạng checkpoint.
        if hasattr(self.backbone, "vision_model"):
            blocks = self.backbone.vision_model.encoder.layers
            post_ln = self.backbone.vision_model.post_layernorm
        else:
            blocks = self.backbone.encoder.layers
            post_ln = self.backbone.post_layernorm
        _unfreeze_blocks(blocks, [post_ln], UNFREEZE_LAST_N)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pooler_output = CLS token đã qua post_layernorm → shape (B, 768)
        output = self.backbone(pixel_values=pixel_values)
        return output.pooler_output


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(PHOBERT_MODEL)
        self._freeze_then_unfreeze()

    def _freeze_then_unfreeze(self) -> None:
        _freeze_all(self.backbone)
        blocks = self.backbone.encoder.layer
        # Luôn mở layer-norm của embeddings (không phải post-encoder) — khác CLIP vì
        # PhoBERT (RoBERTa) không có post_layernorm riêng ở cuối encoder.
        _unfreeze_blocks(blocks, [self.backbone.embeddings.LayerNorm], UNFREEZE_LAST_N)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Lấy CLS token — index 0 của sequence
        cls_output = output.last_hidden_state[:, 0, :]   # shape (B, 768)
        return cls_output
