"""Cross-Encoder dùng CHUNG cho thực nghiệm (v8_run_vimfr.py) và phục vụ (src/serving/reranker.py).

Giữ đúng kiến trúc của V6: PhoBERT-base + Linear(768, 1) trên vector [CLS], đầu ra sigmoid ∈ [0, 1].
Checkpoint: thư mục HuggingFace (model.safetensors, tokenizer) + linear_head.pt
(khóa "linear_state_dict", "best_epoch", "val_loss").
Chỉ định nghĩa lớp ở MỘT nơi để thực nghiệm và ứng dụng không thể lệch nhau.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class CrossEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.linear = nn.Linear(768, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.linear(cls).squeeze(-1))  # điểm 0–1


def load_cross_encoder(ckpt_dir, device):
    """Trả về (model ở chế độ eval, tokenizer, dict từ linear_head.pt)."""
    ckpt_dir = Path(ckpt_dir)
    head_file = ckpt_dir / "linear_head.pt"
    if not head_file.exists():
        raise FileNotFoundError(f"Thiếu {head_file}: không phải thư mục cross-encoder V6 đầy đủ.")
    model = CrossEncoder(str(ckpt_dir)).to(device).eval()
    try:
        head = torch.load(head_file, map_location=device, weights_only=False)
    except TypeError:
        head = torch.load(head_file, map_location=device)
    model.linear.load_state_dict(head["linear_state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    return model, tokenizer, head