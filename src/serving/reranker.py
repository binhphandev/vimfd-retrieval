"""Giai đoạn 2 của ViMFR lúc phục vụ: Cross-Encoder chấm lại các ứng viên của dual-encoder.

Khớp data/annotation/benchmark_runs/run_vimfr.py (V8): cặp (truy vấn đã tách từ, text_seg sản phẩm), truncation + max_length=256,
điểm sigmoid, FP16 trên GPU. Truy vấn phải là chuỗi ĐÃ qua preprocess_query/segment_text.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import torch

from src.models.cross_encoder import load_cross_encoder

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, ckpt_dir, device: torch.device, *, max_length: int = 256,
                 batch_size: int = 50, fp16: bool = True):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.fp16 = bool(fp16) and device.type == "cuda"
        self.model, self.tok, head = load_cross_encoder(self.ckpt_dir, device)
        self.best_epoch = head.get("best_epoch")
        self.val_loss = head.get("val_loss")
        self._lock = threading.Lock()  # endpoint chạy trong threadpool: tránh nhiều lô 50x256 chồng lên GPU
        log.info(f"Cross-Encoder: {self.ckpt_dir.name} (epoch {self.best_epoch}, val_loss={self.val_loss}), "
                 f"fp16={self.fp16}, max_length={max_length}")

    @torch.inference_mode()
    def score(self, query_seg: str, doc_texts: list[str]) -> np.ndarray:
        """Điểm ∈ [0, 1] cho từng (query_seg, doc), cùng thứ tự với doc_texts."""
        out: list[float] = []
        with self._lock:
            for i in range(0, len(doc_texts), self.batch_size):
                docs = doc_texts[i:i + self.batch_size]
                enc = self.tok([query_seg] * len(docs), docs, truncation=True,
                               max_length=self.max_length, padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.autocast(device_type=self.device.type, enabled=self.fp16):
                    s = self.model(**enc)
                out.extend(s.float().cpu().tolist())
        return np.asarray(out, dtype=np.float32)

    def info(self) -> dict:
        return {"checkpoint": self.ckpt_dir.name, "best_epoch": self.best_epoch,
                "val_loss": self.val_loss, "max_length": self.max_length, "fp16": self.fp16}