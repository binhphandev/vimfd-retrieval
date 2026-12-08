"""
SearchEngine — khớp với train_colab.ipynb.

Mọi truy vấn đều so với IMAGE index (product_image.index), giống notebook:
    Text  -> Image : cos(encode_text(segment(query)), embedding ảnh sản phẩm)   (search_text)
    Image -> Image : cos(encode_image(ảnh upload),    embedding ảnh sản phẩm)   (search_image)
Text index (product_text.index) KHÔNG còn được API dùng.

Quy tắc xử lý query chữ: preprocess_query (clean_text + VnCoreNLP RDRSegmenter, chữ thường) trong
src/serving/text_utils.py, đúng pipeline tạo text_seg của dữ liệu train (kiểu "áo_thun").

Khi có cả chữ và ảnh: hai điểm cosine nằm ở hai thang khác nhau (T->I thấp hơn I->I nhiều),
nên mỗi tín hiệu được chuẩn hóa z-score trên toàn gallery trước khi trộn:
    score = (1 - w) * z(T->I) + w * z(I->I)
Chỉ có một loại truy vấn thì score = cosine thô (xếp hạng y hệt notebook).

Giai đoạn 2 (ViMFR, CE_ENABLED=True): sau khi lọc giá/màu, cross-encoder (reranker.py) chấm lại CE_TOP_K
ứng viên đầu; hạng còn lại (tới CANDIDATES) giữ thứ tự dual-encoder. Chỉ áp dụng cho truy vấn THUẦN CHỮ,
sort="rel", rerank=True (cross-encoder chỉ đọc văn bản). Điểm được nhớ đệm theo (truy vấn tách từ, K1 sản phẩm đầu).
Tìm kiếm dùng FAISS `IndexFlatIP.search` trên embedding ảnh hiện hành; kết quả được ánh xạ về thứ tự catalog.

Vào : config.py, checkpoint dual-encoder, product_image.index + mapping + .meta.json, SPLIT_DIR/*.jsonl,
      checkpoints/cross_encoder_best/ (nếu CE_ENABLED).
Ra  : dict theo schemas.SearchOut / ProductOut (không ghi file).
Giá thiếu = 0: khi có bộ lọc giá, các sản phẩm giá 0 bị loại (không rõ giá nên không thể khẳng định nằm trong khoảng).

Khi khởi động engine kiểm tra index có khớp checkpoint và dữ liệu hiện tại hay không; mọi thao tác nặng
(nạp model, index, JVM, làm nóng GPU) chỉ làm một lần ở đây.
"""

import json
import logging
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

import faiss
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

import config as cfg
from src.models.model import ViMFRModel, load_state_dict_compat
from src.serving.catalog import (
    COLOR_VOCAB,
    ckpt_fingerprint,
    extract_colors,
    get_eval_transform,
    load_products,
    meta_path,
    prepare_query_image,
    primary_image,
    resolve_image,
    strip_colors,
)
from src.serving.reranker import Reranker
from src.serving.text_utils import preprocess_query

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
IDENTICAL_THR = 0.9995  # cosine >= ngưỡng này coi là ảnh trùng hệt (như evaluate.py)
CANDIDATES = 200  # số kết quả tối đa giữ lại sau xếp hạng (rồi mới phân trang / sắp xếp giá)

BRAND_FIELD = getattr(cfg, "BRAND_FIELD", "shop")
CATEGORY_FIELD = getattr(cfg, "CATEGORY_FIELD", "category")

KEYWORDS = [
    "áo sơ mi", "áo thun", "áo khoác", "quần", "trắng", "đen", "xanh", "be", "xám",
    "slim fit", "slim", "oxford", "linen", "polo", "bomber", "kaki",
]


def parse_query(text: str) -> list[str]:
    t = (text or "").lower()
    return [k for k in KEYWORDS if re.search(rf"(^|\s){re.escape(k)}(\s|$)", t)]


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def _price(p: dict) -> float:
    """Schema: "price": {"current": 59000, "original": null, "currency": "VND"}."""
    v = p.get("price")
    if isinstance(v, dict):
        v = v.get("current") or v.get("original")
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _load_index(index_file, mapping_file) -> tuple[faiss.Index, np.ndarray, list[str]]:
    index = faiss.read_index(str(index_file))
    emb = index.reconstruct_n(0, index.ntotal).astype(np.float32)  # chỉ dùng được với IndexFlat*
    with open(mapping_file, encoding="utf-8") as f:
        mapping = json.load(f)
    return index, emb, [str(mapping[str(i)]) for i in range(index.ntotal)]


class SearchEngine:
    def __init__(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info(f"Device: {self.dev}")
        allow_stale = bool(getattr(cfg, "ALLOW_STALE_INDEX", False))

        # --- model: cùng checkpoint với index ---
        ckpt = torch.load(cfg.CHECKPOINT_BEST, map_location=self.dev)
        self.model = ViMFRModel()
        load_state_dict_compat(self.model, ckpt[cfg.CKPT_MODEL_KEY])
        self.model.to(self.dev).eval()
        self.tok = AutoTokenizer.from_pretrained(cfg.PHOBERT_MODEL)
        self.tf = get_eval_transform()
        preprocess_query("áo sơ mi")  # nạp sẵn VnCoreNLP (JVM) lúc khởi động

        # --- index ảnh ---
        _stored_index, emb, ids = _load_index(
            cfg.FAISS_IMAGE_INDEX_FILE,
            cfg.FAISS_IMAGE_MAPPING_FILE,
        )
        self.meta = self._check_checkpoint(allow_stale)

        # --- dữ liệu hiện tại (SPLIT_DIR) ---
        catalog = {str(p[cfg.PRODUCT_ID_FIELD]): p for p in load_products()}
        stale = [i for i in ids if i not in catalog]
        if stale:
            msg = (f"Image index có {len(stale)}/{len(ids)} id không nằm trong dữ liệu hiện tại "
                   f"({cfg.SPLIT_DIR}), ví dụ {stale[:3]}. Hãy build lại index: python -m src.indexing.build_index")
            if not allow_stale:
                raise RuntimeError(msg)
            log.warning(msg)
        rows = [r for r, i in enumerate(ids) if i in catalog]
        self.emb = emb[rows]
        self.pids = [ids[r] for r in rows]
        self.pos = {p: n for n, p in enumerate(self.pids)}
        self.items = [catalog[p] for p in self.pids]
        self.faiss_index = faiss.IndexFlatIP(self.emb.shape[1])
        self.faiss_index.add(np.ascontiguousarray(self.emb, dtype=np.float32))
        not_indexed = len(catalog) - len(self.pids)
        if not_indexed:
            log.warning(f"{not_indexed} sản phẩm không có trong image index (thiếu ảnh) nên không tìm được")

        self.price = np.array([_price(it) for it in self.items], dtype=np.float32)
        self.cmask = self._build_color_masks()
        # Thứ tự mặc định khi không có truy vấn: hoán vị cố định (seed) để các shop/loại được trộn đều
        self.browse_order = np.random.default_rng(0).permutation(len(self.pids))
        self.img_url = [self._image_url(it) for it in self.items]

        # --- giai đoạn 2 (ViMFR): cross-encoder sắp xếp lại K1 ứng viên đầu của dual-encoder ---
        self.rerank_k = int(getattr(cfg, "CE_TOP_K", 50))
        # Bộ nhớ đệm điểm cross-encoder: (truy vấn đã tách từ, K1 sản phẩm đầu) -> điểm. Đổi trang hoặc gọi lại cùng
        # truy vấn không phải chấm lại 50 cặp (vài giây trên CPU). Đổi bộ lọc giá/màu làm đổi K1 đầu thì tự tính lại.
        self._ce_cache: OrderedDict = OrderedDict()
        self._ce_cache_size = int(getattr(cfg, "CE_CACHE_SIZE", 64))
        self._ce_lock = threading.Lock()
        self.reranker = self._load_reranker()
        field = getattr(cfg, "MODEL_TEXT_FIELD", "text_seg")  # cùng quy tắc với run_vimfr.get_text (V8)
        self.texts = [it.get(field) or it.get("text") or it.get("name", "") for it in self.items]
        if self.reranker is not None:
            n_fb = sum(1 for it in self.items if not it.get(field))
            if n_fb:
                log.warning(f"{n_fb}/{len(self.items)} sản phẩm thiếu `{field}`: cross-encoder đọc text/name thay thế")
            self.reranker.score("áo_sơ_mi", self.texts[: self.rerank_k])  # làm nóng (CUDA, cuDNN)
        self._enc_text("áo_sơ_mi")                                          # làm nóng encoder text và ảnh,
        self._enc_image(Image.new("RGB", (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), (255, 255, 255)))  # tránh request đầu bị chậm
        log.info(f"Engine ready: {len(self.pids)} products (image index), "
                 f"pipeline={'ViMFR 2 giai đoạn, K1=%d' % self.rerank_k if self.reranker else 'dual-encoder'}")

    @staticmethod
    def _load_reranker() -> Reranker | None:
        """CE_ENABLED=True mà thiếu checkpoint thì DỪNG (như kiểm tra index), không âm thầm hạ về dual-encoder."""
        if not getattr(cfg, "CE_ENABLED", False):
            log.warning("CE_ENABLED=False: chỉ chạy giai đoạn 1 (dual-encoder), KHÔNG phải ViMFR đầy đủ")
            return None
        ce_dir = Path(getattr(cfg, "CE_CHECKPOINT_DIR", "checkpoints/cross_encoder_best"))
        ce_dir = ce_dir if ce_dir.is_absolute() else ROOT / ce_dir
        if not ce_dir.is_dir():
            raise RuntimeError(f"CE_ENABLED=True nhưng không thấy thư mục cross-encoder: {ce_dir}")
        return Reranker(
            ce_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            max_length=int(getattr(cfg, "CE_MAX_LENGTH", 256)),
            batch_size=int(getattr(cfg, "CE_BATCH_SIZE", 50)),
            fp16=bool(getattr(cfg, "CE_FP16", True)),
        )

    def pipeline_info(self) -> dict:
        if self.reranker is None:
            return {"stages": 1, "name": "dual-encoder"}
        return {"stages": 2, "name": "ViMFR", "rerank_top_k": self.rerank_k, "cross_encoder": self.reranker.info()}

    def _build_color_masks(self) -> dict[str, np.ndarray]:
        """Màu chuẩn của mỗi sản phẩm = màu trong trường `colors` ∪ màu trong tên (không dùng mô tả vì nhiễu)."""
        sets = [
            set(extract_colors(" ".join(map(str, it.get("colors") or [])))) | set(extract_colors(it.get("name", "")))
            for it in self.items
        ]
        masks = {c: np.array([c in s for s in sets]) for c in COLOR_VOCAB}
        log.info("Màu chuẩn hóa: " + ", ".join(f"{c}={int(m.sum())}" for c, m in masks.items() if m.any()))
        return masks

    # ---------- kiểm tra index ----------
    @staticmethod
    def _check_checkpoint(allow_stale: bool) -> dict:
        mp = meta_path(cfg.FAISS_IMAGE_INDEX_FILE)
        if not mp.exists():
            log.warning(f"Không thấy {mp.name}: index được build bằng bản build_index cũ, "
                        "không kiểm tra được checkpoint. Nên build lại index.")
            return {}
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("fingerprint") != ckpt_fingerprint(cfg.CHECKPOINT_BEST):
            msg = (f"Image index được build từ checkpoint khác với {cfg.CHECKPOINT_BEST} "
                   f"(index: {meta.get('checkpoint')}). Build lại index hoặc đặt đúng CHECKPOINT_BEST.")
            if not allow_stale:
                raise RuntimeError(msg)
            log.warning(msg)
        return meta

    # ---------- encode ----------
    @torch.inference_mode()
    def _enc_text(self, qseg: str) -> np.ndarray:
        """qseg = truy vấn ĐÃ qua preprocess_query (tách từ một lần ở search(), dùng cho cả hai giai đoạn)."""
        enc = self.tok(qseg, max_length=cfg.MAX_TEXT_LENGTH, padding=True,
                       truncation=True, return_tensors="pt")
        e = self.model.encode_text(enc["input_ids"].to(self.dev), enc["attention_mask"].to(self.dev))
        return e[0].float().cpu().numpy()

    @torch.inference_mode()
    def _enc_image(self, img: Image.Image) -> np.ndarray:
        # Ảnh gallery là ảnh vuông đệm trắng 224x224 -> ảnh upload phải đi qua to_square, nếu không
        # CenterCrop sẽ cắt mất hai bên của ảnh dọc/ngang.
        x = self.tf(prepare_query_image(img)).unsqueeze(0).to(self.dev)
        return self.model.encode_image(x)[0].float().cpu().numpy()

    # ---------- helpers ----------
    @staticmethod
    def _image_url(p: dict) -> str:
        """Ưu tiên ảnh local (phục vụ qua /media), không có thì dùng URL gốc của shop."""
        img = primary_image(p) or {}
        rp = resolve_image(img.get(cfg.IMAGE_PATH_FIELD, ""))
        if rp:
            try:
                return "/media/" + quote(rp.relative_to(Path(cfg.IMAGE_DIR)).as_posix())
            except ValueError:
                pass
        return img.get("url", "")

    def _card(self, n: int, score=None, st=None, si=None, ce=None) -> dict:
        p = self.items[n]
        f = lambda v: None if v is None else round(float(v), 4)
        return {
            "id": self.pids[n],
            "name": p.get("name", ""),
            "price": self.price[n].item(),
            "brand": p.get(BRAND_FIELD, ""),
            "category": p.get(CATEGORY_FIELD, ""),
            "image_url": self.img_url[n],
            "url": p.get("url", ""),
            "source": p.get("source", ""),
            "colors": [str(c) for c in (p.get("colors") or [])],
            "score": f(score),
            "score_text": f(st),     # cosine text -> image
            "score_image": f(si),    # cosine image -> image
            "score_ce": f(ce),       # điểm cross-encoder ∈ [0, 1], chỉ có ở K1 ứng viên đã được sắp xếp lại
        }

    def _filter_mask(self, price_min, price_max) -> np.ndarray:
        m = np.ones(len(self.pids), dtype=bool)
        if price_min is not None or price_max is not None:
            m &= self.price > 0  # giá thiếu được lưu là 0; không thể khẳng định nằm trong khoảng giá
        if price_min is not None:
            m &= self.price >= price_min
        if price_max is not None:
            m &= self.price <= price_max
        return m

    def _faiss_scores(self, query_embedding: np.ndarray) -> np.ndarray:
        """Dùng FAISS cho cosine search và ánh xạ điểm về đúng thứ tự gallery."""
        if len(self.pids) == 0:
            return np.empty(0, dtype=np.float32)
        query = np.ascontiguousarray(query_embedding.reshape(1, -1), dtype=np.float32)
        norm = np.linalg.norm(query, axis=1, keepdims=True)
        query = query / np.clip(norm, 1e-9, None)
        scores, indices = self.faiss_index.search(query, len(self.pids))
        result = np.full(len(self.pids), -np.inf, dtype=np.float32)
        result[indices[0]] = scores[0]
        return result

    @staticmethod
    def _color_policy(q: str, colors: list[str]) -> tuple[str, list[str], list[str]]:
        """Bộ lọc màu người dùng chọn THẮNG màu trong mô tả: nếu query có màu nhưng không trùng màu đang lọc
        thì bỏ từ màu đó khỏi query trước khi encode (tránh model kéo về màu này, bộ lọc giữ màu kia).
        Trả về (query dùng để encode, màu trong query gốc, màu đã bỏ)."""
        qc = extract_colors(q)
        if not (colors and qc) or set(qc) & set(colors):
            return q, qc, []
        stripped = strip_colors(q, set(qc))
        return (stripped, qc, qc) if stripped else (q, qc, [])

    # ---------- public ----------
    def search(self, *, text: str = "", image: Image.Image | None = None, w: float = 0.5,
               colors=(), price_min=None, price_max=None,
               sort: str = "rel", page: int = 1, page_size: int = 12, rerank: bool = True) -> dict:
        t0 = time.perf_counter()
        colors = [c for c in colors if c in self.cmask]
        q0 = text.strip() if text else ""
        q, query_colors, dropped = self._color_policy(q0, colors)
        qseg = preprocess_query(q) if q else ""   # tách từ MỘT lần, dùng cho cả dual-encoder và cross-encoder
        st = self._faiss_scores(self._enc_text(qseg)) if q else None            # T -> I
        si = self._faiss_scores(self._enc_image(image)) if image is not None else None  # I -> I
        # Không có chữ lẫn ảnh = chế độ duyệt: trả toàn bộ sản phẩm (không xếp hạng, không giới hạn 200)
        browse = st is None and si is None
        if browse:
            score = None
        elif st is not None and si is not None:
            score = (1 - w) * _z(st) + w * _z(si)
        else:
            score = st if st is not None else si

        # Xếp hạng theo giá đã lọc nhưng CHƯA lọc màu -> đếm số lượng từng màu (facet) trên top ứng viên
        mask = self._filter_mask(price_min, price_max)
        if browse:
            order = self.browse_order[mask[self.browse_order]]
        else:
            order = np.flatnonzero(mask)
            order = order[np.argsort(-score[order])]
        top = order if browse else order[:CANDIDATES]
        facets = [{"name": c, "count": int(m[top].sum())} for c, m in self.cmask.items()]
        facets = sorted((f for f in facets if f["count"] > 0 or f["name"] in colors), key=lambda f: -f["count"])

        if colors:
            keep = np.zeros(len(self.pids), dtype=bool)
            for c in colors:
                keep |= self.cmask[c]
            idx = order[keep[order]]
            idx = idx if browse else idx[:CANDIDATES]
        else:
            idx = top

        # Giai đoạn 2 (ViMFR): cross-encoder sắp xếp lại K1 ứng viên đầu SAU khi đã lọc giá/màu, phần còn lại
        # (hạng K1+1..200) giữ thứ tự dual-encoder. Chỉ áp dụng cho truy vấn thuần chữ xếp theo độ liên quan:
        # cross-encoder chỉ đọc văn bản nên không dùng được cho ảnh/ảnh+chữ, và sắp xếp theo giá thì bỏ qua thứ hạng.
        ce_map: dict[int, float] = {}
        if (rerank and self.reranker is not None and st is not None and si is None
                and sort == "rel" and qseg.strip() and len(idx)):
            head = idx[: self.rerank_k]
            key = (qseg, tuple(int(n) for n in head))
            with self._ce_lock:
                ce = self._ce_cache.get(key)
                if ce is not None:
                    self._ce_cache.move_to_end(key)
            if ce is None:
                ce = self.reranker.score(qseg, [self.texts[n] for n in head])
                if self._ce_cache_size > 0:
                    with self._ce_lock:
                        self._ce_cache[key] = ce
                        while len(self._ce_cache) > self._ce_cache_size:
                            self._ce_cache.popitem(last=False)
            perm = np.argsort(-ce, kind="stable")   # hòa điểm -> giữ thứ tự dual-encoder (như v8_run_vimfr)
            idx = np.concatenate([head[perm], idx[len(head):]])
            ce_map = {int(n): float(s) for n, s in zip(head, ce)}

        if sort in ("asc", "desc"):
            o = np.argsort(self.price[idx], kind="stable")
            idx = idx[o if sort == "asc" else o[::-1]]

        sel = idx[(page - 1) * page_size: page * page_size]
        g = lambda arr, n: None if arr is None else arr[n]
        return {
            "items": [self._card(n, None if browse else score[n], g(st, n), g(si, n), ce_map.get(int(n)))
                      for n in sel],
            "browse": browse,
            "reranked": bool(ce_map),
            "rerank_k": len(ce_map),
            "total": len(idx),
            "page": page,
            "parsed": parse_query(q0),
            "facets": facets,
            "query_colors": query_colors,
            "dropped": dropped,
            "took_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def get(self, pid: str) -> dict | None:
        n = self.pos.get(pid)
        if n is None:
            return None
        card = self._card(n)
        card["description"] = self.items[n].get("description", "")
        card["sizes"] = [str(x) for x in (self.items[n].get("sizes") or [])]
        return card

    def similar(self, pid: str, k: int = 4) -> list[dict] | None:
        """Sản phẩm giống nhất về ảnh (I -> I, như search_image trong notebook)."""
        n = self.pos.get(pid)
        if n is None:
            return None
        query = np.ascontiguousarray(self.emb[n:n + 1], dtype=np.float32)
        scores, indices = self.faiss_index.search(query, len(self.pids))
        s = np.full(len(self.pids), -np.inf, dtype=np.float32)
        s[indices[0]] = scores[0]
        s[n] = -np.inf  # bỏ chính nó
        # ~16-20% sản phẩm có ảnh trùng hệt sản phẩm khác (kiểm định dữ liệu): gợi ý bản sao ảnh không có ích,
        # nên bỏ các sản phẩm có cosine >= ngưỡng trùng hệt (cùng IDENTICAL_THR với evaluate.py).
        s[s >= IDENTICAL_THR] = -np.inf
        k = min(k, len(s) - 1)
        part = np.argpartition(-s, k - 1)[:k]            # không cần sắp xếp đủ 14.470 phần tử
        top = part[np.argsort(-s[part])]
        return [self._card(m, s[m], None, s[m]) for m in top if np.isfinite(s[m])]