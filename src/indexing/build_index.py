"""
src/indexing/build_index.py — Build FAISS index từ checkpoint dual-encoder (ViMFR giai đoạn 1).

Đầu vào: checkpoint .pt (mặc định config.CHECKPOINT_BEST), data/splits/{train,val,test}.jsonl
    qua catalog.load_products, ảnh theo config.IMAGE_DIR.
Đầu ra (ghi nguyên tử: ghi file .tmp rồi đổi tên, không để lại index dở dang nếu bị ngắt):
    - FAISS_IMAGE_INDEX_FILE (IndexFlatIP, ảnh đại diện) + FAISS_IMAGE_MAPPING_FILE ({"0": "id", ...})
    - <FAISS_IMAGE_INDEX_FILE>.meta.json: dấu vân tay checkpoint để engine/evaluate từ chối index lệch
    - (--with-text) FAISS_INDEX_FILE + FAISS_MAPPING_FILE: text index thí nghiệm, API KHÔNG dùng

Cách dùng (từ thư mục gốc dự án):
    python -m src.indexing.build_index
    python -m src.indexing.build_index --checkpoint checkpoints/best_short_24112026.pt
    python -m src.indexing.build_index --batch-size 128 --num-workers 4 --fp16 --with-text

Lưu ý:
  - Index PHẢI build lại sau khi đổi split, checkpoint hoặc transform (rule_code_writing.txt mục 5).
  - Giải mã ảnh chạy ở các worker song song (--num-workers) vì đây là nút thắt chính, không phải GPU.
    Mặc định 0 trên Windows (spawn chậm, và transform phải pickle được), tối đa 4 trên hệ khác.
  - --fp16 nhanh hơn nhưng vector lệch ~1e-3 so với fp32; engine/evaluate dùng fp16 lúc truy vấn nên
    chỉ bật khi muốn khớp; mặc định tắt để giữ nguyên giá trị so với các index đã build trước đây.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import json
import logging
import os
import time
from typing import Optional

import faiss
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from tqdm import tqdm

from config import (
    CHECKPOINT_BEST,
    CKPT_EPOCH_KEY,
    CKPT_MODEL_KEY,
    CKPT_VAL_LOSS_KEY,
    EMBED_DIM,
    FAISS_IMAGE_INDEX_FILE,
    FAISS_IMAGE_MAPPING_FILE,
    FAISS_INDEX_FILE,
    FAISS_MAPPING_FILE,
    IMAGE_DIR,
    IMAGE_MEAN,
    IMAGE_PATH_FIELD,
    IMAGE_SIZE,
    IMAGE_STD,
    MAX_TEXT_LENGTH,
    MODEL_TEXT_FIELD,
    PHOBERT_MODEL,
    PRODUCT_ID_FIELD,
    SPLIT_DIR,
)
# Quy tắc dữ liệu/ảnh dùng CHUNG với API (src/serving/engine.py) và khớp train_colab.ipynb
from src.serving.catalog import (
    ckpt_fingerprint,
    get_eval_transform,
    load_products,
    primary_image,
    resolve_image,
    write_index_meta,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_image_transform() -> T.Compose:
    """Đúng transform eval lúc train (data/dataset.py). Ảnh gallery đã vuông 224x224 đệm trắng."""
    return get_eval_transform()


def load_all_products(split_dir: Path) -> list[dict]:
    """Toàn bộ sản phẩm từ SPLIT_DIR/{train,val,test}.jsonl."""
    return load_products(split_dir)


def default_num_workers() -> int:
    # Windows dùng spawn: khởi tạo worker chậm và buộc transform phải pickle được -> mặc định tắt.
    return 0 if os.name == "nt" else min(4, os.cpu_count() or 1)


def _autocast(device: torch.device, fp16: bool):
    return torch.autocast(device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda")


def _load_image_tensor(product: dict, transform: T.Compose) -> Optional[torch.Tensor]:
    """Load + preprocess ảnh đại diện của 1 sản phẩm (chỉ dùng cho smoke test). None nếu thiếu/lỗi."""
    meta = primary_image(product)
    path = resolve_image(meta.get(IMAGE_PATH_FIELD, "")) if meta else None
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            return transform(im.convert("RGB"))
    except OSError as e:
        log.warning(f"  Bỏ qua ảnh lỗi: {path} ({e})")
        return None


def load_model(checkpoint_path: Path, device: torch.device):
    """Load ViMFRModel. [CONTRACT] checkpoint phải có key CKPT_MODEL_KEY ('model_state_dict')."""
    from src.models.model import ViMFRModel, load_state_dict_compat

    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = ViMFRModel()
    load_state_dict_compat(model, ckpt[CKPT_MODEL_KEY])
    model.to(device).eval()

    val_loss = ckpt.get(CKPT_VAL_LOSS_KEY)
    val_loss = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "?"
    log.info(f"  epoch={ckpt.get(CKPT_EPOCH_KEY, '?')} | val_loss={val_loss}")
    return model


# ---------------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_all_products(
    products: list[dict],
    model,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 64,
    fp16: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Encode text_seg cấp sản phẩm → [N, 256] đã L2-norm, đúng thứ tự `products`.
    Chỉ dùng cho text index thí nghiệm (--with-text)."""
    texts, ids, n_fallback = [], [], 0
    for p in products:
        t = p.get(MODEL_TEXT_FIELD)
        if not (isinstance(t, str) and t.strip()):
            # Không có text_seg: text thô chưa tách từ sẽ lệch với lúc train nên chỉ cảnh báo.
            n_fallback += 1
            t = p.get("text") or p.get("name") or ""
        texts.append(str(t))
        ids.append(str(p[PRODUCT_ID_FIELD]))

    # Xếp theo độ dài + pad theo câu dài nhất của batch: tránh pad cứng 256 token cho mọi sản phẩm.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    chunks = []
    for s in tqdm(range(0, len(order), batch_size), desc="Encoding text"):
        enc = tokenizer([texts[i] for i in order[s:s + batch_size]], max_length=MAX_TEXT_LENGTH,
                        padding="longest", truncation=True, return_tensors="pt").to(device)
        with _autocast(device, fp16):
            # [CONTRACT] encode_text trả về [B, 256] đã L2-norm
            chunks.append(model.encode_text(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy())

    sorted_emb = np.vstack(chunks)
    embeddings = np.empty_like(sorted_emb)
    embeddings[order] = sorted_emb          # trả về đúng thứ tự products để khớp `ids`
    if n_fallback:
        log.warning(f"  {n_fallback} sản phẩm thiếu {MODEL_TEXT_FIELD!r}, đã dùng text/name chưa tách từ")
    log.info(f"Encoded {len(ids)} products → shape {embeddings.shape}")
    return np.ascontiguousarray(embeddings, dtype=np.float32), ids


class _PathImageDataset(Dataset):
    """Trả (chỉ số, tensor); tensor=None nếu ảnh hỏng — worker không log được nên để tiến trình chính báo."""

    def __init__(self, paths: list, transform: T.Compose) -> None:
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        try:
            with Image.open(self.paths[i]) as im:
                return i, self.transform(im.convert("RGB"))
        except OSError:
            return i, None


def _collate_skip_bad(batch):
    good = [(i, t) for i, t in batch if t is not None]
    pixel = torch.stack([t for _, t in good]) if good else None
    return [i for i, _ in good], pixel, [i for i, t in batch if t is None]


@torch.no_grad()
def encode_all_products_images(
    products: list[dict],
    model,
    transform: T.Compose,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    fp16: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Encode ảnh đại diện → ([N, 256] đã L2-norm, product_id cùng thứ tự). Sản phẩm thiếu/hỏng ảnh bị bỏ qua.
    Đường dẫn được resolve trước ở tiến trình chính (chỉ stat file); giải mã ảnh chạy ở worker song song
    để GPU không phải chờ CPU."""
    ids, paths, raw_paths = [], [], []
    n_missing, missing_examples = 0, []
    for p in products:
        meta = primary_image(p)
        raw = meta.get(IMAGE_PATH_FIELD, "") if meta else ""
        path = resolve_image(raw) if meta else None
        if path is None:
            n_missing += 1
            if raw and len(missing_examples) < 3:
                missing_examples.append(raw)
            continue
        ids.append(str(p[PRODUCT_ID_FIELD])); paths.append(path); raw_paths.append(raw)

    loader = DataLoader(
        _PathImageDataset(paths, transform), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=_collate_skip_bad, pin_memory=device.type == "cuda",
    )
    embs, keep, corrupt = [], [], []
    for idxs, pixel, bad in tqdm(loader, desc="Encoding images"):
        corrupt.extend(bad)
        if pixel is None:
            continue
        with _autocast(device, fp16):
            # [CONTRACT] encode_image trả về [B, 256] đã L2-norm
            emb = model.encode_image(pixel.to(device, non_blocking=True))
        embs.append(emb.float().cpu().numpy())
        keep.extend(idxs)

    n_skipped = n_missing + len(corrupt)
    if n_skipped:
        log.warning(f"  Bỏ qua {n_skipped}/{len(products)} sản phẩm: {n_missing} thiếu file, {len(corrupt)} ảnh hỏng")
        examples = missing_examples + [raw_paths[i] for i in corrupt[:3]]
        if examples:
            log.warning(f"  Ví dụ path lỗi: {examples[:3]}")
    if not embs:
        raise RuntimeError("Không encode được ảnh nào, kiểm tra lại IMAGE_PATH_FIELD / IMAGE_DIR / SPLIT_DIR trong config.")

    embeddings = np.ascontiguousarray(np.vstack(embs), dtype=np.float32)
    valid_ids = [ids[i] for i in keep]
    log.info(f"Encoded {len(valid_ids)} product images → shape {embeddings.shape}")
    return embeddings, valid_ids


# ---------------------------------------------------------------------------
# Build & save FAISS index
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, write) -> None:
    """Ghi qua file .tmp rồi đổi tên: ngắt giữa chừng không để lại index/mapping dở dang."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def build_and_save_index(
    embeddings: np.ndarray,
    product_ids: list[str],
    index_path: Path,
    mapping_path: Path,
) -> None:
    """Build IndexFlatIP (vector L2-norm → cosine) và lưu kèm mapping {"0": "id", ...}.
    engine.py dùng IndexFlatIP.search nên index bắt buộc là IndexFlat*."""
    n, dim = embeddings.shape
    assert dim == EMBED_DIM, f"Embedding dim {dim} != EMBED_DIM {EMBED_DIM}"
    assert n == len(product_ids), f"{n} vector nhưng {len(product_ids)} id"

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(index_path, lambda p: faiss.write_index(index, str(p)))
    mapping = {str(i): pid for i, pid in enumerate(product_ids)}
    _atomic_write(mapping_path, lambda p: p.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8"))
    log.info(f"  Saved {index.ntotal} vectors (dim={dim}) → {index_path} | mapping → {mapping_path}")


# ---------------------------------------------------------------------------
# Smoke test index
# ---------------------------------------------------------------------------

def _read_index(index_path: Path, mapping_path: Path):
    index = faiss.read_index(str(index_path))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    return index, mapping


def smoke_test(index_path: Path, mapping_path: Path, model, tokenizer, device) -> None:
    """Text index: thử 1 query, đi qua preprocess_query (tách từ) như API/text_seg lúc train."""
    from src.serving.text_utils import preprocess_query

    index, mapping = _read_index(index_path, mapping_path)
    query = "áo sơ mi nam trắng"
    enc = tokenizer(preprocess_query(query), max_length=MAX_TEXT_LENGTH, padding="longest",
                    truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        q_emb = model.encode_text(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()

    scores, indices = index.search(q_emb, 5)
    log.info(f"Smoke test text index — query: '{query}'")
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        log.info(f"    {rank}. product_id={mapping.get(str(idx), '?')} | score={score:.4f}")


def image_smoke_test(index_path: Path, mapping_path: Path, products: list[dict],
                     transform: T.Compose, model, device) -> None:
    """Round-trip: encode lại ảnh đại diện của 1 sản phẩm đã index, search → sản phẩm đó phải nằm trong
    top-5 với score ~1.0. Không đòi top-1 vì ~20% ảnh trùng hệt giữa các sản phẩm (hòa điểm tuỳ ý)."""
    index, mapping = _read_index(index_path, mapping_path)
    indexed = set(mapping.values())

    query_tensor, query_pid = None, None
    for p in products:
        pid = str(p[PRODUCT_ID_FIELD])
        if pid in indexed and (t := _load_image_tensor(p, transform)) is not None:
            query_tensor, query_pid = t, pid
            break
    if query_tensor is None:
        log.warning("Smoke test image_index: không tìm được ảnh hợp lệ nào — bỏ qua.")
        return

    with torch.no_grad():
        q_emb = model.encode_image(query_tensor.unsqueeze(0).to(device)).float().cpu().numpy()
    scores, indices = index.search(q_emb, 5)

    pids = [mapping.get(str(i), "?") for i in indices[0]]
    hit = any(pid == query_pid and s > 0.99 for pid, s in zip(pids, scores[0]))
    log.info(f"Smoke test image_index — query product_id={query_pid}: "
             + " | ".join(f"{pid}:{s:.4f}" for pid, s in zip(pids, scores[0])))
    if hit:
        log.info("  PASSED ✓ (sản phẩm truy vấn nằm trong top-5, score ≈ 1)")
    else:
        log.warning(f"  CẢNH BÁO: {query_pid} không có trong top-5 với score > 0.99. "
                    "Kiểm tra lại encode_image / preprocessing.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Build FAISS index cho ViMFD")
    parser.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT_BEST),
                        help=f"Path tới checkpoint (default: {CHECKPOINT_BEST})")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size khi encode (default: 64)")
    parser.add_argument("--num-workers", type=int, default=default_num_workers(),
                        help="Số worker giải mã ảnh (default: %(default)s; 0 = chạy trong tiến trình chính)")
    parser.add_argument("--fp16", action="store_true", help="Encode bằng fp16 autocast (chỉ GPU; mặc định fp32)")
    parser.add_argument("--no-smoke-test", action="store_true", help="Bỏ qua smoke test sau khi build")
    parser.add_argument("--with-text", action="store_true",
                        help="Build thêm text index (API KHÔNG dùng; mặc định tắt)")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Không thấy checkpoint: {args.checkpoint}")

    products = load_all_products(Path(SPLIT_DIR))
    log.info(f"Device: {device} | SPLIT_DIR: {SPLIT_DIR} | {len(products)} sản phẩm | "
             f"batch={args.batch_size} workers={args.num_workers} fp16={args.fp16}")
    model = load_model(args.checkpoint, device)

    # --- (tuỳ chọn) TEXT index ---
    if args.with_text:
        tokenizer = AutoTokenizer.from_pretrained(PHOBERT_MODEL)
        embeddings, product_ids = encode_all_products(
            products, model, tokenizer, device, batch_size=args.batch_size, fp16=args.fp16)
        build_and_save_index(embeddings, product_ids, Path(FAISS_INDEX_FILE), Path(FAISS_MAPPING_FILE))
        if not args.no_smoke_test:
            smoke_test(Path(FAISS_INDEX_FILE), Path(FAISS_MAPPING_FILE), model, tokenizer, device)

    # --- IMAGE index: API và đánh giá chỉ dùng index này (Text→Image và Image→Image) ---
    transform = build_image_transform()
    image_embeddings, image_product_ids = encode_all_products_images(
        products, model, transform, device,
        batch_size=args.batch_size, num_workers=args.num_workers, fp16=args.fp16)
    build_and_save_index(image_embeddings, image_product_ids,
                         Path(FAISS_IMAGE_INDEX_FILE), Path(FAISS_IMAGE_MAPPING_FILE))
    # Dấu vân tay để API từ chối chạy nếu index và checkpoint/dữ liệu không khớp nhau
    write_index_meta(
        FAISS_IMAGE_INDEX_FILE,
        checkpoint=str(args.checkpoint),
        fingerprint=ckpt_fingerprint(args.checkpoint),
        split_dir=str(SPLIT_DIR),
        image_dir=str(IMAGE_DIR),
        n_products=len(products),
        n_indexed=len(image_product_ids),
        image_size=IMAGE_SIZE,
        image_mean=list(IMAGE_MEAN),
        image_std=list(IMAGE_STD),
        text_field=MODEL_TEXT_FIELD,
        transform=repr(transform),
    )

    if not args.no_smoke_test:
        image_smoke_test(Path(FAISS_IMAGE_INDEX_FILE), Path(FAISS_IMAGE_MAPPING_FILE),
                         products, transform, model, device)

    elapsed = time.perf_counter() - t_start
    log.info(f"Build index complete ({elapsed / 60:.1f} phút) | checkpoint: {args.checkpoint}")
    log.info(f"  Image index   : {FAISS_IMAGE_INDEX_FILE} ({len(image_product_ids)}/{len(products)} sản phẩm)")
    log.info(f"  Image mapping : {FAISS_IMAGE_MAPPING_FILE}")
    if args.with_text:
        log.info(f"  Text index    : {FAISS_INDEX_FILE} | mapping: {FAISS_MAPPING_FILE}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    main()
