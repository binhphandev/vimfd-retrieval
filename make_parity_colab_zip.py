"""
make_parity_colab_zip.py: đóng gói tài nguyên để, trên Colab GPU, (1) kiểm serving khớp V8
(data/annotation/check_serving_parity.py) và (2) chạy API thật rồi đo độ trễ end-to-end
(data/annotation/measure_api_latency.py). Chạy TẠI THƯ MỤC GỐC dự án (nơi có config.py).
Giữ nguyên đường dẫn tương đối; mọi file nằm trong thư mục gốc "vimfd-parity/".

    python make_parity_colab_zip.py                    -> vimfd-parity.zip (đủ để chạy API)
    python make_parity_colab_zip.py --no-vncorenlp     -> bỏ vncorenlp/ (notebook tự tải VnCoreNLP)
    python make_parity_colab_zip.py --no-images        -> bỏ ảnh (chỉ khi chỉ chạy check_serving_parity)
  --out PATH : đổi tên file zip đầu ra.

Vào : thư mục dự án đã có V6 (checkpoints/cross_encoder_best/), V8 (results/runs/vimfr.run),
      checkpoint dual-encoder (config.CHECKPOINT_BEST) và index ảnh (index/) khớp checkpoint đó.
Ra  : vimfd-parity.zip (ZIP_STORED), in số file, dung lượng và các cảnh báo.

Gói:
  mã      : config.py, src/**/*.py, frontend/ (nếu có), data/__init__.py, data/annotation/__init__.py,
            data/annotation/{seg_utils,check_serving_parity,measure_api_latency}.py
  dữ liệu : data/splits/{train,val,test}.jsonl, split.json (catalog nạp đủ 14.470 sản phẩm),
            data/annotation/benchmark/queries_200.csv
  run     : results/runs/vimfr.run (điểm V8 để đối chiếu; phải sinh từ ĐÚNG cross_encoder_best đang đóng gói)
  mô hình : config.CHECKPOINT_BEST (dual-encoder), config.CE_CHECKPOINT_DIR (cross-encoder V6, gồm linear_head.pt)
  index   : index/{product_image.index, id_mapping_image.json, product_image.meta.json}
  ảnh     : ảnh đại diện mà ba file jsonl tham chiếu (engine/catalog cần để trả kết quả và mã hóa ảnh truy vấn)
  tách từ : vncorenlp/ (VnCoreNLP-1.2.jar + models/), cần Java trên Colab
Sau đó tải zip lên Google Drive (ví dụ MyDrive/thesis/).
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))
import config

PREFIX = "vimfd-parity"      # thư mục gốc trong zip; notebook giải nén vào /content/vimfd-parity
DEFAULT_OUT = "vimfd-parity.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--no-vncorenlp", action="store_true", help="không đóng gói vncorenlp/")
ap.add_argument("--no-images", action="store_true", help="không đóng gói ảnh (không chạy được API)")
ap.add_argument("--all-images", action="store_true", help="đóng gói mọi ảnh jsonl tham chiếu (mặc định: chỉ ảnh đại diện)")
ap.add_argument("--out", default=DEFAULT_OUT)
args = ap.parse_args()
out_path = Path(args.out)

files = {}   # arcname -> đường dẫn nguồn


def add(path, arc=None):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"Thiếu file cần đóng gói: {path}")
    if arc is None:
        try:
            arc = str(path.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            print("  [BỎ QUA] ngoài thư mục dự án:", path)
            return
    files[arc] = path


def add_tree(folder, skip=("__pycache__",)):
    for p in Path(folder).rglob("*"):
        if p.is_file() and not any(s in p.parts for s in skip):
            add(p)


def add_code():
    add("config.py")
    for p in (ROOT / "src").rglob("*.py"):
        add(p)
    for p in ("data/__init__.py", "data/annotation/__init__.py"):
        if (ROOT / p).exists():
            add(p)
    add("data/dataset.py")
    for p in ("seg_utils", "check_serving_parity", "measure_api_latency"):
        add(f"data/annotation/{p}.py")
    if (ROOT / "frontend").exists():          # main.py phục vụ frontend nếu thư mục tồn tại
        add_tree(ROOT / "frontend")


def add_data():
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "split.json"):
        add(f"data/splits/{name}")
    # cùng quy tắc labeling_utils.queries_path(): bản _checked nếu có (điểm 46)
    bench = "data/annotation/benchmark/"
    q = bench + "queries_200_checked.csv" if (ROOT / bench / "queries_200_checked.csv").exists() else bench + "queries_200.csv"
    add(q)
    print("file truy vấn:", q)
    run = ROOT / "results/runs/vimfr.run"
    add(run)
    import hashlib
    h = hashlib.sha256(run.read_bytes()).hexdigest()
    print(f"vimfr.run sha256: {h[:12]} (bản đóng băng 02/12/2026: 974c006e90a7)")
    if not h.startswith("974c006e90a7"):
        print("  [CẢNH BÁO] vimfr.run khác bản đóng băng; kết quả parity sẽ không so được với run báo cáo")
    n = sum(1 for line in open(run, encoding="utf-8") if line.strip())
    if n != 10000:
        print(f"  [CẢNH BÁO] vimfr.run có {n} dòng (kỳ vọng 10.000 = 200 truy vấn x 50); có thể là run --sample5")


def add_models_and_index():
    ckpt = Path(config.CHECKPOINT_BEST)
    ckpt_abs = ckpt if ckpt.is_absolute() else ROOT / ckpt
    add(ckpt_abs)
    print(f"dual-encoder: {ckpt.name}")
    # index phải khớp checkpoint (engine dừng nếu lệch): so fingerprint trước khi đóng gói
    import hashlib
    hh = hashlib.sha256()
    with open(ckpt_abs, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            hh.update(blk)
    fp = hh.hexdigest()[:32]
    meta = json.loads((ROOT / "index/product_image.meta.json").read_text(encoding="utf-8"))
    if meta.get("fingerprint") != fp:
        raise SystemExit(f"Index lệch checkpoint: meta {meta.get('fingerprint')} != checkpoint {fp}. Build lại index (python -m src.indexing.build_index).")
    print(f"fingerprint index khớp checkpoint: {fp}")
    ce = Path(getattr(config, "CE_CHECKPOINT_DIR", "checkpoints/cross_encoder_best"))
    ce = ce if ce.is_absolute() else ROOT / ce
    if not (ce / "linear_head.pt").exists():
        raise SystemExit(f"Thiếu {ce}/linear_head.pt: chạy train_cross_encoder (V6) trước.")
    before = len(files)
    add_tree(ce)
    print(f"cross-encoder: {ce.name} ({len(files) - before} file)")
    for name in ("product_image.index", "id_mapping_image.json", "product_image.meta.json"):
        add(f"index/{name}")
    if not args.no_vncorenlp:
        vn = ROOT / "vncorenlp"
        if not (vn / "VnCoreNLP-1.2.jar").exists():
            raise SystemExit(f"Thiếu {vn}/VnCoreNLP-1.2.jar (hoặc dùng --no-vncorenlp)")
        add_tree(vn)


def add_images():
    """Mặc định chỉ ảnh đại diện (đủ cho API; parity và đo độ trễ bằng truy vấn chữ không đọc ảnh).
    local_path luôn có tiền tố images/ nên phải bỏ tiền tố rồi nối IMAGE_DIR, giống catalog.resolve_image / dataset.py."""
    img_root = Path(getattr(config, "IMAGE_DIR", "data/processed/images"))
    img_root = img_root if img_root.is_absolute() else ROOT / img_root
    exts = (".jpg", ".jpeg", ".png", ".webp")

    def locate(lp):
        rel = Path(lp)
        stripped = Path(*rel.parts[1:]) if rel.parts and rel.parts[0] == "images" else rel
        cands = [img_root / stripped, img_root / rel, ROOT / rel]
        cands += [img_root / stripped.with_suffix(e) for e in exts]
        return next((x for x in cands if x.is_file()), None)

    def pos(im):
        v = im.get("position")
        return v if isinstance(v, (int, float)) else float("inf")

    refs = set()
    for name in ("train", "val", "test"):
        with open(ROOT / "data/splits" / f"{name}.jsonl", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                ims = [im for im in json.loads(line).get("images", []) if isinstance(im, dict) and im.get("local_path")]
                if not ims:
                    continue
                if args.all_images:
                    refs.update(im["local_path"] for im in ims)
                else:
                    prim = next((im for im in ims if im.get("is_featured")), None) or min(ims, key=pos)
                    refs.add(prim["local_path"])
    n_ok = n_miss = 0
    for lp in sorted(refs):
        p = locate(lp)
        if p is None:
            n_miss += 1
        else:
            add(p)
            n_ok += 1
    print(f"ảnh ({'tất cả' if args.all_images else 'đại diện'}): {n_ok}/{len(refs)} file")
    if n_miss:
        print(f"  [CẢNH BÁO] {n_miss} ảnh tham chiếu không tìm thấy; kiểm IMAGE_DIR và local_path trước khi dùng")


add_code()
add_data()
add_models_and_index()
if not args.no_images:
    add_images()
with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as z:   # model.safetensors, .pt khó nén nên không nén lại
    for arc, path in files.items():
        z.write(path, f"{PREFIX}/{arc}")
print(f"Đã tạo {out_path}: {len(files)} file, {out_path.stat().st_size / 1e6:.0f} MB")