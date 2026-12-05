"""
make_k_sweep_colab_zip.py — Đóng gói tối thiểu để chạy evaluation/colab/k_sweep.ipynb (khảo sát K1 của ViMFR).

Đặt file này ở GỐC dự án (cạnh config.py). Chạy:
    python make_k_sweep_colab_zip.py                  -> vimfd-k-sweep.zip
    python make_k_sweep_colab_zip.py --slim-ckpt      -> checkpoint dual-encoder chỉ giữ trọng số (nhỏ hơn nhiều; cần torch)
  --ckpt PATH : lấy checkpoint dual-encoder từ file khác config.CHECKPOINT_BEST; trong zip vẫn đặt đúng đường dẫn
                config.CHECKPOINT_BEST vì run_vimfr.py chỉ đọc đường dẫn đó
  --out PATH  : đổi tên file zip đầu ra

Trong zip (mọi file nằm dưới thư mục gốc vimfd-k-sweep/, giữ nguyên đường dẫn tương đối):
  mã       : config.py, src/**/*.py, data/annotation/seg_utils.py, data/annotation/benchmark_labeling/labeling_utils.py (run_vimfr.py import),
             script V8 data/annotation/benchmark_runs/run_vimfr.py (phải hỗ trợ --top-k và --output-dir), các __init__.py của gói data/*,
             mọi module nội bộ mà các file trên import (tự dò bằng ast, đệ quy), evaluation/tables/k_sweep_summary.py
  nhãn     : data/annotation/benchmark/qrels_graded.txt và file truy vấn đã khóa (queries_200_checked.csv nếu có,
             không thì queries_200.csv; cùng quy tắc labeling_utils.queries_path() của V7/V8/V11)
  dữ liệu  : data/splits/test.jsonl (KHÔNG có train/val) và CHỈ ảnh đại diện của sản phẩm Test
  mô hình  : checkpoint dual-encoder + checkpoints/cross_encoder_best/ (kết quả V6)
  k_sweep_manifest.json: checkpoint DE, script V8, file qrels và file truy vấn đã đóng gói, để notebook tự cấu hình
KHÔNG có: translations.csv, index/ (V8 tự build lại trên Colab bằng --rebuild-index), train/val, vncorenlp/ (notebook tự tải).
Sau đó tải zip lên Google Drive (mặc định notebook tìm ở MyDrive/thesis/).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402  (lấy đường dẫn + tên trường để luôn khớp với dự án)

PREFIX = "vimfd-k-sweep"            # thư mục gốc trong zip
DEFAULT_OUT = "vimfd-k-sweep.zip"
SUMMARY_SCRIPT = "evaluation/tables/k_sweep_summary.py"
V8_SCRIPT = "data/annotation/benchmark_runs/run_vimfr.py"   # V8 (đã đổi tên từ v8_run_vimfr.py)
BENCH_DIR = "data/annotation/benchmark"
QRELS_FILE = f"{BENCH_DIR}/qrels_graded.txt"   # nhãn 0/1/2; broad = nhãn>=1, strict = nhãn==2 (suy ra từ graded)
# File __init__/mã tùy chọn: thêm nếu có (module nội bộ khác được dò và thêm tự động bởi add_local_imports)
OPTIONAL_CODE = ("data/__init__.py", "data/annotation/__init__.py", "data/dataset.py",
                 "data/annotation/benchmark_labeling/__init__.py",
                 "data/annotation/benchmark_runs/__init__.py")
SEARCH_ROOTS = (ROOT, ROOT / "data", ROOT / "data/annotation")   # khớp PYTHONPATH mà notebook đặt cho V8


def queries_file() -> str:
    """Cùng quy tắc với labeling_utils.queries_path(): queries_200_checked.csv nếu có, không thì queries_200.csv."""
    checked = f"{BENCH_DIR}/queries_200_checked.csv"
    return checked if (ROOT / checked).is_file() else f"{BENCH_DIR}/queries_200.csv"


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


class Bundle:
    """Danh sách file sẽ vào zip: arcname -> đường dẫn nguồn."""

    def __init__(self) -> None:
        self.files: dict[str, Path] = {}

    def add(self, path: Path, arc: str | None = None) -> bool:
        """True nếu đã thêm; False nếu file nằm ngoài thư mục dự án (bị bỏ qua)."""
        path = Path(path)
        if not path.is_file():
            raise SystemExit(f"Thiếu file cần đóng gói: {path}")
        try:
            self.files[arc or rel(path)] = path
        except ValueError:
            print(f"  [BỎ QUA] ngoài thư mục dự án: {path}")
            return False
        return True


def _resolve_module(name: str) -> list[Path]:
    """File .py của module nội bộ `a.b.c` (kèm __init__.py của các gói cha); rỗng nếu không phải module của dự án."""
    parts = name.split(".")
    for base in SEARCH_ROOTS:
        mod = base.joinpath(*parts)
        if mod.with_suffix(".py").is_file():
            target = mod.with_suffix(".py")
        elif (mod / "__init__.py").is_file():
            target = mod / "__init__.py"
        else:
            continue
        found = [target]
        for i in range(1, len(parts)):
            init = base.joinpath(*parts[:i]) / "__init__.py"
            if init.is_file():
                found.append(init)
        return found
    return []


def add_local_imports(bundle: Bundle) -> None:
    """Thêm (đệ quy) mọi module nội bộ mà file .py đã đóng gói import, để Colab không gặp ModuleNotFoundError."""
    import ast
    queue = [p for p in bundle.files.values() if p.suffix == ".py"]
    seen = set(queue)
    while queue:
        path = queue.pop()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.append(node.module)
                names += [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            for f in _resolve_module(name):
                if f not in seen:
                    seen.add(f)
                    if bundle.add(f):
                        print(f"  + import nội bộ: {rel(f)}  (từ {rel(path)})")
                        queue.append(f)


def add_code(bundle: Bundle) -> tuple[str, str, str]:
    """Thêm mã nguồn và nhãn; trả về (script V8, file truy vấn, file qrels), đều là đường dẫn tương đối."""
    bundle.add(ROOT / "config.py")
    for p in sorted((ROOT / "src").rglob("*.py")):
        bundle.add(p)
    for opt in OPTIONAL_CODE:
        if (ROOT / opt).is_file():
            bundle.add(ROOT / opt)
        else:
            print(f"  (không có {opt}, bỏ qua)")
    bundle.add(ROOT / "data/annotation/seg_utils.py")
    bundle.add(ROOT / "data/annotation/benchmark_labeling/labeling_utils.py")   # run_vimfr.py import U.queries_path()

    v8 = V8_SCRIPT
    if not (ROOT / v8).is_file():
        raise SystemExit(f"Không thấy script V8: {v8}")
    v8_text = (ROOT / v8).read_text(encoding="utf-8-sig")
    if "--top-k" not in v8_text or "--output-dir" not in v8_text:
        raise SystemExit(f"{v8} chưa hỗ trợ --top-k/--output-dir: cần bản có khảo sát K1 trước khi đóng gói.")
    bundle.add(ROOT / v8)
    add_local_imports(bundle)   # kéo theo mọi module nội bộ được import (đệ quy)
    bundle.add(ROOT / SUMMARY_SCRIPT)
    queries = queries_file()
    bundle.add(ROOT / queries)
    bundle.add(ROOT / QRELS_FILE)
    print(f"Truy vấn: {queries} | qrels: {QRELS_FILE} | script V8: {v8}")
    return v8, queries, QRELS_FILE


def primary_image_file(product: dict) -> Path | None:
    """Ảnh đại diện theo quy tắc dataset.py (is_featured, rồi position nhỏ nhất, chỉ xét ảnh có local_path)."""
    images = [im for im in product.get(config.IMAGE_LIST_FIELD) or [] if isinstance(im, dict) and im.get(config.IMAGE_PATH_FIELD)]
    if not images:
        return None
    primary = next((im for im in images if im.get(config.IMAGE_PRIMARY_FIELD)), None) or min(
        images, key=lambda im: im[config.IMAGE_POSITION_FIELD]
        if isinstance(im.get(config.IMAGE_POSITION_FIELD), (int, float)) else float("inf"))
    lp = Path(primary[config.IMAGE_PATH_FIELD])
    stripped = Path(*lp.parts[1:]) if lp.parts and lp.parts[0] == "images" else lp   # dataset.py bỏ tiền tố images/
    candidates = [Path(config.IMAGE_DIR) / stripped, Path(config.PROCESSED_DIR) / lp, ROOT / lp, lp]
    return next((c for c in candidates if c.is_file()), None)


def add_test_data(bundle: Bundle) -> None:
    test_path = Path(config.SPLIT_DIR) / "test.jsonl"
    bundle.add(test_path)
    n_ok = n_miss = 0
    with test_path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            img = primary_image_file(json.loads(line))
            if img is None:
                n_miss += 1
            elif bundle.add(img):
                n_ok += 1
            else:
                n_miss += 1   # ảnh nằm ngoài thư mục dự án nên không vào zip
    print(f"Ảnh đại diện Test: {n_ok} có, {n_miss} thiếu"
          + ("  [CẢNH BÁO: sản phẩm thiếu ảnh sẽ không vào chỉ mục]" if n_miss else ""))


def add_checkpoints(bundle: Bundle, tmp_dir: str, ckpt_arg: str | None, slim: bool) -> str:
    """Thêm checkpoint dual-encoder + cross_encoder_best; trả về đường dẫn tương đối của checkpoint dual-encoder."""
    ckpt = Path(ckpt_arg or config.CHECKPOINT_BEST)
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    if not ckpt.is_file():
        raise SystemExit(f"Không thấy checkpoint dual-encoder: {ckpt}. Dùng --ckpt <đường dẫn>.")
    target = Path(config.CHECKPOINT_BEST)   # run_vimfr.py chỉ đọc đường dẫn này (không có biến môi trường/tham số)
    target = target if target.is_absolute() else ROOT / target
    try:
        arc = rel(target)
    except ValueError:
        raise SystemExit(f"config.CHECKPOINT_BEST ({target}) nằm ngoài thư mục dự án: đặt checkpoint trong thư mục dự án.")
    if ckpt.resolve() != target.resolve():
        print(f"  Lưu ý: dùng {ckpt.name} nhưng đặt vào zip tại {arc} (đường dẫn run_vimfr.py đọc).")
    if slim:
        import torch
        try:
            obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        except Exception:   # checkpoint cũ có đối tượng ngoài tensor/số: chỉ nạp kiểu cũ với file tự train
            obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        key = config.CKPT_MODEL_KEY
        slim_obj = {key: obj.get(key, obj)}
        slim_obj.update({k: v for k, v in obj.items() if k != key and isinstance(v, (int, float, str))})   # giữ epoch, val_loss...
        slim_path = Path(tmp_dir) / ckpt.name
        torch.save(slim_obj, slim_path)
        print(f"Checkpoint DE (slim): {ckpt.stat().st_size / 1e6:.0f} MB -> {slim_path.stat().st_size / 1e6:.0f} MB")
        bundle.add(slim_path, arc)
    else:
        bundle.add(ckpt, arc)

    ce_dir = ROOT / "checkpoints/cross_encoder_best"
    if not (ce_dir / "linear_head.pt").is_file():
        raise SystemExit(f"Thiếu {ce_dir}/linear_head.pt: chạy V6 (train cross-encoder) trước.")
    for p in sorted(ce_dir.rglob("*")):
        if p.is_file():
            bundle.add(p)
    print(f"Checkpoint DE: {arc} | cross_encoder_best: "
          f"{sum(a.startswith('checkpoints/cross_encoder_best/') for a in bundle.files)} file")
    return arc


def main() -> None:
    ap = argparse.ArgumentParser(description="Tạo zip để chạy evaluation/colab/k_sweep.ipynb")
    ap.add_argument("--slim-ckpt", action="store_true", help="checkpoint dual-encoder chỉ giữ trọng số (cần torch)")
    ap.add_argument("--ckpt", default=None, help="checkpoint dual-encoder (mặc định: config.CHECKPOINT_BEST)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    out_path = Path(args.out)

    bundle = Bundle()
    tmp_dir = tempfile.mkdtemp()
    try:
        v8_script, queries_path, qrels_path = add_code(bundle)
        add_test_data(bundle)
        de_ckpt = add_checkpoints(bundle, tmp_dir, args.ckpt, args.slim_ckpt)
        manifest = {"de_checkpoint": de_ckpt, "v8_script": v8_script, "summary_script": SUMMARY_SCRIPT,
                    "queries_file": queries_path, "qrels_file": qrels_path, "slim_ckpt": bool(args.slim_ckpt), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        # Ảnh jpg và checkpoint đã nén sẵn/khó nén nên chỉ lưu (ZIP_STORED), nhanh hơn nhiều
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as z:
            for arc, path in bundle.files.items():
                z.write(path, f"{PREFIX}/{arc}")
            z.writestr(f"{PREFIX}/k_sweep_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Đã tạo {out_path}: {len(bundle.files) + 1} file, {out_path.stat().st_size / 1e6:.0f} MB")
    print("Tải lên Google Drive (mặc định MyDrive/thesis/) rồi mở evaluation/colab/k_sweep.ipynb.")


if __name__ == "__main__":
    main()