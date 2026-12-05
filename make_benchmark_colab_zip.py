"""
make_benchmark_colab_zip.py: đóng gói Bước 6 (run_baselines, audit_translation_loss, run_vimfr) để chạy trên Colab
(chạy TẠI THƯ MỤC GỐC dự án, nơi có config.py). Giữ nguyên đường dẫn tương đối; mọi file nằm trong thư mục gốc "vimfd-benchmark/".

Chỉ MỘT file zip cho cả bước:
    python make_benchmark_colab_zip.py                 -> vimfd-benchmark.zip
    python make_benchmark_colab_zip.py --slim-ckpt     -> như trên nhưng checkpoint dual-encoder chỉ giữ trọng số mô hình (nhỏ hơn nhiều; cần torch)
  --ckpt PATH : dùng checkpoint dual-encoder khác config.CHECKPOINT_BEST (mặc định đọc từ config.py, đúng file V5 đã dùng).
  --out PATH  : đổi tên file zip đầu ra.

Gói (đủ cho run_baselines, audit_translation_loss, run_vimfr):
  mã      : config.py, src/**/*.py (model.py, text_utils.py), data/__init__.py, data/annotation/__init__.py,
            data/annotation/seg_utils.py, data/annotation/benchmark_runs/*.py, data/annotation/benchmark/queries_200.csv
            (+ queries_200_checked.csv nếu có), data/annotation/benchmark_labeling/{__init__,labeling_utils}.py
            (cả ba script import labeling_utils.queries_path() để dùng đúng file truy vấn đã khóa)
  dữ liệu : data/splits/test.jsonl (KHÔNG có train/val) và CHỈ ảnh đại diện của sản phẩm Test (cả ba script chỉ dùng ảnh đại diện)
  mô hình : config.CHECKPOINT_BEST và checkpoints/cross_encoder_best/ (kết quả V6)
KHÔNG đóng gói translations.csv: run_baselines dịch lại trên Colab để bản dịch khớp phiên bản thư viện ghi trong log.
Sau đó tải file zip lên Google Drive (ví dụ MyDrive/thesis/).
"""
import argparse, json, shutil, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))
import config

PREFIX = "vimfd-benchmark"   # thư mục gốc trong zip; notebook giải nén vào /content/vimfd-benchmark
DEFAULT_OUT = "vimfd-benchmark.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--slim-ckpt", action="store_true")
ap.add_argument("--ckpt", default=None, help="checkpoint dual-encoder (mặc định: config.CHECKPOINT_BEST)")
ap.add_argument("--out", default=DEFAULT_OUT)
args = ap.parse_args()
out_path = Path(args.out)

files = {}   # arcname -> đường dẫn nguồn


def add(path, arc=None):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Thiếu file cần đóng gói: {path}")
    if arc is None:
        try:
            arc = str(path.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            print("  [BỎ QUA] ngoài thư mục dự án:", path); return
    files[arc] = path


def add_code():
    add(ROOT / "config.py")
    for p in (ROOT / "src").rglob("*.py"): add(p)
    for p in (ROOT / "data/__init__.py", ROOT / "data/annotation/__init__.py"):
        if p.exists(): add(p)
    add(ROOT / "data/annotation/seg_utils.py")
    for p in (ROOT / "data/annotation/benchmark_runs").rglob("*.py"): add(p)
    add(ROOT / "data/annotation/benchmark/queries_200.csv")
    chk = ROOT / "data/annotation/benchmark/queries_200_checked.csv"
    if chk.exists():                      # labeling_utils.queries_path() ưu tiên file này: phải có cùng bản trên Colab
        add(chk)
    # labeling_utils chỉ import thư viện chuẩn; KHÔNG đóng gói build_pool/make_batches/_private (nhãn, gán)
    for name in ("__init__.py", "labeling_utils.py"):
        p = ROOT / "data/annotation/benchmark_labeling" / name
        if name == "labeling_utils.py" or p.exists():
            add(p)


def add_test_data():
    test_path = ROOT / "data/splits/test.jsonl"
    add(test_path)
    n_img = n_miss = n_abs = 0
    for line in open(test_path, encoding="utf-8"):
        if not line.strip(): continue
        p = json.loads(line)
        ims = sorted(p.get("images") or [], key=lambda x: (not x.get("is_featured", False), x.get("position", 9999)))
        if not ims or not ims[0].get("local_path"): n_miss += 1; continue
        lp = Path(ims[0]["local_path"])
        cands = [lp, ROOT / lp]
        if getattr(config, "PROCESSED_DIR", None) and not lp.is_absolute():
            cands.append(Path(config.PROCESSED_DIR) / lp)
        hit = next((c for c in cands if c.exists()), None)
        if hit is None: n_miss += 1; continue
        try:
            arc = str(hit.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            # ảnh nằm ngoài thư mục dự án (vd. config.PROCESSED_DIR): trên Colab script chỉ thử lp, ROOT/lp, PROCESSED_DIR/lp
            if lp.is_absolute():
                n_miss += 1; n_abs += 1; continue          # đường dẫn tuyệt đối của máy bạn: Colab không tìm thấy
            arc = str(lp).replace("\\", "/")             # đường dẫn tương đối: đặt đúng chỗ để ROOT/lp tìm ra
        add(hit, arc); n_img += 1
    if n_abs:
        print(f"  [CẢNH BÁO] {n_abs} ảnh có local_path tuyệt đối ngoài thư mục dự án: không thể đóng gói đúng chỗ. Sửa local_path thành tương đối hoặc đưa ảnh vào thư mục dự án.")
    print(f"Ảnh đại diện Test: {n_img} có, {n_miss} thiếu" + ("  [CẢNH BÁO: sản phẩm thiếu ảnh sẽ không vào chỉ mục]" if n_miss else ""))


def add_checkpoints(tmp_dir):
    ckpt = Path(args.ckpt or config.CHECKPOINT_BEST)
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    if not ckpt.exists():
        raise SystemExit(f"Không thấy checkpoint dual-encoder: {ckpt}. Dùng --ckpt <đường dẫn>.")
    try:
        arc = str(ckpt.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        # checkpoint ngoài thư mục dự án: đặt dưới tên tương đối của config để Colab nạp được theo config.CHECKPOINT_BEST
        rel = Path(config.CHECKPOINT_BEST)
        arc = str(rel).replace("\\", "/") if not rel.is_absolute() else f"checkpoints/{ckpt.name}"
        print(f"  [LƯU Ý] checkpoint nằm ngoài dự án; đóng gói thành {arc}. Trên Colab sửa config.CHECKPOINT_BEST cho khớp.")
    if args.slim_ckpt:
        import torch
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        key = config.CKPT_MODEL_KEY
        slim = {key: obj.get(key, obj)}
        slim.update({k: v for k, v in obj.items() if k != key and isinstance(v, (int, float, str))})   # giữ epoch, val_loss...
        slim_path = Path(tmp_dir) / ckpt.name
        torch.save(slim, slim_path)
        print(f"Checkpoint DE (slim): {ckpt.stat().st_size / 1e6:.0f} MB -> {slim_path.stat().st_size / 1e6:.0f} MB")
        add(slim_path, arc)
    else:
        add(ckpt, arc)
    ce_dir = ROOT / "checkpoints/cross_encoder_best"
    if not (ce_dir / "linear_head.pt").exists():
        raise SystemExit(f"Thiếu {ce_dir}/linear_head.pt: chạy train_cross_encoder (V6) trước.")
    for p in ce_dir.rglob("*"):
        if p.is_file(): add(p)
    print(f"Checkpoint DE: {arc} | cross_encoder_best: {sum(1 for a in files if a.startswith('checkpoints/cross_encoder_best/'))} file")


tmp_dir = tempfile.mkdtemp()
try:
    add_code()
    add_test_data()
    add_checkpoints(tmp_dir)
    need = ["config.py", "data/annotation/seg_utils.py", "data/annotation/benchmark_labeling/labeling_utils.py", "data/splits/test.jsonl"]
    absent = [a for a in need if a not in files]
    if absent:
        raise SystemExit(f"Gói thiếu file bắt buộc: {absent}")
    if not any(a.startswith("data/annotation/benchmark/queries_200") for a in files):
        raise SystemExit("Gói thiếu file truy vấn")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as z:     # ảnh jpg và checkpoint đã nén sẵn/khó nén nên không nén lại
        for arc, path in files.items():
            z.write(path, f"{PREFIX}/{arc}")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
print(f"Đã tạo {out_path}: {len(files)} file, {out_path.stat().st_size / 1e6:.0f} MB")