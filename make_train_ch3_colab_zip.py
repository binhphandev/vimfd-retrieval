#!/usr/bin/env python3
"""Đóng gói MỘT file zip duy nhất cho train_colab_CH3.ipynb (train Cấu hình A, so sánh với B).

Đặt file này ở GỐC dự án (cạnh config.py). Chạy:

    python make_train_ch3_colab_zip.py -o vimfd-train-ch3.zip   # code, splits, VnCoreNLP, ảnh (mặc định)
    python make_train_ch3_colab_zip.py --with-eval    # thêm phần V8/V11 (CH3 hiện tại không dùng; xem ghi chú ở khối eval)
    python make_train_ch3_colab_zip.py --no-images    # bỏ ảnh (chỉ khi ảnh đã có sẵn trên Colab/Drive)
    python make_train_ch3_colab_zip.py --no-vncorenlp # bỏ VnCoreNLP (notebook sẽ tự tải)

Trong notebook chỉ cần: ZIP_PATH = '<đường dẫn Drive>/vimfd-train.zip'; IMAGES_ZIP_PATH = None.

Nội dung zip (thư mục gốc `vimfd-train/`, chỉ những gì notebook thật sự đọc):
  code     : config.py, data/dataset.py, toàn bộ src/ (src/training/train.py PHẢI là bản có --freeze-config)
  splits   : data/splits/{train,val,test}.jsonl + split.json
  vncorenlp: VnCoreNLP-1.2.jar + models/
  images   : ảnh được train/val/test.jsonl tham chiếu (data/processed/images/)
  eval     : (CHỈ khi --with-eval; CH3 không đánh giá NDCG@10 vì run của A không thuộc pool) data/annotation/benchmark_runs/run_vimfr.py (V8), data/annotation/benchmark_analysis/compute_benchmark_metrics.py (V11),
             data/annotation/seg_utils.py, data/annotation/benchmark_labeling/labeling_utils.py (V8/V11 import) và mọi module nội bộ
             mà chúng import (dò bằng ast, đệ quy; kèm các __init__.py của data/ và data/annotation/* nếu có);
             data/annotation/benchmark/: qrels_graded.txt, qrels_strict.txt, qrels_broad.txt (build_qrels.py) và file truy vấn
             (queries_200_checked.csv, queries_200.csv: mang theo cái nào có; V8/V11 chọn bằng labeling_utils.queries_path());
             checkpoints/cross_encoder_best/ (gồm linear_head.pt); results/runs/: 6 file .run baseline của V7.
             Lưu ý: nếu bật --with-eval thì V8 sẽ ghi đè dual_encoder.run/vimfr.run đã đóng băng; không dùng cho CH3.
             Dừng sớm nếu: file truy vấn thiếu cột (query_id, query_text, category, n_attrs hoặc attrs_in_query), ba qrels lệch tập
             truy vấn, qrels có truy vấn không nằm trong file truy vấn, hoặc .run baseline thiếu truy vấn của qrels (V11 cũng dừng ở các lỗi này).
  KHÔNG gồm: checkpoint dual-encoder (A tự train, B đọc từ Drive), index, script annotation khác, mọi file .run.
  Notebook CH3 không còn chạy V8/V11.

Đầu ra: file .zip ở gốc dự án (hoặc đường dẫn của -o). Không sửa file nào trong dự án.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402  (lấy các đường dẫn/siêu tham số để luôn khớp với dự án)

TOP_DIR_DEFAULT = "vimfd-train"          # phải khớp ROOT='/content/vimfd-train' trong notebook
SPLITS = ("train", "val", "test")
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "node_modules"}
CODE_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".txt"}
MAX_CODE_FILE_BYTES = 5 * 1024 * 1024    # chặn lỡ tay nhét file model/dữ liệu lớn vào src/
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# --- Bắt buộc để train Cấu hình A (train.py import trực tiếp các file này) ---
REQUIRED_TRAIN_CODE = (
    "config.py",
    "data/dataset.py",
    "src/models/model.py",
    "src/models/encoders.py",
    "src/models/projection.py",
    "src/models/loss.py",
    "src/training/train.py",
    "src/serving/catalog.py",
    "src/serving/text_utils.py",
)
# Siêu tham số mà notebook KHÔNG ghi đè (notebook chỉ ghi đè NUM_EPOCHS, SHORT_TEXT_PROB, NUM_WORKERS):
# phải bằng lần train B thì A và B mới so sánh được. Khớp EXPECT_B_HP trong notebook.
HPARAMS_FIXED_BY_B = dict(
    BATCH_SIZE=64, LR_BACKBONE=1e-5, LR_HEAD=1e-4, WEIGHT_DECAY=0.01, WARMUP_EPOCHS=2,
    GRAD_CLIP_NORM=1.0, UNFREEZE_LAST_N=2, EMBED_DIM=256, MAX_TEXT_LENGTH=256,
)

# --- Chỉ dùng khi --with-eval (notebook CH3 hiện không dùng) ---
# Đường dẫn cố định (không tìm theo tên nữa): V8/V11 đã chuyển thành module trong package con của data/annotation/.
# run_vimfr.py import `from data.annotation import seg_utils`, nên seg_utils.py vẫn phải nằm ở data/annotation/.
REQUIRED_EVAL_SCRIPTS = (
    "data/annotation/benchmark_runs/run_vimfr.py",
    "data/annotation/benchmark_analysis/compute_benchmark_metrics.py",
    "data/annotation/seg_utils.py",
    "data/annotation/benchmark_labeling/labeling_utils.py",   # run_vimfr.py và compute_benchmark_metrics.py import U.queries_path()
)
# Nếu có trong dự án thì mang theo để `python -m` và import `data.annotation` chạy giống máy gốc (không bắt buộc: namespace package vẫn chạy được).
OPTIONAL_PACKAGE_INITS = (
    "data/__init__.py",
    "data/annotation/__init__.py",
    "data/annotation/benchmark_runs/__init__.py",
    "data/annotation/benchmark_analysis/__init__.py",
    "data/annotation/benchmark_labeling/__init__.py",
)
BENCHMARK_DIR = Path(config.DATA_DIR) / "annotation" / "benchmark"
QRELS_FILES = ("qrels_graded.txt", "qrels_strict.txt", "qrels_broad.txt")   # build_qrels.py tạo; V11 đọc cả ba
QUERIES_FILES = ("queries_200_checked.csv", "queries_200.csv")                # mang theo cái nào có (đứng trước = ưu tiên)
CROSS_ENCODER_DIR = Path(config.CHECKPOINT_DIR) / "cross_encoder_best"
RESULTS_RUNS_DIR = Path(config.ROOT_DIR) / "results" / "runs"
# 6 baseline không đổi theo cấu hình; dual_encoder.run và vimfr.run do V8 tạo lại cho từng cấu hình.
BASELINE_RUNS = ("tfidf", "bm25", "clip_vi2en", "bienc_text", "fashionclip_vi2en", "viclip_ot")

ZIP_NAME_DEFAULT = "{top}.zip"       # khớp ZIP_PATH = '.../vimfd-train.zip' trong notebook


def _walk(base: Path, skip: set[str] = SKIP_DIRS):
    """Duyệt file dưới base, bỏ thư mục rác và file ẩn."""
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith(".") or name.endswith((".pyc", ".pyo")):
                continue
            yield Path(dirpath) / name


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"{path} nằm ngoài thư mục dự án {root}; notebook sẽ không tìm thấy file này.")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------
# Kiểm tra tiền điều kiện (lỗi sớm, trước khi mất thời gian nén/upload)
# ------------------------------------------------------------------
def _check_train_py(root: Path) -> None:
    """train.py trong dự án phải là bản có --freeze-config, nếu không notebook sẽ không train được A."""
    text = (root / "src" / "training" / "train.py").read_text(encoding="utf-8")
    if "apply_freeze_config" not in text:
        raise RuntimeError(
            "src/training/train.py chưa có apply_freeze_config (bản cũ). Chép train.py đã sửa vào "
            "src/training/ rồi chạy lại, nếu không zip sẽ chứa bản không train được Cấu hình A."
        )


def _check_hparams() -> None:
    bad = {k: (getattr(config, k, None), v) for k, v in HPARAMS_FIXED_BY_B.items()
           if getattr(config, k, None) != v}
    if bad:
        raise RuntimeError(
            "config.py lệch siêu tham số của lần train B (hiện tại, B): "
            + ", ".join(f"{k}={a} vs {b}" for k, (a, b) in bad.items())
            + ". Nếu cố ý đổi thì A và B không còn so sánh được; sửa config.py cho khớp B."
        )


# ------------------------------------------------------------------
# Thu thập file theo từng nhóm
# ------------------------------------------------------------------
def _collect_code(root: Path) -> list[Path]:
    """config.py + data/dataset.py (+ data/__init__.py nếu có) + toàn bộ src/."""
    files = [root / "config.py", root / "data" / "dataset.py", root / "data" / "__init__.py"]
    src = root / "src"
    if src.is_dir():
        for p in _walk(src):
            if p.suffix not in CODE_SUFFIXES:
                continue
            if p.stat().st_size > MAX_CODE_FILE_BYTES:
                print(f"  ⚠ bỏ qua file quá lớn trong src/: {_rel(p, root)} ({p.stat().st_size / 1e6:.1f} MB)")
                continue
            files.append(p)
    return [p for p in files if p.is_file()]


def _collect_splits() -> list[Path]:
    split_dir = Path(config.SPLIT_DIR)
    for s in SPLITS:
        if not (split_dir / f"{s}.jsonl").is_file():
            raise FileNotFoundError(f"Thiếu {split_dir / (s + '.jsonl')} (chạy build_splits.py trước).")
    if not (split_dir / "split.json").is_file():
        raise FileNotFoundError(f"Thiếu {split_dir / 'split.json'} (cần group_id cho GroupBatchSampler và R@k nhóm).")
    return [p for p in sorted(split_dir.iterdir()) if p.is_file() and p.suffix in {".jsonl", ".json"}]


def _collect_vncorenlp() -> list[Path]:
    """VnCoreNLP-1.2.jar + models/. Thiếu thì chỉ cảnh báo: notebook tự tải bằng py_vncorenlp."""
    vnc = Path(config.VNCORENLP_DIR)
    if not (vnc / "VnCoreNLP-1.2.jar").is_file():
        print(f"  ⚠ Không thấy {vnc / 'VnCoreNLP-1.2.jar'}: zip không có VnCoreNLP, notebook sẽ tự tải khi chạy.")
        return []
    return [p for p in _walk(vnc) if p.is_file()]


def _collect_images() -> tuple[list[Path], Counter]:
    """Ảnh được 3 split tham chiếu (cùng quy tắc đường dẫn với dataset.py: bỏ tiền tố 'images/')."""
    image_dir = Path(config.IMAGE_DIR)
    seen: set[Path] = set()
    stats: Counter = Counter()
    out: list[Path] = []
    for s in SPLITS:
        for product in _read_jsonl(Path(config.SPLIT_DIR) / f"{s}.jsonl"):
            for im in product.get(config.IMAGE_LIST_FIELD) or []:
                if not (isinstance(im, dict) and im.get(config.IMAGE_PATH_FIELD)):
                    continue
                stats["referenced"] += 1
                rel = Path(im[config.IMAGE_PATH_FIELD])
                if rel.parts and rel.parts[0] == "images":
                    rel = Path(*rel.parts[1:])
                p = image_dir / rel
                if not p.is_file():
                    alt = next((p.with_suffix(e) for e in IMAGE_EXTS if p.with_suffix(e).is_file()), None)
                    if alt is None:
                        stats["missing"] += 1
                        if stats["missing"] <= 5:
                            print(f"  ⚠ thiếu ảnh: {p}")
                        continue
                    stats["ext_mismatch"] += 1
                    p = alt
                if p not in seen:
                    seen.add(p)
                    out.append(p)
    return out, stats


def _local_import_closure(root: Path, start: list[Path]) -> list[Path]:
    """Module nội bộ (nằm trong `root`) mà các file .py này import, đệ quy. Notebook chạy V8/V11 từ gốc dự án nên chỉ
    xét `root` làm gốc import. File trùng với nhóm khác được loại ở _write_zip."""
    import ast
    seen, extra, queue = set(start), [], list(start)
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
            parts = name.split(".")
            mod = root.joinpath(*parts)
            if mod.with_suffix(".py").is_file():
                target = mod.with_suffix(".py")
            elif (mod / "__init__.py").is_file():
                target = mod / "__init__.py"
            else:
                continue
            for f in [target, *(root.joinpath(*parts[:i]) / "__init__.py" for i in range(1, len(parts)))]:
                if f.is_file() and f not in seen:
                    seen.add(f)
                    extra.append(f)
                    queue.append(f)
    return extra


def _collect_eval_scripts(root: Path) -> list[Path]:
    """Script V8/V11 + seg_utils theo đường dẫn module cố định; thiếu file nào là dừng ngay."""
    found = []
    for rel in REQUIRED_EVAL_SCRIPTS:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu file bắt buộc cho phần NDCG@10: {rel} (không có trong {root}).")
        print(f"  {p.name:<30} -> {rel}")
        found.append(p)
    for rel in OPTIONAL_PACKAGE_INITS:
        p = root / rel
        if p.is_file():
            found.append(p)
    extra = _local_import_closure(root, [p for p in found if p.suffix == ".py"])
    for p in extra:
        print(f"  + import nội bộ: {_rel(p, root)}")
    return found + extra


def _check_benchmark(queries_csv: Path) -> set[str]:
    """Kiểm tra giống các điều kiện dừng của V8/V11; trả về tập query_id của qrels_graded."""
    import csv
    with queries_csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        qids = {(r.get("query_id") or "").strip() for r in reader}
    miss = {"query_id", "query_text", "category"} - cols   # V8 cần query_text; V11 cần query_id, category
    if "n_attrs" not in cols and "attrs_in_query" not in cols:
        miss |= {"n_attrs (hoặc attrs_in_query)"}
    if miss:
        raise RuntimeError(f"{queries_csv.name} thiếu cột {sorted(miss)}: V8/V11 sẽ dừng hoặc bảng theo nhóm sẽ sai.")
    ids_by_file = {}
    for name in QRELS_FILES:
        ids = set()
        for line in (BENCHMARK_DIR / name).read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) >= 4:
                ids.add(parts[0])
        ids_by_file[name] = ids
    graded = ids_by_file["qrels_graded.txt"]
    for name, ids in ids_by_file.items():
        if ids != graded:
            raise RuntimeError(f"{name} khác tập truy vấn với qrels_graded.txt: chạy lại build_qrels.py (V11 sẽ dừng).")
    absent = sorted(graded - qids)
    if absent:
        raise RuntimeError(f"{len(absent)} truy vấn có trong qrels nhưng không có trong {queries_csv.name}: {absent[:5]}")
    return graded


def _collect_benchmark() -> tuple[list[Path], set[str]]:
    """Chỉ những file V8/V11 đọc trong data/annotation/benchmark/: ba qrels và file truy vấn (mang theo cái nào có)."""
    if not BENCHMARK_DIR.is_dir():
        raise FileNotFoundError(f"Thiếu thư mục {BENCHMARK_DIR} (200 truy vấn kiểm thử + qrels).")
    missing = [f for f in QRELS_FILES if not (BENCHMARK_DIR / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu {', '.join(missing)} trong {BENCHMARK_DIR}: chạy build_qrels.py sau khi mọi lô "
                                "gán nhãn và phân xử đã khóa (không còn qrels.txt).")
    queries = [BENCHMARK_DIR / f for f in QUERIES_FILES if (BENCHMARK_DIR / f).is_file()]
    if not queries:
        raise FileNotFoundError(f"Thiếu file truy vấn ({' hoặc '.join(QUERIES_FILES)}) trong {BENCHMARK_DIR}.")
    print(f"  file truy vấn V8/V11 sẽ chọn: {queries[0].name}")
    qrels_qids = _check_benchmark(queries[0])
    return [BENCHMARK_DIR / f for f in QRELS_FILES] + queries, qrels_qids


def _collect_cross_encoder() -> list[Path]:
    """Cross-Encoder đã train sẵn (V6), dùng chung cho cả A và B khi rerank ra ViMFR."""
    if not CROSS_ENCODER_DIR.is_dir():
        raise FileNotFoundError(f"Thiếu {CROSS_ENCODER_DIR} (cần để run_vimfr.py rerank).")
    files = [p for p in _walk(CROSS_ENCODER_DIR) if p.is_file()]
    names = {p.name for p in files}
    if not names & {"model.safetensors", "pytorch_model.bin"}:
        raise FileNotFoundError(f"{CROSS_ENCODER_DIR} không có file trọng số (model.safetensors / pytorch_model.bin).")
    if "linear_head.pt" not in names:
        raise FileNotFoundError(f"Thiếu linear_head.pt trong {CROSS_ENCODER_DIR} (run_vimfr.py nạp file này); xem lại checkpoint V6.")
    return files


def _collect_baseline_runs(qrels_qids: set[str]) -> list[Path]:
    missing = [n for n in BASELINE_RUNS if not (RESULTS_RUNS_DIR / f"{n}.run").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu .run của baseline trong {RESULTS_RUNS_DIR}: {', '.join(missing)} "
            "(V11 cần đủ 8 hệ thống; 6 baseline phải có sẵn, dual_encoder/vimfr do V8 tạo)."
        )
    files = [RESULTS_RUNS_DIR / f"{n}.run" for n in BASELINE_RUNS]
    for p in files:   # V11 dừng nếu run thiếu truy vấn có trong qrels
        ids = {line.split()[0] for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
        lacking = sorted(qrels_qids - ids)
        if lacking:
            raise RuntimeError(f"{p.name} thiếu {len(lacking)} truy vấn có trong qrels (vd {lacking[:3]}): "
                               "chạy lại V7 đủ 200 truy vấn (không phải --sample5).")
    return files


# ------------------------------------------------------------------
# Ghi zip
# ------------------------------------------------------------------
def _fmt(n: float) -> str:
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def _write_zip(output: Path, entries: list[tuple[Path, str, str]], top_dir: str) -> None:
    """entries: (đường dẫn thật, đường dẫn tương đối gốc dự án, nhóm). Loại trùng theo đường dẫn thật."""
    seen_real: set[Path] = set()
    deduped: list[tuple[Path, str, str]] = []
    for path, rel, group in entries:
        real = path.resolve()
        if real in seen_real or real == output.resolve():
            continue
        seen_real.add(real)
        deduped.append((path, rel, group))

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    sizes: Counter = Counter()
    counts: Counter = Counter()
    try:
        from tqdm import tqdm
        it = tqdm(deduped, desc="nén", unit="file")
    except ImportError:
        it = deduped
    with zipfile.ZipFile(tmp, "w") as zf:
        for path, rel, group in it:
            ctype = zipfile.ZIP_STORED if group == "images" else zipfile.ZIP_DEFLATED
            zf.write(path, f"{top_dir}/{rel}", compress_type=ctype)
            sizes[group] += path.stat().st_size
            counts[group] += 1
    tmp.replace(output)

    print(f"\nĐã tạo {output}  ({_fmt(output.stat().st_size)})")
    for g in ("code", "splits", "vncorenlp", "eval_scripts", "benchmark", "cross_encoder", "baseline_runs", "images", "extra"):
        if counts[g]:
            print(f"  {g:14s}: {counts[g]:>6,} file, {_fmt(sizes[g])} (chưa nén)")


def make_ch3_zip(
    output: str | os.PathLike | None = None,
    top_dir: str = TOP_DIR_DEFAULT,
    extra: tuple[str, ...] = (),
    root: str | os.PathLike = ROOT_DIR,
    with_images: bool = True,
    with_eval: bool = False,
    with_vncorenlp: bool = True,
) -> Path:
    """Gom mọi tài nguyên notebook CH3 cần vào một zip. Các cờ with_* chỉ để rút gọn khi biết chắc không cần."""
    root = Path(root).resolve()
    output = (Path(output) if output else root / ZIP_NAME_DEFAULT.format(top=top_dir)).resolve()
    entries: list[tuple[Path, str, str]] = []

    # --- Train Cấu hình A ---
    missing = [r for r in REQUIRED_TRAIN_CODE if not (root / r).is_file()]
    if missing:
        raise FileNotFoundError("Thiếu file bắt buộc để train Cấu hình A: " + ", ".join(missing))
    _check_train_py(root)
    _check_hparams()
    entries += [(p, _rel(p, root), "code") for p in _collect_code(root)]
    entries += [(p, _rel(p, root), "splits") for p in _collect_splits()]
    if with_vncorenlp:
        entries += [(p, _rel(p, root), "vncorenlp") for p in _collect_vncorenlp()]

    if with_images:
        print("Đang quét ảnh từ train/val/test.jsonl ...")
        imgs, stats = _collect_images()
        entries += [(p, _rel(p, root), "images") for p in imgs]
        print(f"  ảnh tham chiếu: {stats['referenced']:,} | file duy nhất: {len(imgs):,} | "
              f"thiếu: {stats['missing']} | lệch đuôi: {stats['ext_mismatch']}")
        if stats["missing"] or stats["ext_mismatch"]:
            raise RuntimeError("Có ảnh thiếu/lệch đuôi: dataset.py không chịu lệch đuôi, notebook sẽ dừng ở bước kiểm tra "
                               "dữ liệu. Sửa dữ liệu trước khi đóng gói.")

    # --- NDCG@10 (V8 + V11) ---
    if with_eval:
        print("Tìm script đánh giá (NDCG@10)...")
        entries += [(p, _rel(p, root), "eval_scripts") for p in _collect_eval_scripts(root)]
        print(f"Gom benchmark từ {BENCHMARK_DIR} ...")
        bench_files, qrels_qids = _collect_benchmark()
        entries += [(p, _rel(p, root), "benchmark") for p in bench_files]
        print(f"Gom Cross-Encoder từ {CROSS_ENCODER_DIR} ...")
        entries += [(p, _rel(p, root), "cross_encoder") for p in _collect_cross_encoder()]
        print(f"Gom 6 file .run của baseline từ {RESULTS_RUNS_DIR} ...")
        entries += [(p, _rel(p, root), "baseline_runs") for p in _collect_baseline_runs(qrels_qids)]
        print("  (cố ý bỏ dual_encoder.run, vimfr.run và metrics cũ: V8/V11 tạo lại cho từng cấu hình)")

    for e in extra:
        base = root / e
        if not base.exists():
            raise FileNotFoundError(f"--extra không tồn tại: {base}")
        for p in ([base] if base.is_file() else _walk(base)):
            entries.append((p, _rel(p, root), "extra"))

    _write_zip(output, entries, top_dir)
    print(f"\nTrong notebook: ZIP_PATH = '<đường dẫn Drive>/{output.name}'")
    if not with_images:
        print("  (zip không có ảnh: phải có sẵn data/processed/images/ trên Colab, hoặc tự cung cấp zip ảnh)")
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description="Tạo MỘT zip duy nhất cho train_colab_CH3.ipynb.")
    ap.add_argument("--no-images", action="store_true", help="không đóng gói ảnh")
    ap.add_argument("--with-eval", action="store_true", help="đóng gói thêm phần V8/V11 (cross_encoder_best, baseline, run_vimfr/compute_benchmark_metrics); mặc định: không")
    ap.add_argument("--no-vncorenlp", action="store_true", help="không đóng gói VnCoreNLP (notebook sẽ tự tải)")
    ap.add_argument("-o", "--output", default=None, help="đường dẫn file zip đầu ra")
    ap.add_argument("--top-dir", default=TOP_DIR_DEFAULT, help="thư mục gốc trong zip (phải khớp ROOT trong notebook)")
    ap.add_argument("--extra", nargs="*", default=[], help="file/thư mục thêm vào zip (tương đối gốc dự án)")
    a = ap.parse_args()
    make_ch3_zip(a.output, top_dir=a.top_dir, extra=tuple(a.extra), with_images=not a.no_images,
                 with_eval=a.with_eval, with_vncorenlp=not a.no_vncorenlp)


if __name__ == "__main__":
    main()