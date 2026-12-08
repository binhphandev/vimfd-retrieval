#!/usr/bin/env python3
"""Đóng gói 6 tài nguyên cho ViMFD_Reproduce.ipynb.

Chạy từ gốc dự án:
    python make_reproduce_zip.py              # đóng gói vào reproduce_assets/
    python make_reproduce_zip.py --check      # chỉ kiểm tra, không ghi file
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# sha256 (12 ký tự đầu), trùng ô tham số của notebook
EXPECT_CKPT = "0577536cbc27"
EXPECT_QUERIES = "651f4f229772"
EXPECT_TEST = "597207a41a65"
EXPECT_RUNS = {
    "tfidf": "12c581d4e350", "bm25": "ba80bf0fc551",
    "clip_vi2en": "b062e8fe2603", "bienc_text": "b2e38e5b6ce8",
    "fashionclip_vi2en": "f36f047a46fb", "viclip_ot": "2fdae8ee5014",
    "dual_encoder": "4fd4c66797b9", "vimfr": "974c006e90a7",
}
CE_REQUIRED = ["model.safetensors", "linear_head.pt", "config.json",
               "tokenizer_config.json", "vocab.txt", "bpe.codes"]

BENCH = "data/annotation/benchmark"
# File .py gọi trực tiếp từ notebook; module nội bộ chúng import được dò tự động
ENTRY_PY = [
    "config.py",
    "data/dataset.py",
    "data/annotation/seg_utils.py",
    "data/annotation/benchmark_queries/queries_utils.py",
    "data/annotation/benchmark_labeling/labeling_utils.py",
    "data/annotation/benchmark_runs/run_vimfr.py",
    "data/annotation/benchmark_analysis/compute_benchmark_metrics.py",
    "evaluation/tables/build_table_4_8.py",
    "evaluation/tables/pairwise_permutation_tests.py",
    "evaluation/tables/vimfr_failure_analysis.py",
    "evaluation/figures/plot_system_comparison.py",
    "evaluation/figures/plot_ndcg_by_num_attrs.py",
    "evaluation/figures/plot_bm25_vs_vimfr_cases.py",
]
DATA_FILES = [
    "data/splits/test.jsonl",
    f"{BENCH}/queries_200_checked.csv",
    f"{BENCH}/qrels_graded.txt",
    f"{BENCH}/qrels_strict.txt",
    f"{BENCH}/qrels_broad.txt",
]
OPTIONAL_FILES = [
    "data/splits/split.json",
    f"{BENCH}/bad_products.txt",
    f"{BENCH}/frozen_systems.json",
    "requirements.txt",
]

errors, warnings = [], []


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def need(path, expect=None):
    if not path.is_file():
        errors.append(f"Thiếu file: {path}")
        return False
    if expect:
        got = sha12(path)
        if got != expect:
            errors.append(f"Lệch sha256: {path} (có {got}, cần {expect})")
            return False
    return True


def rooted(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_config():
    path = ROOT / "config.py"
    if not path.is_file():
        sys.exit("Không thấy config.py. Đặt script ở gốc dự án.")
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    if re.search(r"""["'](?:[A-Za-z]:[\\/]|/home/|/Users/)""",
                 path.read_text(encoding="utf-8-sig")):
        errors.append("config.py có đường dẫn tuyệt đối; đổi sang đường dẫn tương đối.")
    image_dir = rooted(cfg.IMAGE_DIR).resolve()
    if not image_dir.is_relative_to(ROOT):
        errors.append(f"IMAGE_DIR nằm ngoài dự án: {image_dir}")
    processed = getattr(cfg, "PROCESSED_DIR", None)
    if processed and rooted(processed).resolve() / "images" != image_dir:
        warnings.append("IMAGE_DIR khác PROCESSED_DIR/images: run_vimfr.py có thể không tìm thấy ảnh.")
    return cfg


def module_files(base, dotted):
    """File ứng với module nội bộ 'a.b.c' tính từ base, kèm các __init__.py."""
    parts = dotted.split(".") if dotted else []
    if not parts:
        return []
    target = base.joinpath(*parts)
    if target.with_suffix(".py").is_file():
        found = [target.with_suffix(".py")]
    elif (target / "__init__.py").is_file():
        found = [target / "__init__.py"]
    else:
        return []
    for i in range(1, len(parts)):
        init = base.joinpath(*parts[:i]) / "__init__.py"
        if init.is_file():
            found.append(init)
    return found


def local_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    bases = [ROOT, path.parent, ROOT / "data", ROOT / "data/annotation"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for base in bases:
                    yield from module_files(base, alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                start = path.parents[node.level - 1]
                search = [start]
                if not node.module:
                    for alias in node.names:
                        yield from module_files(start, alias.name)
            else:
                search = bases
            if node.module:
                for base in search:
                    yield from module_files(base, node.module)
                    for alias in node.names:
                        yield from module_files(base, f"{node.module}.{alias.name}")


def collect_code():
    files, queue = set(), []
    for rel in ENTRY_PY:
        if need(ROOT / rel):
            queue.append(ROOT / rel)
    queue += sorted((ROOT / "src").rglob("*.py"))
    while queue:
        path = queue.pop()
        if path in files or "__pycache__" in path.parts:
            continue
        files.add(path)
        queue.extend(local_imports(path))
    # __init__.py của mọi thư mục cha
    for path in list(files):
        for parent in path.parents:
            if parent == ROOT:
                break
            if (parent / "__init__.py").is_file():
                files.add(parent / "__init__.py")
    # file cấu hình nhỏ trong src/
    files |= {p for p in (ROOT / "src").rglob("*")
              if p.suffix in {".json", ".yaml", ".yml", ".txt"} and p.stat().st_size < 5_000_000}

    for rel in DATA_FILES:
        expect = {"test.jsonl": EXPECT_TEST,
                  "queries_200_checked.csv": EXPECT_QUERIES}.get(Path(rel).name)
        if need(ROOT / rel, expect):
            files.add(ROOT / rel)
    for rel in OPTIONAL_FILES:
        if (ROOT / rel).is_file():
            files.add(ROOT / rel)
        else:
            warnings.append(f"Bỏ qua file tùy chọn không có: {rel}")

    vn = ROOT / "vncorenlp"
    if not list(vn.glob("*.jar")):
        errors.append("Thiếu vncorenlp/*.jar")
    files |= {p for p in vn.rglob("*") if p.is_file()}
    return sorted(files)


def collect_images(cfg):
    test = ROOT / "data/splits/test.jsonl"
    if not test.is_file():
        return []
    image_dir = rooted(cfg.IMAGE_DIR)
    items, missing, total = {}, [], 0
    with open(test, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            product = json.loads(line)
            total += 1
            images = [x for x in product.get("images") or [] if x.get("local_path")]
            if not images:
                missing.append(product.get("id"))
                continue
            best = min(images, key=lambda x: (
                not x.get("is_featured"),
                x["position"] if x.get("position") is not None else 9999))
            rel = best["local_path"].replace("\\", "/")
            rel = rel.removeprefix("images/")
            src = image_dir / rel
            if src.is_file():
                items[rel] = src
            else:
                missing.append(product.get("id"))
    if missing:
        errors.append(f"Thiếu ảnh đại diện của {len(missing)}/{total} sản phẩm test, ví dụ {missing[:3]}")
    return sorted(items.items())


def collect_logs(args):
    pairs = [("A/loss_log.csv", rooted(args.log_a) / "loss_log.csv"),
             ("A/run_meta.json", rooted(args.log_a) / "run_meta.json"),
             ("B/loss_log.csv", rooted(args.log_b))]
    return [(name, path) for name, path in pairs if need(path)]


def write_zip(out, items, compression=zipfile.ZIP_DEFLATED):
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression) as z:
        for name, path in items:
            z.write(path, name)
    tmp.replace(out)
    print(f"  {out.name}: {len(items)} file, {out.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reproduce_assets")
    ap.add_argument("--log-a", default="checkpoints/configA_29112026")
    ap.add_argument("--log-b", default="results/train_loss_log.csv")
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra")
    args = ap.parse_args()

    cfg = load_config()
    code = collect_code()
    ckpt = rooted(cfg.CHECKPOINT_BEST)
    need(ckpt, EXPECT_CKPT)
    ce_dir = rooted(getattr(cfg, "CE_CHECKPOINT_DIR", "checkpoints/cross_encoder_best"))
    for name in CE_REQUIRED:
        need(ce_dir / name)
    runs = []
    for name, digest in EXPECT_RUNS.items():
        path = ROOT / "results/runs" / f"{name}.run"
        if need(path, digest):
            runs.append((path.name, path))
    images = collect_images(cfg)
    logs = collect_logs(args)

    for w in warnings:
        print("CẢNH BÁO:", w)
    if errors:
        print(f"\n{len(errors)} LỖI, chưa đóng gói:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print(f"Kiểm tra đạt: {len(code)} file mã/dữ liệu, {len(images)} ảnh, {len(runs)} run.")
    if args.check:
        return

    out = rooted(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Đang ghi vào", out)
    write_zip(out / "vimfd_code.zip", [(p.relative_to(ROOT).as_posix(), p) for p in code])
    write_zip(out / "vimfd_images_test.zip", images, zipfile.ZIP_STORED)
    write_zip(out / "vimfd_runs.zip", runs)
    write_zip(out / "vimfd_logs_ab.zip", logs)
    shutil.copy2(ckpt, out / ckpt.name)
    ce_out = out / "cross_encoder_best"
    ce_out.mkdir(exist_ok=True)
    for path in ce_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, ce_out / path.name)

    table = [("LINK_CODE", "vimfd_code.zip"), ("LINK_CKPT_DE", ckpt.name),
             ("LINK_CKPT_CE", "cross_encoder_best/ (link thư mục)"),
             ("LINK_IMAGES_TEST", "vimfd_images_test.zip"),
             ("LINK_RUNS", "vimfd_runs.zip"), ("LINK_LOGS_AB", "vimfd_logs_ab.zip")]
    print("\nTải lên Drive (Anyone with the link can view), rồi dán link vào mục 0:")
    for var, name in table:
        print(f"  {var:<17} <- {name}")


if __name__ == "__main__":
    main()
