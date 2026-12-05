"""
Hàm và hằng số dùng chung của benchmark_queries (không chạy trực tiếp).

Gom về một chỗ những thứ mà nếu mỗi script tự viết sẽ lệch nhau ngầm: đường dẫn, cách tìm ảnh đại diện,
cách chọn file truy vấn, ghi log. Mọi script trong gói ghi log chung vào results/logs/labeling.md
(cùng file với benchmark_labeling) để đối chiếu theo một dòng thời gian.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))              # import config được dù chạy từ thư mục khác
try:
    import config
except ImportError:
    config = None

TEST_PATH = ROOT / "data/splits/test.jsonl"
BENCH = ROOT / "data/annotation/benchmark"
PRIVATE = BENCH / "_private"
BATCH_DIR = BENCH / "batches"
FILLED_DIR = BENCH / "filled"
BAD_PATH = BENCH / "bad_products.txt"
SRC_CSV = BENCH / "queries_200.csv"               # bản gốc do build_queries ghi, review_queries chỉ đọc
CHECKED_CSV = BENCH / "queries_200_checked.csv"   # bản đã kiểm định do review_queries merge ghi
LOG_PATH = ROOT / "results/logs/labeling.md"

# Nhóm thuộc tính được phép có trong attrs_in_query
VALID_ATTR_KEYS = {"màu", "chất liệu", "kiểu dáng", "phong cách"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_products():
    """{product_id: product} của tập Test."""
    return {p["id"]: p for p in load_jsonl(TEST_PATH)}


def queries_path():
    # Bản đã kiểm định nếu có; không thì bản gốc. Cùng quy tắc với labeling_utils.queries_path.
    return CHECKED_CSV if CHECKED_CSV.exists() else SRC_CSV


def read_queries(path=None):
    """(rows, fieldnames) của file truy vấn; mặc định theo queries_path()."""
    with open(path or queries_path(), encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames)


def featured_image_path(product):
    """Ảnh đại diện: is_featured trước, rồi position nhỏ nhất. Trả Path tồn tại hoặc None.
    Cùng bộ ứng viên đường dẫn với labeling_utils.image_paths để bad_products, hạt giống và lô gán nhãn thấy cùng một ảnh."""
    imgs = sorted(product.get("images") or [],
                  key=lambda x: (not x.get("is_featured", False), 9999 if x.get("position") is None else x["position"]))
    if not imgs or not imgs[0].get("local_path"):
        return None
    lp = Path(str(imgs[0]["local_path"]).replace("\\", "/"))      # đường dẫn Windows có dấu \
    cands = [lp, ROOT / lp]
    for attr in ("PROCESSED_DIR", "IMAGE_DIR"):
        base = getattr(config, attr, None) if config else None
        if base:
            cands += [Path(base) / lp, Path(base) / lp.name]
    return next((c for c in cands if c.exists()), None)


def log(title, body):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n## {title}\n{body.rstrip()}\n")
