"""
Hàm dùng chung của build_pool, make_batches, check_label_quality, build_qrels (không chạy trực tiếp).

Gom về một chỗ những thứ mà nếu mỗi script tự viết sẽ lệch nhau ngầm: đường dẫn, công thức nhãn chung,
quy ước cột của sheet gán nhãn, cách đọc sheet đã điền.

Sheet gán nhãn (một dòng mỗi cặp, KHÔNG có product_id/shop/hạng/điểm/hệ thống):
  pair_id, query_id, query_text, ask_1..ask_4, name, colors, description, images,
  v_loai, v_1..v_4, evidence, clause_id, flags, note
  v_* nhận K (khớp) / M (mâu thuẫn) / X (không xác minh được); v_i ứng với thuộc tính thứ i của attrs_in_query.
"""

import csv
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "data/annotation/benchmark"
PRIVATE = BENCH / "_private"
BATCH_DIR = BENCH / "batches"
FILLED_DIR = BENCH / "filled"
TEST_PATH = ROOT / "data/splits/test.jsonl"
FROZEN_JSON = BENCH / "frozen_systems.json"
POOL_CSV = PRIVATE / "pool_sources.csv"
ASSIGN_CSV = PRIVATE / "assignment.csv"
LOG_PATH = ROOT / "results/logs/labeling.md"

MAX_ASK = 4
VALUES = ("K", "M", "X")
# Khóa trong attrs_in_query -> tên trường trong labels_long.csv
FIELD_NAME = {"màu": "MAU", "chất liệu": "CHAT_LIEU", "kiểu dáng": "KIEU_DANG", "phong cách": "PHONG_CACH"}
SHEET = "label"
HEADERS = (["pair_id", "query_id", "query_text"] + [f"ask_{i}" for i in range(1, MAX_ASK + 1)]
           + ["name", "colors", "description", "images", "v_loai"] + [f"v_{i}" for i in range(1, MAX_ASK + 1)]
           + ["evidence", "clause_id", "flags", "note"])


def qnum(qid):
    return int("".join(ch for ch in qid if ch.isdigit()))


def queries_path():
    # Truy vấn đã khóa ở check_queries.py nếu có; không thì bản gốc.
    chk = BENCH / "queries_200_checked.csv"
    return chk if chk.exists() else BENCH / "queries_200.csv"


def read_queries():
    with open(queries_path(), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_attrs(raw):
    """'màu=đen; chất liệu=cotton' -> [('màu','đen'), ...] theo đúng thứ tự trong chuỗi."""
    out = []
    for part in [p.strip() for p in (raw or "").split(";") if p.strip()]:
        k, _, v = part.partition("=")
        out.append((k.strip(), v.strip()))
    return out


def load_products():
    out = {}
    with open(TEST_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                out[p["id"]] = p
    return out


def load_run(path):
    """{qid: [product_id theo hạng tăng dần]}."""
    tmp = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 6:
                tmp.setdefault(p[0], []).append((int(p[3]), p[2]))
    return {q: [pid for _, pid in sorted(v)] for q, v in tmp.items()}


def label_from(loai, attrs):
    """Công thức nhãn chung (phương pháp mục 3), chạy bằng script chứ không do người chọn.
    Có M ở loại hoặc ở bất kỳ thuộc tính -> 0; loại K và mọi thuộc tính K -> 2; còn lại (có X, không M) -> 1."""
    if loai == "M" or "M" in attrs:
        return 0
    if loai == "K" and all(a == "K" for a in attrs):
        return 2
    return 1


def read_pool():
    """{pair_id: {query_id, product_id, item_type, is_seed, systems_and_ranks}}"""
    with open(POOL_CSV, encoding="utf-8", newline="") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def parse_batch_name(name):
    """batch_A_primary_01.xlsx -> ('A', 'primary', '01'); regrade: batch_A_regrade_01.xlsx."""
    m = re.match(r"batch_([A-Z])_(primary|second|regrade)_(\d+)\.xlsx$", name)
    return m.groups() if m else None


def read_filled(path):
    """Đọc một sheet đã điền -> list dict. Giá trị rỗng là ''."""
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[SHEET]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h else "" for h in next(it)]
    col = {h: i for i, h in enumerate(head)}
    miss = [h for h in HEADERS if h not in col]
    if miss:
        raise SystemExit(f"{path.name}: thiếu cột {miss}")
    rows = []
    for r in it:
        if r[col["pair_id"]] is None:
            continue
        rows.append({h: ("" if r[col[h]] is None else str(r[col[h]]).strip()) for h in HEADERS})
    return rows


def load_judgments(queries):
    """Đọc mọi file trong filled/. Trả (judg, problems):
    judg[(annotator, role)][pair_id] = {'loai', 'v': [K/M/X...], 'evidence', 'clause_id', 'flags', 'file', 'mtime'}
    Chỉ lấy đúng số thuộc tính của truy vấn; báo lỗi nếu thiếu hoặc giá trị ngoài K/M/X.
    Ngoại lệ: khi v_loai = M, các ô v_i được phép trống và lưu thành None."""
    from datetime import datetime
    attrs_of = {q["query_id"]: parse_attrs(q["attrs_in_query"]) for q in queries}
    judg, problems = {}, []
    for path in sorted(FILLED_DIR.glob("batch_*.xlsx")):
        info = parse_batch_name(path.name)
        if not info:
            continue
        who, role, _ = info
        mtime = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        for r in read_filled(path):
            n = len(attrs_of[r["query_id"]])
            loai = r["v_loai"].upper()
            raw = [r[f"v_{i}"].upper() for i in range(1, n + 1)]
            if loai == "M":
                # Quy ước: loại M thì nhãn chắc chắn 0, ô thuộc tính được để trống (lưu None).
                # Nếu người gán vẫn điền thì giá trị phải hợp lệ và được giữ nguyên.
                attrs = [v or None for v in raw]
                bad = [v for v in attrs if v is not None and v not in VALUES]
            else:
                attrs = raw
                bad = [v for v in [loai] + raw if v not in VALUES]
            vals = [loai] + attrs
            if bad:
                problems.append(f"{path.name}/{r['pair_id']}: thiếu hoặc sai giá trị {bad} (chỉ K/M/X)")
                continue
            d = judg.setdefault((who, role), {})
            if r["pair_id"] in d:
                problems.append(f"{path.name}/{r['pair_id']}: cặp lặp trong cùng người và vai trò")
                continue
            d[r["pair_id"]] = {"loai": vals[0], "v": vals[1:], "evidence": r["evidence"],
                               "clause_id": r["clause_id"], "flags": r["flags"],
                               "file": path.name, "mtime": mtime}
    return judg, problems


def log(text):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)


def image_paths(p, limit=5):
    """Tất cả ảnh còn file của sản phẩm, ảnh đại diện trước (cùng quy tắc catalog.py)."""
    imgs = sorted(p.get("images") or [], key=lambda x: (not x.get("is_featured", False), x.get("position", 9999)))
    base = []
    try:
        sys.path.insert(0, str(ROOT))
        import config
        base = [Path(b) for b in (getattr(config, "PROCESSED_DIR", None), getattr(config, "IMAGE_DIR", None)) if b]
    except ImportError:
        pass
    out = []
    for im in imgs:
        lp = im.get("local_path")
        if not lp:
            continue
        lp = Path(str(lp).replace("\\", "/"))
        cands = [lp, ROOT / lp] + [b / lp for b in base] + [b / lp.name for b in base]
        hit = next((c for c in cands if c.exists()), None)
        if hit:
            out.append(hit)
        if len(out) >= limit:
            break
    return out


def montage(paths, px=110):
    """Ghép các ảnh thành một dải ngang JPEG (một ảnh mỗi ô để file xlsx không phình)."""
    from PIL import Image
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((px, px))
        ims.append(im)
    strip = Image.new("RGB", (sum(i.width for i in ims) + 4 * (len(ims) - 1), px), "white")
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + 4
    buf = io.BytesIO()
    strip.save(buf, "JPEG", quality=65)
    buf.seek(0)
    return buf