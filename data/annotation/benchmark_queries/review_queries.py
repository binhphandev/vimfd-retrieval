"""
Kiểm định truy vấn bởi người khác người viết (phương pháp mục 1.2, 1.3)

Hai lệnh con:
  export --round N   Sinh sheet cho người kiểm
  merge  --round N   Gộp sheet đã điền, sửa truy vấn, ghi queries_200.csv

Vòng 1: người KHÔNG viết truy vấn kiểm (A kiểm Q101-Q200 của B, B kiểm Q001-Q100 của A), gồm cả 200 truy vấn.
Vòng 2: chỉ các truy vấn đã sửa ở vòng 1 (query_changed=1), do TÁC GIẢ xác nhận bản sửa vẫn đúng ý.
Lặp vòng cho đến khi một vòng không còn sửa gì thì truy vấn coi như khóa.

Đầu vào : benchmark/queries_200.csv (gốc, chỉ đọc) và queries_200_checked.csv (nếu đã có, dùng cho vòng sau), data/splits/test.jsonl,
          benchmark/filled/query_check_r<N>_<A|B>.xlsx (merge; người kiểm điền)
Đầu ra  : export -> benchmark/batches/query_check_r<N>_<A|B>.xlsx
          merge  -> benchmark/queries_200_checked.csv (cột thêm: query_changed, query_text_v1, attrs_in_query_v1,
                    checked_by, check_note); log nối vào results/logs/labeling.md
Chạy    : python -m data.annotation.benchmark_queries.review_queries export --round 1
          python -m data.annotation.benchmark_queries.review_queries merge --round 1

Người kiểm điền 4 cột cuối của sheet:
  attrs_ok              đúng / sai: từng thuộc tính trong attrs_in_query có đúng với thẻ sản phẩm không
  extra_constraints     ràng buộc có trong query_text nhưng KHÔNG nằm trong attrs_in_query (ví dụ "cổ tròn")
  fixed_query_text      bắt buộc nếu có extra_constraints (bỏ ràng buộc thừa khỏi truy vấn)
  fixed_attrs_in_query  bắt buộc nếu attrs_ok = sai và không sửa query_text; dạng "màu=đen; chất liệu=cotton"
"""

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "data/annotation/benchmark"
SRC_CSV = BENCH / "queries_200.csv"            # bản gốc, CHỈ ĐỌC, không bao giờ bị sửa hay đổi tên
QUERIES_CSV = BENCH / "queries_200_checked.csv"  # bản đã kiểm định, merge ghi vào đây
TEST_PATH = ROOT / "data/splits/test.jsonl"
BATCH_DIR = BENCH / "batches"
FILLED_DIR = BENCH / "filled"
LOG_PATH = ROOT / "results/logs/labeling.md"

# Cùng tập khóa với g1_check_queries200.py: thuộc tính được phép có trong truy vấn.
VALID_ATTR_KEYS = {"màu", "chất liệu", "kiểu dáng", "phong cách"}
EXTRA_COLS = ["query_changed", "query_text_v1", "attrs_in_query_v1", "checked_by", "check_note"]
SHEET = "check"
HEADERS = ["query_id", "query_text", "attrs_in_query", "category", "type", "name", "colors",
           "description", "image", "attrs_ok", "extra_constraints", "fixed_query_text",
           "fixed_attrs_in_query", "note"]
DESC_LIMIT = 800
THUMB_PX = 160


# ── Tiện ích ──────────────────────────────────────────────────────
def read_queries():
    # Vòng sau đọc bản đã kiểm định nếu có; vòng 1 đọc bản gốc.
    with open(QUERIES_CSV if QUERIES_CSV.exists() else SRC_CSV, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames)


def write_queries(rows, fields):
    # utf-8-sig giống file gốc (có BOM) và là kiểu g1/v10 đang đọc.
    with open(QUERIES_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_products():
    import json
    out = {}
    with open(TEST_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                out[p["id"]] = p
    return out


def featured_image_path(p):
    """Ảnh đại diện: is_featured trước, rồi position nhỏ nhất; cùng quy tắc catalog.py và V9."""
    imgs = sorted(p.get("images") or [], key=lambda x: (not x.get("is_featured", False), x.get("position", 9999)))
    if not imgs or not imgs[0].get("local_path"):
        return None
    lp = Path(str(imgs[0]["local_path"]).replace("\\", "/"))
    cands = [lp, ROOT / lp]
    try:
        sys.path.insert(0, str(ROOT))
        import config
        for attr in ("PROCESSED_DIR", "IMAGE_DIR"):
            base = getattr(config, attr, None)
            if base:
                cands.append(Path(base) / (lp if attr == "PROCESSED_DIR" else lp.name))
    except ImportError:
        pass
    return next((c for c in cands if c.exists()), None)


def thumb(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((THUMB_PX, THUMB_PX))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf


def parse_attrs(raw):
    """'màu=đen; chất liệu=cotton' -> [(khóa, giá trị)]; None nếu sai định dạng."""
    out = []
    for part in [p.strip() for p in (raw or "").split(";") if p.strip()]:
        if "=" not in part:
            return None
        k, v = [x.strip() for x in part.split("=", 1)]
        if k not in VALID_ATTR_KEYS or not v:
            return None
        out.append((k, v))
    return out or None


def n_attrs_label(attrs):
    n = len({k for k, _ in attrs})
    return "3+" if n >= 3 else str(n)


def checker_of(author, rnd):
    # Vòng 1: người kia kiểm. Vòng 2: tác giả xác nhận bản sửa của chính mình.
    return ("B" if author == "A" else "A") if rnd == 1 else author


# ── export ────────────────────────────────────────────────────────
def cmd_export(rnd):
    import openpyxl
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    rows, fields = read_queries()
    if rnd > 1:
        rows = [r for r in rows if r.get("query_changed") == "1"]
        if not rows:
            raise SystemExit("Không còn truy vấn nào đã sửa: truy vấn đã khóa, không cần vòng này.")
    prods = load_products()
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Vòng {rnd}: {len(rows)} truy vấn từ {(QUERIES_CSV if QUERIES_CSV.exists() else SRC_CSV).name}")
    for who in ("A", "B"):
        mine = [r for r in rows if checker_of(r["author"], rnd) == who]
        if not mine:
            continue
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = SHEET
        ws.append(HEADERS)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDEBF7")
        keep, noimg = [], 0
        for i, r in enumerate(mine, start=2):
            p = prods[r["seed_id"]]
            ws.append([r["query_id"], r["query_text"], r["attrs_in_query"], p.get("category", ""),
                       p.get("type", ""), p.get("name", ""), "; ".join(map(str, p.get("colors") or [])),
                       (p.get("description") or "")[:DESC_LIMIT], None, None, None, None, None, None])
            for c in ws[i]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
            ip = featured_image_path(p)
            if ip:
                buf = thumb(ip)
                keep.append(buf)
                ws.add_image(XLImage(buf), f"{chr(65 + HEADERS.index('image'))}{i}")
                ws.row_dimensions[i].height = 125
            else:
                ws.cell(row=i, column=HEADERS.index("image") + 1, value="(không có ảnh)")
                noimg += 1
        for name, w in zip(HEADERS, (8, 30, 30, 9, 14, 40, 18, 60, 24, 10, 22, 30, 30, 20)):
            ws.column_dimensions[chr(65 + HEADERS.index(name))].width = w
        dv = DataValidation(type="list", formula1='"đúng,sai"', allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv)
        col = chr(65 + HEADERS.index("attrs_ok"))
        dv.add(f"{col}2:{col}{len(mine) + 1}")
        ws.freeze_panes = "C2"
        path = BATCH_DIR / f"query_check_r{rnd}_{who}.xlsx"
        wb.save(path)
        print(f"  {path.name}: {len(mine)} truy vấn (tác giả {sorted({r['author'] for r in mine})}), "
              f"{noimg} không có ảnh")


# ── merge ─────────────────────────────────────────────────────────
def read_filled(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[SHEET]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h else "" for h in next(it)]
    col = {h: i for i, h in enumerate(head)}
    miss = [h for h in HEADERS if h not in col]
    if miss:
        raise SystemExit(f"{path.name}: thiếu cột {miss}")
    out = {}
    for r in it:
        if r[col["query_id"]] is None:
            continue
        out[str(r[col["query_id"]]).strip()] = {h: ("" if r[col[h]] is None else str(r[col[h]]).strip())
                                                for h in HEADERS}
    return out


def cmd_merge(rnd):
    rows, fields = read_queries()
    by_id = {r["query_id"]: r for r in rows}
    expect = {r["query_id"] for r in rows if rnd == 1 or r.get("query_changed") == "1"}
    errs, fixes, seen = [], {}, {}
    per_checker = {}
    for who in ("A", "B"):
        path = FILLED_DIR / f"query_check_r{rnd}_{who}.xlsx"
        if not path.exists():
            continue
        data = read_filled(path)
        per_checker[who] = len(data)
        for qid, d in data.items():
            if qid not in by_id:
                errs.append(f"{path.name}: {qid} không có trong queries_200.csv")
                continue
            if checker_of(by_id[qid]["author"], rnd) != who:
                errs.append(f"{path.name}: {qid} do {by_id[qid]['author']} viết, không được {who} kiểm ở vòng {rnd}")
            if qid in seen:
                errs.append(f"{qid}: xuất hiện ở cả {seen[qid]} và {path.name}")
            seen[qid] = path.name
            ok = d["attrs_ok"]
            fq, fa, extra = d["fixed_query_text"], d["fixed_attrs_in_query"], d["extra_constraints"]
            if ok not in ("đúng", "sai"):
                errs.append(f"{qid}: attrs_ok phải là đúng/sai, nhận {ok!r}")
                continue
            if extra and not fq:
                errs.append(f"{qid}: có extra_constraints nhưng thiếu fixed_query_text")
            if ok == "sai" and not (fq or fa):
                errs.append(f"{qid}: attrs_ok = sai nhưng không có fixed_query_text hoặc fixed_attrs_in_query")
            if fa and parse_attrs(fa) is None:
                errs.append(f"{qid}: fixed_attrs_in_query sai định dạng/khóa: {fa!r}")
            if fq and not 2 <= len(fq.split()) <= 12:
                errs.append(f"{qid}: fixed_query_text phải 2-12 từ ({len(fq.split())})")
            fixes[qid] = (fq, fa, d["note"] or extra)
    missing = sorted(expect - set(seen))
    if missing:
        errs.append(f"Còn {len(missing)} truy vấn chưa được kiểm, ví dụ {missing[:5]}")
    if errs:
        print(f"{len(errs)} LỖI, chưa ghi gì:")
        for e in errs[:40]:
            print("  ", e)
        sys.exit(1)

    for c in EXTRA_COLS:
        if c not in fields:
            fields.append(c)
    changed = []
    for r in rows:
        for c in EXTRA_COLS:
            r.setdefault(c, "")
        qid = r["query_id"]
        if rnd == 1:
            r["query_changed"] = "0"
        if qid not in fixes:
            continue
        fq, fa, note = fixes[qid]
        who = checker_of(r["author"], rnd)
        r["checked_by"] = ",".join(filter(None, [r["checked_by"], who]))
        if note:
            r["check_note"] = (r["check_note"] + " | " if r["check_note"] else "") + f"r{rnd}: {note}"
        if (fq and fq != r["query_text"]) or (fa and fa != r["attrs_in_query"]):
            if not r["query_text_v1"]:
                r["query_text_v1"], r["attrs_in_query_v1"] = r["query_text"], r["attrs_in_query"]
            if fq:
                r["query_text"] = fq
            if fa:
                r["attrs_in_query"] = fa
                r["n_attrs"] = n_attrs_label(parse_attrs(fa))
            r["query_changed"] = "1"
            changed.append(qid)
        elif rnd > 1:
            r["query_changed"] = "0"             # vòng 2 xác nhận bản sửa: không đổi nữa nghĩa là khóa
    write_queries(rows, fields)

    import hashlib
    sha = hashlib.sha256(QUERIES_CSV.read_bytes()).hexdigest()
    print(f"\nVòng {rnd}: đã kiểm {len(seen)} truy vấn ({per_checker}); sửa {len(changed)}: {sorted(changed)[:20]}")
    print(f"Đã lưu {QUERIES_CSV}  sha256 {sha[:12]}")
    if changed:
        print(f"→ Chạy export --round {rnd + 1} để tác giả xác nhận bản sửa.")
    else:
        print("→ Không còn gì sửa: truy vấn đã khóa. Chạy g1_check_queries200.py rồi freeze_systems.py (đã tự đọc queries_200_checked.csv).")
    print("LƯU Ý: nếu query_text đổi thì xóa benchmark/translations.csv và trỏ V7, V8 sang queries_200_checked.csv (run_baselines chỉ kiểm query_id,"
          " không phát hiện chữ đổi), chạy lại V7, V7b, V8 trước khi freeze_systems.py.")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n## review_queries merge r{rnd}\n- kiểm {len(seen)}, sửa {len(changed)}, sha256 {sha[:12]}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export", "merge"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    cmd_export(a.round) if a.command == "export" else cmd_merge(a.round)