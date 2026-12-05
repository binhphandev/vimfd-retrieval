"""
Chia pool thành lô giao người gán (phương pháp mục 5, 6)

Đầu vào : benchmark/_private/pool_sources.csv, benchmark/queries_200_checked.csv (hoặc queries_200.csv),
          data/splits/test.jsonl, ảnh sản phẩm
Đầu ra  : benchmark/batches/batch_<A|B>_<primary|second|regrade>_NN.xlsx   (sheet "label", cột theo labeling_utils.HEADERS)
          benchmark/_private/assignment.csv      (annotator, role, batch_file, pair_id, query_id; luôn ghi đủ mọi vai trò)
          benchmark/_private/overlap_queries.csv (các truy vấn phần chồng)
          log nối vào results/logs/labeling.md
Chạy    : python -m data.annotation.benchmark_labeling.make_batches [--roles primary,second,regrade] [--force]

Vai trò (hai người A, B; mỗi truy vấn do người KHÔNG viết nó gán chính):
  primary : người không phải tác giả gán toàn bộ pool của truy vấn
  second  : với truy vấn phần chồng, tác giả gán độc lập (chỉ giao sau primary >= 7 ngày để giảm nhớ ý định)
  regrade : người gán chính gán lại một phần cặp của chính mình (đo tự nhất quán), giao sau >= 7 ngày
Phân công tất định theo SEED nên chạy lại từng vai trò vào các ngày khác nhau vẫn khớp assignment.csv.
Sheet KHÔNG chứa product_id, shop, loại cặp, hạng, điểm, hệ thống.
"""

import argparse
import csv
import random
import sys
from collections import defaultdict

from data.annotation.benchmark_labeling import labeling_utils as U

SEED = 42
ANNOTATORS = ("A", "B")
DESC_LIMIT = 3000                    # giới hạn ô Excel là 32.767 ký tự; mô tả dài hơn hiếm và vô ích cho gán nhãn
OVERLAP_CSV = U.PRIVATE / "overlap_queries.csv"
IMG_PX = 90                          # ảnh nhỏ để file lô không phình (mỗi dòng một dải ảnh nhúng)
REGRADE_ROWS_PER_FILE = 500


def n_label(q):
    n = (q.get("n_attrs") or "").strip()
    return "3+" if n in ("3", "3+") else n


def pick_overlap(queries, k):
    """Chọn k truy vấn phần chồng, phân tầng theo (tác giả, n_attrs, danh mục); tổng đúng k nhờ chia phần dư."""
    strata = defaultdict(list)
    for q in queries:
        strata[(q["author"], n_label(q), q.get("category", ""))].append(q["query_id"])
    quota, rest = {}, []
    for key, ids in sorted(strata.items()):
        exact = k * len(ids) / len(queries)
        quota[key] = int(exact)
        rest.append((exact - int(exact), key))
    for _, key in sorted(rest, reverse=True)[: k - sum(quota.values())]:
        quota[key] += 1
    rng = random.Random(f"{SEED}:overlap")
    chosen = [qid for key, ids in sorted(strata.items()) for qid in rng.sample(sorted(ids), min(quota[key], len(ids)))]
    return sorted(chosen, key=U.qnum)


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def build_assignment(queries, pool, overlap, qpb, regrade_frac):
    """Trả (files, rows): files[tên_file] = [pair_id theo thứ tự hiển thị]; rows cho assignment.csv."""
    author = {q["query_id"]: q["author"] for q in queries}
    if set(author.values()) != set(ANNOTATORS):
        raise SystemExit(f"Cột author phải gồm đúng {ANNOTATORS}, nhận {sorted(set(author.values()))}")
    by_q = defaultdict(list)
    for pid in sorted(pool):                       # pair_id đã xáo lúc build_pool nên thứ tự này không lộ hệ thống
        by_q[pool[pid]["query_id"]].append(pid)
    files, rows = {}, []

    def add(who, role, idx, pids):
        name = f"batch_{who}_{role}_{idx:02d}.xlsx"
        files[name] = pids
        rows.extend({"annotator": who, "role": role, "batch_file": name, "pair_id": p,
                     "query_id": pool[p]["query_id"]} for p in pids)

    for who in ANNOTATORS:
        mine = sorted((q for q in author if author[q] != who), key=U.qnum)
        primary = []
        for i, grp in enumerate(chunks(mine, qpb), 1):
            pids = [p for q in grp for p in by_q[q]]
            add(who, "primary", i, pids)
            primary += pids
        second_qs = sorted((q for q in overlap if author[q] == who), key=U.qnum)
        for i, grp in enumerate(chunks(second_qs, qpb), 1):
            add(who, "second", i, [p for q in grp for p in by_q[q]])
        rng = random.Random(f"{SEED}:regrade:{who}")
        pick = rng.sample(sorted(primary), round(regrade_frac * len(primary)))
        rng.shuffle(pick)                          # trộn giữa các truy vấn để không nhận ra ngữ cảnh cũ
        for i, grp in enumerate(chunks(pick, REGRADE_ROWS_PER_FILE), 1):
            add(who, "regrade", i, grp)
    assigned = [r["pair_id"] for r in rows if r["role"] == "primary"]
    if sorted(assigned) != sorted(pool):
        raise SystemExit("Mỗi cặp trong pool phải có đúng một người gán chính; phân công hiện tại lệch.")
    return files, rows


def montage_bytes(pid, prods, cache):
    # Cùng một sản phẩm xuất hiện ở nhiều truy vấn: dựng dải ảnh một lần.
    if pid not in cache:
        paths = U.image_paths(prods[pid])
        cache[pid] = U.montage(paths, IMG_PX).getvalue() if paths else None
    return cache[pid]


def write_batch(path, pair_ids, pool, queries, prods, cache):
    import io
    import openpyxl
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = U.SHEET
    ws.append(U.HEADERS)
    col = {h: i for i, h in enumerate(U.HEADERS, start=1)}
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    answer = PatternFill("solid", fgColor="FFF2CC")
    keep = []
    for r, pid in enumerate(pair_ids, start=2):
        info = pool[pid]
        q, p = queries[info["query_id"]], prods[info["product_id"]]
        asks = [f"{k}: {v}" for k, v in U.parse_attrs(q["attrs_in_query"])]
        if len(asks) > U.MAX_ASK:
            raise SystemExit(f"{q['query_id']}: {len(asks)} thuộc tính > {U.MAX_ASK}")
        vals = {"pair_id": pid, "query_id": q["query_id"], "query_text": q["query_text"],
                "name": p.get("name", ""), "colors": "; ".join(map(str, p.get("colors") or [])),
                "description": (p.get("description") or "")[:DESC_LIMIT]}
        for i in range(U.MAX_ASK):
            vals[f"ask_{i + 1}"] = asks[i] if i < len(asks) else None
        ws.append([vals.get(h) for h in U.HEADERS])
        for c in ws[r]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for h in ["v_loai"] + [f"v_{i}" for i in range(1, U.MAX_ASK + 1)]:
            ws.cell(row=r, column=col[h]).fill = answer
        data = montage_bytes(info["product_id"], prods, cache)
        if data:
            keep.append(io.BytesIO(data))
            ws.add_image(XLImage(keep[-1]), f"{get_column_letter(col['images'])}{r}")
            ws.row_dimensions[r].height = 85
        else:
            ws.cell(row=r, column=col["images"], value="(không có ảnh)")
    widths = {"pair_id": 11, "query_id": 8, "query_text": 28, "name": 36, "colors": 16, "description": 60, "images": 82,
              "v_loai": 8, "evidence": 14, "clause_id": 10, "flags": 14, "note": 24}
    for h, i in col.items():
        ws.column_dimensions[get_column_letter(i)].width = widths.get(h, 18 if h.startswith("ask_") else 6)
    dv = DataValidation(type="list", formula1='"K,M,X"', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv)
    for h in ["v_loai"] + [f"v_{i}" for i in range(1, U.MAX_ASK + 1)]:
        L = get_column_letter(col[h])
        dv.add(f"{L}2:{L}{len(pair_ids) + 1}")
    ws.freeze_panes = "D2"
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="primary,second,regrade", help="Vai trò cần xuất file xlsx")
    ap.add_argument("--queries-per-batch", type=int, default=10, help="Nhỏ để file Excel (có ảnh nhúng) không quá nặng")
    ap.add_argument("--overlap", type=int, default=50, help="Số truy vấn phần chồng")
    ap.add_argument("--regrade-frac", type=float, default=0.08)
    ap.add_argument("--sec-per-pair", type=float, default=10)
    ap.add_argument("--force", action="store_true", help="Ghi đè file lô đã có")
    a = ap.parse_args()

    if not U.POOL_CSV.exists():
        raise SystemExit("Chưa có pool_sources.csv: chạy build_pool.py trước.")
    queries = U.read_queries()
    qmap = {q["query_id"]: q for q in queries}
    pool = U.read_pool()
    overlap = pick_overlap(queries, a.overlap)
    files, rows = build_assignment(queries, pool, overlap, a.queries_per_batch, a.regrade_frac)

    U.PRIVATE.mkdir(parents=True, exist_ok=True)
    with open(OVERLAP_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "author", "n_attrs", "category"])
        w.writerows((q, qmap[q]["author"], n_label(qmap[q]), qmap[q].get("category", "")) for q in overlap)
    with open(U.ASSIGN_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["annotator", "role", "batch_file", "pair_id", "query_id"])
        w.writeheader()
        w.writerows(rows)

    roles = set(a.roles.split(","))
    todo = {n: p for n, p in files.items() if U.parse_batch_name(n)[1] in roles}
    U.BATCH_DIR.mkdir(parents=True, exist_ok=True)
    exist = [n for n in todo if (U.BATCH_DIR / n).exists()]
    if exist and not a.force:
        raise SystemExit(f"{len(exist)} file lô đã có (ví dụ {exist[0]}); dùng --force nếu chủ ý ghi đè.")
    prods, cache = U.load_products(), {}
    for n, pids in sorted(todo.items()):
        write_batch(U.BATCH_DIR / n, pids, pool, qmap, prods, cache)
        print(f"  {n:<32} {len(pids):>5} cặp")

    per = defaultdict(int)
    for r in rows:
        per[(r["annotator"], r["role"])] += 1
    print(f"\nPhần chồng: {len(overlap)} truy vấn ({sum(qmap[q]['author'] == 'A' for q in overlap)} của A, "
          f"{sum(qmap[q]['author'] == 'B' for q in overlap)} của B) -> {OVERLAP_CSV.name}")
    for who in ANNOTATORS:
        n = sum(v for (w, _), v in per.items() if w == who)
        print(f"  người {who}: primary {per[(who, 'primary')]}, second {per[(who, 'second')]}, regrade {per[(who, 'regrade')]}"
              f"  -> {n} phán đoán, {n * a.sec_per_pair / 3600:.1f} giờ ở {a.sec_per_pair:g} giây/cặp")
    U.log(f"\n## make_batches\n- {len(files)} file, {len(rows)} phán đoán, roles xuất: {sorted(roles)}\n")


if __name__ == "__main__":
    sys.exit(main())
