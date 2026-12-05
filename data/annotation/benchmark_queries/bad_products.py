"""
Kiểm tra đầu vào (kế hoạch mục 0) và tạo bad_products.txt

Đầu vào : data/splits/{train,val,test}.jsonl
Đầu ra  : data/annotation/benchmark/bad_products.txt          (mỗi dòng một product_id của TEST)
          data/annotation/benchmark/bad_products_reasons.csv  (product_id, shop, reason)
          log nối vào results/logs/labeling.md
Chạy    : python -m data.annotation.benchmark_queries.bad_products [--no-image-check]
Tiếp    : make_seeds.py, build_pool.py và lint_queries.py đọc bad_products.txt

Sản phẩm Test bị liệt kê khi: không có file ảnh đại diện trên đĩa, hoặc description rỗng. Các sản phẩm này
không được dùng làm hạt giống truy vấn và không được làm cặp kiểm soát của pool.

--no-image-check chỉ để thử script khi chưa có ảnh trên máy; ghi ra bad_products.dryrun.txt, không đụng file thật.
"""

import argparse
import csv
import sys
from collections import Counter

from data.annotation.benchmark_queries import queries_utils as Q

SPLIT_DIR = Q.TEST_PATH.parent
# Split hiện tại (báo cáo xử lý dữ liệu 24/11/2026, 14.470 sản phẩm). Đổi split thì sửa ở đây.
EXPECTED = {"train": 11571, "val": 1450, "test": 1449}
SCHEMA = ["id", "name", "category", "type", "colors", "description", "text", "text_seg", "text_group", "images"]


def check_splits(data, lines):
    """Kích thước, id lặp, tách rời giữa các tập (theo id và text_group), schema. Trả True nếu mọi mục đạt."""
    ok_all = True
    print("=== Kích thước các tập ===")
    for s, rows in data.items():
        ok = len(rows) == EXPECTED[s]
        ok_all &= ok
        print(f"  [{'OK ' if ok else 'LỆCH'}] {s}: {len(rows)} (kỳ vọng {EXPECTED[s]})")
        lines.append(f"- {s}: {len(rows)} sản phẩm (kỳ vọng {EXPECTED[s]})")

    ids = {s: {p["id"] for p in rows} for s, rows in data.items()}
    for s, rows in data.items():
        n_dup = len(rows) - len(ids[s])
        ok_all &= n_dup == 0
        print(f"  [{'OK ' if n_dup == 0 else 'LỖI'}] {s}: id lặp trong cùng tập: {n_dup}")
        lines.append(f"- {s}: id lặp trong tập {n_dup}")

    groups = {s: {p.get("text_group") for p in rows if p.get("text_group")} for s, rows in data.items()}
    print("\n=== Tách rời giữa các tập ===")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        n_id, n_g = len(ids[a] & ids[b]), len(groups[a] & groups[b])
        ok = n_id == 0 and n_g == 0
        ok_all &= ok
        print(f"  [{'OK ' if ok else 'LỖI'}] {a} ∩ {b}: id trùng {n_id}, text_group trùng {n_g}")
        lines.append(f"- {a} ∩ {b}: id trùng {n_id}, text_group trùng {n_g}")

    missing_keys = Counter(k for rows in data.values() for p in rows for k in SCHEMA if k not in p)
    print(f"\n=== Schema === trường thiếu: {dict(missing_keys) if missing_keys else 'không'}")
    return ok_all and not missing_keys


def find_bad(test, check_image):
    """[(product_id, shop, lý do)] của sản phẩm Test không dùng được."""
    reasons = []
    for p in test:
        why = []
        if not (p.get("description") or "").strip():
            why.append("mo_ta_rong")
        if check_image:
            if not (p.get("images") or []):
                why.append("khong_co_images")
            elif Q.featured_image_path(p) is None:
                why.append("khong_co_file_anh")
        if why:
            reasons.append((p["id"], p["id"].split("_")[0], "+".join(why)))
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-image-check", action="store_true", help="Bỏ qua kiểm tra ảnh (chỉ để thử script)")
    args = ap.parse_args()

    Q.BENCH.mkdir(parents=True, exist_ok=True)
    lines = []
    data = {s: Q.load_jsonl(SPLIT_DIR / f"{s}.jsonl") for s in ("train", "val", "test")}
    ok_all = check_splits(data, lines)

    test = data["test"]
    reasons = find_bad(test, check_image=not args.no_image_check)
    bad_ids = sorted(r[0] for r in reasons)
    sfx = ".dryrun" if args.no_image_check else ""      # chạy thử không được ghi đè file thật
    with open(Q.BENCH / f"bad_products{sfx}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(bad_ids) + ("\n" if bad_ids else ""))
    with open(Q.BENCH / f"bad_products_reasons{sfx}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "shop", "reason"])
        w.writerows(sorted(reasons))

    print(f"\n=== bad_products (Test): {len(bad_ids)}/{len(test)} sản phẩm không dùng được ===")
    by_reason = Counter(r[2] for r in reasons)
    by_shop = Counter(r[1] for r in reasons)
    tot_shop = Counter(p["id"].split("_")[0] for p in test)
    print("  theo lý do:", dict(by_reason))
    for shop, n in tot_shop.most_common():
        print(f"  {shop:<10} {by_shop[shop]:>4}/{n:<4} ({by_shop[shop] / n:.0%})")
    print(f"  Còn dùng được làm ứng viên hạt giống: {len(test) - len(bad_ids)}")
    if args.no_image_check:
        print("  [CẢNH BÁO] --no-image-check: KHÔNG kiểm tra ảnh, file này chưa dùng được thật.")
    lines.append(f"- bad_products: {len(bad_ids)}/{len(test)}; lý do {dict(by_reason)}; theo shop {dict(by_shop)}")
    lines.append(f"- ứng viên hạt giống còn lại: {len(test) - len(bad_ids)}")
    lines.append(f"- đường dẫn ảnh thử: ROOT, ROOT/local_path, config.PROCESSED_DIR, config.IMAGE_DIR")
    Q.log("bad_products", "\n".join(lines))

    print(f"\nĐã lưu: {Q.BENCH / f'bad_products{sfx}.txt'}")
    print("Hoàn thành." if ok_all else "Xong nhưng CÓ MỤC LỆCH/LỖI ở trên: xem lại trước khi chạy make_seeds.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()