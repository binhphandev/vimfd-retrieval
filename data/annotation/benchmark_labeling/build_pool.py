"""
Dựng pool gán nhãn (phương pháp mục 4)

Đầu vào : benchmark/frozen_systems.json (hệ thống, hash .run), các file .run trong đó,
          benchmark/queries_200_checked.csv (hoặc queries_200.csv), data/splits/test.jsonl
Đầu ra  : benchmark/_private/pool_sources.csv
            query_id, pair_id, product_id, item_type, is_seed, systems_and_ranks
            item_type: pool (nằm trong top-K của >= 1 hệ thống) | ctrl_pos (hạt giống, chỉ có nhờ được thêm)
                       | ctrl_miss (ngẫu nhiên cùng danh mục, đo độ thiếu hụt của pool)
                       | ctrl_neg (ngẫu nhiên khác danh mục, âm hiển nhiên)
          log nối vào results/logs/labeling.md
Chạy    : python -m data.annotation.benchmark_labeling.build_pool [--depth 10] [--sec-per-pair 10]

Pool = hợp top-K của MỌI hệ thống đóng băng, nên judged@K = 1,0 của từng hệ thống bằng cấu trúc (không cần gán bổ sung
sau). K phải bằng độ sâu chỉ số: nếu hạ K xuống 5 thì chỉ số chính cũng phải đổi thành @5.
File này lộ nguồn của từng cặp, KHÔNG đưa cho người gán và không mở trước khi mọi nhãn khóa.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter

from data.annotation.benchmark_labeling import labeling_utils as U

SEED = 42
N_MISS, N_NEG = 3, 2


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def verify_frozen(frozen):
    """Pool chỉ được dựng trên đúng run và truy vấn đã đóng băng (kiểm nhanh; kiểm đủ: freeze_systems --verify)."""
    errs = []
    if sha(U.queries_path()) != frozen["queries_sha256"]:
        errs.append(f"{U.queries_path().name} đã đổi so với lúc đóng băng")
    for name, s in frozen["systems"].items():
        p = U.ROOT / s["path"]
        if not p.exists() or sha(p) != s["sha256"]:
            errs.append(f"run {name} lệch hash hoặc thiếu")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=10, help="K của pool (phải bằng độ sâu chỉ số)")
    ap.add_argument("--sec-per-pair", type=float, default=10, help="Ước lượng giây mỗi cặp; đo lại ở vòng thử")
    ap.add_argument("--force", action="store_true", help="Ghi đè pool_sources.csv đã có")
    a = ap.parse_args()

    if U.POOL_CSV.exists() and not a.force:
        raise SystemExit(f"{U.POOL_CSV.name} đã có (pool đã dùng để chia lô). Dùng --force chỉ khi chủ ý dựng lại.")
    if not U.FROZEN_JSON.exists():
        raise SystemExit("Chưa có frozen_systems.json: chạy freeze_systems.py trước.")
    frozen = json.load(open(U.FROZEN_JSON, encoding="utf-8"))
    errs = verify_frozen(frozen)
    if errs:
        raise SystemExit("Trạng thái đĩa lệch frozen_systems.json:\n  " + "\n  ".join(errs))

    queries = U.read_queries()
    prods = U.load_products()
    systems = [n for n, s in frozen["systems"].items() if s.get("report")]
    runs = {n: U.load_run(U.ROOT / frozen["systems"][n]["path"]) for n in systems}
    # Cặp kiểm soát chỉ lấy từ sản phẩm có mô tả: sản phẩm mô tả rỗng gần như không có bằng chứng nên sẽ cho nhãn 1 thay vì 0
    bad_path = U.BENCH / "bad_products.txt"
    bad = set(bad_path.read_text(encoding="utf-8").split()) if bad_path.exists() else set()
    by_cat = {}
    for pid, p in prods.items():
        if pid not in bad:
            by_cat.setdefault(p.get("category", ""), []).append(pid)
    print(f"Hệ thống ({len(systems)}): {', '.join(systems)}; K = {a.depth}; {len(queries)} truy vấn")
    if a.depth != 10:
        print(f"CẢNH BÁO: K = {a.depth} != 10, chỉ số chính phải đổi thành @{a.depth} trong analysis_plan.md")

    rows, sizes, seed_in = [], [], 0
    cnt = Counter()
    for q in queries:
        qid, seed = q["query_id"], q["seed_id"]
        rng = random.Random(f"{SEED}:{qid}")           # RNG riêng mỗi truy vấn: tái lập được, độc lập thứ tự truy vấn
        src = {}
        for s in systems:
            for rank, pid in enumerate(runs[s][qid][:a.depth], start=1):
                src.setdefault(pid, []).append(f"{s}:{rank}")
        in_sys = set(src)
        items = {pid: ("pool", v) for pid, v in src.items()}
        if seed in items:
            seed_in += 1
        else:
            items[seed] = ("ctrl_pos", [])
        cat = prods[seed].get("category", "")
        taken = set(items)
        same = [p for p in by_cat.get(cat, []) if p not in taken]
        diff = [p for c, ps in by_cat.items() if c != cat for p in ps if p not in taken]
        for pid in rng.sample(sorted(same), min(N_MISS, len(same))):
            items[pid] = ("ctrl_miss", [])
        for pid in rng.sample(sorted(diff), min(N_NEG, len(diff))):
            items[pid] = ("ctrl_neg", [])
        order = sorted(items)
        rng.shuffle(order)                              # thứ tự cặp không mang thông tin về hệ thống hay hạng
        for i, pid in enumerate(order, start=1):
            t, v = items[pid]
            rows.append({"query_id": qid, "pair_id": f"{qid}-{i:02d}", "product_id": pid, "item_type": t,
                         "is_seed": int(pid == seed), "systems_and_ranks": ";".join(v)})
            cnt[t] += 1
        sizes.append(len(order))
        # top-K của mọi hệ thống phải nằm trọn trong pool (judged@K = 1,0)
        assert all(pid in items for s in systems for pid in runs[s][qid][:a.depth]), qid

    U.PRIVATE.mkdir(parents=True, exist_ok=True)
    with open(U.POOL_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    hours = n * a.sec_per_pair / 3600
    print(f"\nĐã lưu {U.POOL_CSV}")
    print(f"  tổng cặp            : {n}")
    print(f"  cỡ pool/truy vấn    : min {min(sizes)}  trung bình {n / len(sizes):.1f}  max {max(sizes)}")
    print(f"  theo loại           : {dict(cnt)}")
    print(f"  hạt giống đã nằm trong top-{a.depth} của hệ thống: {seed_in}/{len(queries)}")
    print(f"  công gán ước lượng  : {hours:.1f} giờ ở {a.sec_per_pair:g} giây/cặp (chưa tính phần chồng và gán lại)")
    U.log(f"\n## build_pool\n- K={a.depth}, {len(systems)} hệ thống, {n} cặp, cỡ pool trung bình {n / len(sizes):.1f}, "
          f"{dict(cnt)}\n")


if __name__ == "__main__":
    sys.exit(main())