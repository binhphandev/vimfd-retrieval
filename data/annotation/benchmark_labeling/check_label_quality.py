"""
Kiểm soát chất lượng nhãn (phương pháp mục 8); chạy sau MỖI lô để phát hiện sớm sự trôi tiêu chuẩn

Đầu vào : benchmark/filled/batch_*.xlsx (người gán trả về, giữ nguyên tên), benchmark/_private/pool_sources.csv,
          benchmark/_private/assignment.csv, benchmark/queries_200_checked.csv (hoặc queries_200.csv)
Đầu ra  : benchmark/quality.txt (ghi đè mỗi lần); benchmark/_private/third_check_sample.csv (nếu --sample-third);
          log nối vào results/logs/labeling.md; thoát mã 1 nếu có kiểm tra không đạt
Chạy    : python -m data.annotation.benchmark_labeling.check_label_quality [--sample-third]

Các kiểm tra (nhãn chung tính bằng label_from, không do người chọn):
  1. Đủ nhãn so với kế hoạch giao lô
  2. Cặp hạt giống: nhãn 2; cặp không đạt xem lại từng cái (lỗi truy vấn hay lỗi gán)
  3. Cặp âm hiển nhiên (ctrl_neg): tỉ lệ nhãn 0 theo từng người, từng file >= ngưỡng
  4. Cặp ngẫu nhiên cùng danh mục (ctrl_miss): tỉ lệ nhãn >= 1 = độ thiếu hụt của pool (chỉ báo cáo)
  5. Tự nhất quán: cùng người, lô gán lại so với lô chính
  6. Đồng thuận giữa hai người trên phần chồng: κ tuyến tính (kèm CI bootstrap theo truy vấn), Gwet AC1, ma trận nhầm lẫn,
     chiều lệch, κ theo từng thuộc tính (M=0, X=1, K=2, tuyến tính)
"""

import argparse
import csv
import io
import random
import sys
from collections import Counter, defaultdict

from data.annotation.benchmark_labeling import labeling_utils as U

ORD = {"M": 0, "X": 1, "K": 2}


def kappa(a, b, weights="linear", labels=(0, 1, 2)):
    from sklearn.metrics import cohen_kappa_score
    if len(a) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b, labels=list(labels), weights=weights))


def ac1(a, b, labels=(0, 1, 2)):
    """Gwet AC1 cho hai người: ít bị nghịch lý κ khi nhãn lệch hẳn về một giá trị (nhiều nhãn 0)."""
    n, k = len(a), len(labels)
    if n == 0:
        return float("nan")
    pa = sum(x == y for x, y in zip(a, b)) / n
    pe = 0.0
    for c in labels:
        pi = (a.count(c) + b.count(c)) / (2 * n)
        pe += pi * (1 - pi)
    pe /= (k - 1)
    return (pa - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_ci(qids, la, lb, n_iter=1000, seed=42):
    """CI 95% của κ tuyến tính, lấy mẫu lại theo TRUY VẤN (các cặp cùng truy vấn không độc lập)."""
    by_q = defaultdict(list)
    for q, x, y in zip(qids, la, lb):
        by_q[q].append((x, y))
    keys, rng, vals = sorted(by_q), random.Random(seed), []
    for _ in range(n_iter):
        s = [p for q in (rng.choice(keys) for _ in keys) for p in by_q[q]]
        v = kappa([x for x, _ in s], [y for _, y in s])
        if v == v:
            vals.append(v)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if len(vals) > 20 else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-kappa", type=float, default=0.70)
    ap.add_argument("--field-kappa", type=float, default=0.75)
    ap.add_argument("--self-kappa", type=float, default=0.80)
    ap.add_argument("--neg-rate", type=float, default=0.98)
    ap.add_argument("--sample-third", action="store_true", help="Ghi mẫu 5%% cặp chỉ một người gán cho người kiểm thứ ba")
    a = ap.parse_args()

    excl = {}
    _p = U.PRIVATE / "seed_excluded.csv"
    if _p.exists():
        with open(_p, encoding="utf-8-sig", newline="") as _f:
            excl = {r["pair_id"]: r["reason"] for r in csv.DictReader(_f)}
    queries = {q["query_id"]: q for q in U.read_queries()}
    pool = U.read_pool()
    judg, problems = U.load_judgments(list(queries.values()))
    out, fails = io.StringIO(), []

    def P(s=""):
        print(s)
        out.write(s + "\n")

    P("# Kiểm soát chất lượng nhãn")
    if not judg:
        raise SystemExit("Chưa có file nào trong filled/ (batch_*.xlsx).")

    # nhãn chung của từng cặp theo (người, vai trò)
    label = {k: {p: U.label_from(j["loai"], j["v"]) for p, j in d.items()} for k, d in judg.items()}

    # 1. đủ nhãn
    expected = Counter()
    with open(U.ASSIGN_CSV, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            expected[(r["annotator"], r["role"], r["batch_file"])] += 1
    P("\n## 1. Độ đầy đủ")
    got = Counter()
    for (who, role), d in judg.items():
        for j in d.values():
            got[(who, role, j["file"])] += 1
    for k in sorted(set(expected) | set(got)):
        if k in got or k in expected:
            P(f"  {k[2]:<30} {got.get(k, 0):>5}/{expected.get(k, 0)}")
            if k in got and got[k] < expected[k]:
                fails.append(f"{k[2]}: còn {expected[k] - got[k]} cặp chưa có nhãn hợp lệ")
    for p in problems[:15]:
        P("  [LỖI] " + p)
    if problems:
        fails.append(f"{len(problems)} dòng sai giá trị hoặc lặp (xem trên)")

    # 2, 3, 4: cặp kiểm soát, theo từng người và từng file
    P("\n## 2-4. Cặp kiểm soát (chỉ lô chính và lô second, bỏ lô gán lại)")
    seed_bad = []
    for (who, role), d in sorted(label.items()):
        if role == "regrade":
            continue
        per_file = defaultdict(lambda: Counter())
        for p, lab in d.items():
            r, f = pool[p], judg[(who, role)][p]["file"]
            if r["is_seed"] == "1" and p not in excl:
                per_file[f]["seed_n"] += 1
                per_file[f]["seed_ok"] += lab == 2
                if lab != 2:
                    seed_bad.append((who, p, lab))
            if r["item_type"] == "ctrl_neg":
                per_file[f]["neg_n"] += 1
                per_file[f]["neg_ok"] += lab == 0
            if r["item_type"] == "ctrl_miss":
                per_file[f]["miss_n"] += 1
                per_file[f]["miss_rel"] += lab >= 1
        for f, c in sorted(per_file.items()):
            neg = c["neg_ok"] / c["neg_n"] if c["neg_n"] else float("nan")
            P(f"  {f:<30} hạt giống nhãn 2: {c['seed_ok']}/{c['seed_n']}   âm hiển nhiên nhãn 0: {c['neg_ok']}/{c['neg_n']} ({neg:.1%})"
              f"   cùng danh mục nhãn>=1: {c['miss_rel']}/{c['miss_n']}")
            if c["neg_n"] and neg < a.neg_rate:
                fails.append(f"{f}: âm hiển nhiên đúng {neg:.1%} < {a.neg_rate:.0%}, gán lại lô này")
    if seed_bad:
        with open(U.PRIVATE / "seed_bad.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["annotator", "pair_id", "label", "query_id"])
            wr.writerows((w, p, l, pool[p]["query_id"]) for w, p, l in seed_bad)
        P(f"  Cặp hạt giống KHÔNG đạt nhãn 2 ({len(seed_bad)}), xem lại từng cặp: " +
          ", ".join(f"{p}({w}:{l})" for w, p, l in seed_bad[:20]))
        fails.append(f"{len(seed_bad)} cặp hạt giống không đạt nhãn 2")

    if excl:
        P(f"  Hạt giống đã loại có lý do ({len(excl)}), xem _private/seed_excluded.csv")

    # 5. tự nhất quán
    P("\n## 5. Tự nhất quán (cùng người, lô gán lại so với lô chính)")
    for who in ("A", "B", "C"):
        rg, pr = label.get((who, "regrade"), {}), label.get((who, "primary"), {})
        keys = sorted(set(rg) & set(pr))
        if not keys:
            continue
        x, y = [pr[k] for k in keys], [rg[k] for k in keys]
        kv = kappa(x, y)
        P(f"  người {who}: {len(keys)} cặp, κ tuyến tính {kv:.3f}, đồng thuận {sum(i == j for i, j in zip(x, y)) / len(keys):.3f}")
        if kv < a.self_kappa:
            fails.append(f"người {who}: tự nhất quán κ {kv:.3f} < {a.self_kappa}")

    # 6. đồng thuận giữa hai người trên phần chồng
    P("\n## 6. Đồng thuận giữa hai người (phần chồng)")
    pairs = []                                        # (pair_id, nhãn người chính, nhãn người thứ hai)
    sec_key = [k for k in label if k[1] == "second"]
    for sk in sec_key:
        for p, ls in label[sk].items():
            q = pool[p]["query_id"]
            primary = next((label[(w, "primary")][p] for w in ("A", "B") if (w, "primary") in label
                            and p in label[(w, "primary")]), None)
            if primary is not None:
                pairs.append((p, primary, ls, q))
    if not pairs:
        P("  Chưa có cặp nào được cả hai gán.")
    else:
        la, lb, qs = [x[1] for x in pairs], [x[2] for x in pairs], [x[3] for x in pairs]
        kv, ci = kappa(la, lb), boot_ci(qs, la, lb)
        P(f"  {len(pairs)} cặp, {len(set(qs))} truy vấn")
        P(f"  κ tuyến tính (nhãn chung): {kv:.3f}  CI 95% [{ci[0]:.3f}; {ci[1]:.3f}]   κ bậc hai: {kappa(la, lb, 'quadratic'):.3f}")
        P(f"  Gwet AC1: {ac1(la, lb):.3f}   đồng thuận chính xác: {sum(x == y for x, y in zip(la, lb)) / len(la):.3f}")
        cm = Counter(zip(la, lb))
        P("  ma trận nhầm lẫn (hàng = người chính, cột = người thứ hai; nhãn 0,1,2):")
        for i in range(3):
            P("    " + " ".join(f"{cm[(i, j)]:5d}" for j in range(3)))
        lower = sum(x < y for x, y in zip(la, lb))
        higher = sum(x > y for x, y in zip(la, lb))
        P(f"  chiều lệch: người chính thấp hơn {lower}, cao hơn {higher}"
          + ("  <- LỆCH MỘT CHIỀU, điều khoản chưa rõ" if min(lower, higher) * 3 < max(lower, higher) and max(lower, higher) >= 20 else ""))
        if kv < a.label_kappa:
            fails.append(f"κ nhãn chung {kv:.3f} < {a.label_kappa}")
        # theo từng thuộc tính: nối judgment của hai người
        per_field = defaultdict(lambda: ([], []))
        disagree = []                                 # (thuộc tính, pair_id, query_id, nhãn người chính, nhãn người thứ hai)
        for p, _, _, q in pairs:
            pj = next(judg[(w, "primary")][p] for w in ("A", "B") if (w, "primary") in judg and p in judg[(w, "primary")])
            sj = next(judg[k][p] for k in sec_key if p in judg[k])
            keys = ["LOAI"] + [U.FIELD_NAME.get(k, k) for k, _ in U.parse_attrs(queries[q]["attrs_in_query"])]
            for name, x, y in zip(keys, [pj["loai"]] + pj["v"], [sj["loai"]] + sj["v"]):
                if x is None or y is None:        # loại M bỏ trống thuộc tính: không có cặp giá trị để so
                    continue
                per_field[name][0].append(ORD[x])
                per_field[name][1].append(ORD[y])
                if x != y:
                    disagree.append((name, p, q, x, y))
        P("  κ theo thuộc tính (M=0, X=1, K=2, tuyến tính; chỉ tính cặp mà CẢ HAI người đều điền thuộc tính, tức không ai gán loại M):")
        for name, (x, y) in sorted(per_field.items()):
            kf = kappa(x, y)
            P(f"    {name:<12} n={len(x):<5} κ={kf:.3f}  AC1={ac1(x, y):.3f}")
            if kf == kf and kf < a.field_kappa:
                fails.append(f"κ thuộc tính {name} {kf:.3f} < {a.field_kappa}")
        # danh sách cặp bất đồng theo từng thuộc tính, để gom mẫu lỗi và làm rõ điều khoản guideline
        with open(U.PRIVATE / "field_disagreements.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["field", "pair_id", "query_id", "primary", "second"])
            wr.writerows(sorted(disagree))
        P(f"  Đã ghi {len(disagree)} bất đồng theo thuộc tính -> _private/field_disagreements.csv")

    # mẫu cho người kiểm thứ ba
    if a.sample_third:
        single = sorted(p for (w, role), d in label.items() if role == "primary" for p in d
                        if not any(p in label[k] for k in sec_key))
        sample = random.Random(42).sample(single, round(0.05 * len(single)))
        with open(U.PRIVATE / "third_check_sample.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["pair_id", "query_id"])
            wr.writerows((p, pool[p]["query_id"]) for p in sorted(sample))
        P(f"\n  Đã ghi mẫu kiểm thứ ba: {len(sample)} cặp -> _private/third_check_sample.csv")

    P("\n## Kết luận")
    P("  " + ("ĐẠT mọi kiểm tra" if not fails else f"{len(fails)} KIỂM TRA KHÔNG ĐẠT:"))
    for f in fails:
        P("   - " + f)
    (U.BENCH / "quality.txt").write_text(out.getvalue(), encoding="utf-8")
    U.log(f"\n## check_label_quality\n- không đạt: {len(fails)}\n")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()