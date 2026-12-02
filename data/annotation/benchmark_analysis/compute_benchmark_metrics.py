"""
V11 — Tính chỉ số đánh giá cho 8 hệ thống (file: compute_benchmark_metrics.py)
Đầu vào:
  - results/runs/{tfidf,bm25,clip_vi2en,bienc_text,fashionclip_vi2en,viclip_ot,dual_encoder,vimfr}.run
  - data/annotation/benchmark/qrels_graded.txt, qrels_strict.txt, qrels_broad.txt   (do build_qrels.py tạo)
      graded (nhãn 0/1/2, gain 2^nhãn-1) -> NDCG@10 chính
      strict (liên quan = nhãn 2)        -> Recall@5/10, MRR@10 chặt
      broad  (liên quan = nhãn >= 1)     -> Recall@5/10, MRR@10 rộng
  - file truy vấn đã khóa: labeling_utils.queries_path() (queries_200_checked.csv nếu có, nếu không thì queries_200.csv),
    cùng file với V7/V8/gán nhãn. BẮT BUỘC có cột query_id, category; n_attrs lấy từ cột n_attrs nếu có, nếu không
    thì đếm từ attrs_in_query (cột này có trong queries_200.csv)
Đầu ra:
  - results/benchmark/metrics_per_query.csv   (--dry-run ghi sang results/benchmark_dryrun/, KHÔNG đè kết quả thật)
  - results/benchmark/metrics_summary.csv
  - results/benchmark/metrics_by_group.csv
  - results/benchmark/worst30.csv
Chạy (từ thư mục gốc dự án, BẮT BUỘC dùng -m, không chạy 'python đường_dẫn.py' vì sẽ không import được config):
      python -m data.annotation.benchmark_analysis.compute_benchmark_metrics
      (thử trên dữ liệu giả trước: ... --dry-run)
Dừng (không ghi bảng) nếu: thiếu file run của hệ thống nào; thiếu cột n_attrs/category; một hệ thống thiếu truy vấn có trong qrels.
"""

import csv
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict

import config
from data.annotation.benchmark_labeling import labeling_utils as U

SEED = 42
random.seed(SEED)

ROOT    = Path(config.ROOT_DIR)
RUNS_DIR  = ROOT / "results/runs"
OUT_DIR   = ROOT / "results/benchmark"
BENCH_DIR    = ROOT / "data/annotation/benchmark"
QRELS_PATHS  = {v: BENCH_DIR / f"qrels_{v}.txt" for v in ("graded", "strict", "broad")}
QUERIES_PATH = Path(U.queries_path())   # cùng file truy vấn với V7/V8/V9/V10 (queries_200_checked.csv nếu có)

NON_BASELINE = {"dual_encoder", "vimfr"}   # baseline = sáu hệ thống còn lại (dual_encoder là ablation, không phải baseline)
SYSTEMS = ["tfidf", "bm25", "clip_vi2en", "bienc_text", "fashionclip_vi2en", "viclip_ot",
           "dual_encoder", "vimfr"]

# ── Tạo dữ liệu giả để thử script trước khi có qrels thật ────────
def make_fake_data():
    """Tạo qrels và run giả để kiểm tra logic tính chỉ số."""
    fake_qids    = [f"Q{i:03d}" for i in range(1, 21)]
    fake_pids    = [f"P{j:04d}" for j in range(1, 101)]
    fake_qrels   = {}
    for qid in fake_qids:
        # Mỗi truy vấn có 5–10 sản phẩm liên quan
        relevant = random.sample(fake_pids, random.randint(5, 10))
        fake_qrels[qid] = {pid: random.choice([1, 2]) for pid in relevant}
        # Một số sản phẩm khác được gán nhãn 0 (đã xét); phần còn lại chưa xét (mặc định 0 khi tính điểm)
        for pid in random.sample([p for p in fake_pids if p not in fake_qrels[qid]], 30):
            fake_qrels[qid][pid] = 0
    
    fake_runs = {}
    for sys in SYSTEMS:
        fake_runs[sys] = {}
        for qid in fake_qids:
            # Top-50 ngẫu nhiên
            ranked = random.sample(fake_pids, 50)
            fake_runs[sys][qid] = [(pid, 50 - i) for i, pid in enumerate(ranked)]
    
    return fake_qrels, fake_runs, {q: {"n_attrs": random.choice(["1","2","3+"]),
                                       "category": random.choice(["áo","quần","phụ kiện"])}
                                   for q in fake_qids}

def derive_variants(graded):
    """Dry-run: suy strict/broad từ graded giống build_qrels."""
    return {"graded": graded,
            "strict": {q: {p: int(l == 2) for p, l in d.items()} for q, d in graded.items()},
            "broad":  {q: {p: int(l >= 1) for p, l in d.items()} for q, d in graded.items()}}

# ── Load qrels ────────────────────────────────────────────────────
def load_qrels(path):
    """qrels[query_id][product_id] = label (0/1/2)"""
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, pid, label = parts[0], parts[1], parts[2], int(parts[3])
            qrels[qid][pid] = label
    return dict(qrels)

# ── Load run files ─────────────────────────────────────────────────
def load_run(path):
    """run[query_id] = [(product_id, score), ...] sắp theo rank"""
    run = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, pid, rank, score, sys = parts[:6]
            run[qid].append((int(rank), pid, float(score)))
    # Sắp theo rank (không dựa vào thứ tự dòng trong file)
    return {q: [(pid, sc) for _, pid, sc in sorted(v)] for q, v in run.items()}

# ── Hàm tính chỉ số ───────────────────────────────────────────────
def recall_at_k(ranked_pids, qrels_q, k):
    """Recall@K = số liên quan trong top-K / tổng liên quan trong pool"""
    r_q = sum(1 for label in qrels_q.values() if label >= 1)
    if r_q == 0:
        return None   # loại khỏi trung bình
    hits = sum(1 for pid in ranked_pids[:k] if qrels_q.get(pid, 0) >= 1)
    return hits / r_q

def ndcg_at_k(ranked_pids, qrels_q, k=10):
    """NDCG@10 với gain = 2^label - 1"""
    def gain(label):
        return 2 ** label - 1
    # DCG
    dcg = sum(
        gain(qrels_q.get(pid, 0)) / math.log2(i + 2)
        for i, pid in enumerate(ranked_pids[:k])
    )
    # IDCG: sắp các nhãn trong pool giảm dần, cắt ở k
    ideal_labels = sorted(qrels_q.values(), reverse=True)[:k]
    idcg = sum(gain(l) / math.log2(i + 2) for i, l in enumerate(ideal_labels))
    if idcg == 0:
        return None
    return dcg / idcg

def mrr_at_k(ranked_pids, qrels_q, k=10):
    """MRR@10: 1/rank của sản phẩm liên quan (nhãn ≥ 1) đầu tiên trong top-K; None nếu R_q = 0 (loại khỏi trung bình)"""
    if not any(l >= 1 for l in qrels_q.values()):
        return None
    for i, pid in enumerate(ranked_pids[:k]):
        if qrels_q.get(pid, 0) >= 1:
            return 1.0 / (i + 1)
    return 0.0

def judged_at_k(ranked_pids, qrels_q, k=10):
    """judged@K: tỉ lệ sản phẩm trong top-K ĐÃ có nhãn trong qrels (kể cả nhãn 0).
    Phần chưa có nhãn bị tính là không liên quan khi chấm điểm, nên số này cho biết điểm bị thiệt bao nhiêu."""
    top = ranked_pids[:k]
    if not top:
        return 0.0
    return sum(1 for pid in top if pid in qrels_q) / len(top)

# ── Bootstrap CI ─────────────────────────────────────────────────
def bootstrap_ci(values, n_bootstrap=10000, ci=0.95):
    """Khoảng tin cậy bootstrap theo truy vấn."""
    n = len(values)
    rng = random.Random(SEED)
    means = []
    for _ in range(n_bootstrap):
        sample = [values[rng.randint(0, n-1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1 - ci) / 2
    lo = means[int(alpha * n_bootstrap)]
    hi = means[int((1 - alpha) * n_bootstrap)]
    return lo, hi

# ── Tính chỉ số cho tất cả hệ thống ─────────────────────────────
PQ_FIELDS = ["system", "query_id", "n_attrs", "category", "ndcg_10",
             "recall_5_strict", "recall_10_strict", "mrr_strict",
             "recall_5_broad", "recall_10_broad", "mrr_broad", "judged_10"]
CI_KEYS = ["ndcg_10", "recall_10_strict", "recall_10_broad"]
AVG_KEYS = ["ndcg_10", "recall_5_strict", "recall_10_strict", "mrr_strict",
            "recall_5_broad", "recall_10_broad", "mrr_broad", "judged_10"]


def compute_all_metrics(runs, qrels, queries_meta):
    """
    runs: {sys_name: {qid: [(pid, score), ...]}}
    qrels: {"graded"|"strict"|"broad": {qid: {pid: label}}}
    queries_meta: {qid: {n_attrs, category}}
    Truy vấn có R_q = 0 ở một biến thể bị loại khỏi trung bình CỦA CHỈ SỐ ĐÓ (ô để trống).
    """
    g, st, br = qrels["graded"], qrels["strict"], qrels["broad"]
    qids = sorted(g)
    for name, d in (("strict", st), ("broad", br)):
        assert set(d) == set(g), f"qrels_{name} khác tập truy vấn với qrels_graded"
    zero_strict = [q for q in qids if not any(l >= 1 for l in st[q].values())]
    zero_broad = [q for q in qids if not any(l >= 1 for l in br[q].values())]
    if zero_strict or zero_broad:
        print(f"  ⚠️  R_q=0: chặt (nhãn 2) {len(zero_strict)} truy vấn, rộng (nhãn>=1) {len(zero_broad)} truy vấn; "
              f"bị loại khỏi trung bình của chỉ số tương ứng")

    def blank(v):
        return v if v is not None else ""

    per_query_rows = []
    for sys_name, run in runs.items():
        for qid in qids:
            ranked = [pid for pid, _ in run.get(qid, [])]
            meta = queries_meta.get(qid, {})
            per_query_rows.append({
                "system": sys_name, "query_id": qid,
                "n_attrs": meta.get("n_attrs", ""), "category": meta.get("category", ""),
                "ndcg_10":          blank(ndcg_at_k(ranked, g[qid], 10)),
                "recall_5_strict":  blank(recall_at_k(ranked, st[qid], 5)),
                "recall_10_strict": blank(recall_at_k(ranked, st[qid], 10)),
                "mrr_strict":       blank(mrr_at_k(ranked, st[qid], 10)),
                "recall_5_broad":   blank(recall_at_k(ranked, br[qid], 5)),
                "recall_10_broad":  blank(recall_at_k(ranked, br[qid], 10)),
                "mrr_broad":        blank(mrr_at_k(ranked, br[qid], 10)),
                "judged_10":        judged_at_k(ranked, g[qid], 10),
            })

    def mean(rows, key):
        v = [r[key] for r in rows if r[key] != ""]
        return sum(v) / len(v) if v else 0.0

    # --- Summary (trung bình + CI bootstrap cho NDCG@10 và Recall@10) ---
    summary_rows = []
    for sys_name in SYSTEMS:
        sys_rows = [r for r in per_query_rows if r["system"] == sys_name]
        row = {"system": sys_name, "n_queries": len(sys_rows)}
        for k in AVG_KEYS:
            row[k] = f"{mean(sys_rows, k):.4f}"
        for k in CI_KEYS:
            v = [r[k] for r in sys_rows if r[k] != ""]
            lo, hi = bootstrap_ci(v) if v else (0.0, 0.0)
            row[k + "_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        summary_rows.append(row)

    # --- Nhóm theo n_attrs và category ---
    group_rows = []
    for sys_name in SYSTEMS:
        sys_rows = [r for r in per_query_rows if r["system"] == sys_name]
        for group_key in ["n_attrs", "category"]:
            groups = defaultdict(list)
            for r in sys_rows:
                groups[r[group_key]].append(r)
            for group_val, grp in sorted(groups.items()):
                group_rows.append({
                    "system": sys_name, "group_key": group_key, "group_val": group_val,
                    "ndcg_10": f"{mean(grp, 'ndcg_10'):.4f}",
                    "recall_10_strict": f"{mean(grp, 'recall_10_strict'):.4f}",
                    "recall_10_broad": f"{mean(grp, 'recall_10_broad'):.4f}",
                    "judged_10": f"{mean(grp, 'judged_10'):.4f}",
                    "n_queries": len(grp),
                })

    return per_query_rows, summary_rows, group_rows

# ── So sánh có cặp (bootstrap) ───────────────────────────────────
def paired_comparison(per_query_rows, sys_a, sys_b, metric="ndcg_10"):
    """Bootstrap khoảng tin cậy của hiệu trung bình sys_a - sys_b."""
    a_map = {r["query_id"]: r[metric] for r in per_query_rows
             if r["system"] == sys_a and r[metric] != ""}
    b_map = {r["query_id"]: r[metric] for r in per_query_rows
             if r["system"] == sys_b and r[metric] != ""}
    common = sorted(set(a_map) & set(b_map))
    diffs  = [a_map[q] - b_map[q] for q in common]
    if not diffs:
        return 0.0, (0.0, 0.0)
    mean_diff = sum(diffs) / len(diffs)
    lo, hi    = bootstrap_ci(diffs)
    return mean_diff, (lo, hi)

def main():
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Dùng dữ liệu giả để kiểm tra script (ghi vào results/benchmark_dryrun/)")
    args = parser.parse_args()
    if args.dry_run:
        OUT_DIR = ROOT / "results/benchmark_dryrun"   # tránh đè bảng thật bằng số ngẫu nhiên
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("=== DRY RUN (dữ liệu giả) ===")
        _g, runs, queries_meta = make_fake_data()
        qrels = derive_variants(_g)
    else:
        print("=== Chạy thật ===")
        # Load qrels
        absent = [str(pp) for pp in QRELS_PATHS.values() if not pp.exists()]
        if absent:
            raise SystemExit(f"Thiếu {absent}. Chạy build_qrels.py (python -m data.annotation.benchmark_labeling.build_qrels) "
                             "sau khi mọi lô và phân xử đã khóa.")
        qrels = {v: load_qrels(pp) for v, pp in QRELS_PATHS.items()}
        print(f"Qrels: {len(qrels['graded'])} truy vấn (graded), {sum(len(d) for d in qrels['graded'].values())} cặp")

        # Load 6 run files
        runs = {}
        missing_runs = []
        for sys in SYSTEMS:
            run_path = RUNS_DIR / f"{sys}.run"
            if not run_path.exists():
                print(f"  ⚠️  Thiếu: {run_path}")
                missing_runs.append(sys)
                continue
            runs[sys] = load_run(run_path)
            print(f"  {sys}: {sum(len(v) for v in runs[sys].values())} dòng")

        if missing_runs:
            raise SystemExit(f"Thiếu file run của {missing_runs}: dừng, không tính bảng thiếu hệ thống.")
        lacking = {_s: sorted(set(qrels['graded']) - set(_run)) for _s, _run in runs.items()}
        lacking = {_s: q for _s, q in lacking.items() if q}
        if lacking:   # truy vấn thiếu trong run sẽ bị tính điểm 0 một cách âm thầm → dừng thay vì ra bảng sai
            for _s, q in lacking.items():
                print(f"  ❌ {_s}: {len(q)} truy vấn có trong qrels nhưng KHÔNG có trong run: {q[:5]}")
            raise SystemExit("Run thiếu truy vấn: chạy lại V7/V8 đủ 200 truy vấn (không phải --sample5), rồi chạy lại V11.")

        # Load queries_meta
        queries_meta = {}
        with open(QUERIES_PATH, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            missing_cols = {"query_id", "category"} - cols
            if "n_attrs" not in cols and "attrs_in_query" not in cols:
                missing_cols |= {"n_attrs (hoặc attrs_in_query)"}
            if missing_cols:   # thiếu thì bảng theo nhóm sai âm thầm → dừng
                raise SystemExit(f"{QUERIES_PATH} thiếu cột {sorted(missing_cols)}: bảng theo nhóm sẽ sai.")
            for row in reader:
                if "n_attrs" in cols and str(row.get("n_attrs", "")).strip():
                    n = str(row["n_attrs"]).strip()
                else:   # đếm thuộc tính "loại=giá trị" trong attrs_in_query, như audit_translation_loss.parse_attrs
                    n = str(sum(1 for part in (row.get("attrs_in_query") or "").split(";") if "=" in part))
                queries_meta[row["query_id"].strip()] = {
                    # nhóm "3+" = ba thuộc tính trở lên
                    "n_attrs":  "3+" if n.isdigit() and int(n) >= 3 or n == "3+" else n,
                    "category": row.get("category", "").strip(),
                }
        no_meta = sorted(set(qrels['graded']) - set(queries_meta))
        if no_meta:
            raise SystemExit(f"{len(no_meta)} truy vấn có trong qrels nhưng không có trong {QUERIES_PATH.name}: {no_meta[:5]}")

    # ── Tính chỉ số ───────────────────────────────────────────────────
    print("\nTính chỉ số...")
    per_query_rows, summary_rows, group_rows = compute_all_metrics(runs, qrels, queries_meta)

    # ── So sánh có cặp ────────────────────────────────────────────────
    print("\nSo sánh có cặp:")
    # ViMFR vs baseline tốt nhất trong sáu baseline (theo NDCG@10); dual_encoder so riêng ở dưới
    best_baseline = max(
        [s for s in summary_rows if s["system"] not in NON_BASELINE],
        key=lambda x: float(x["ndcg_10"])
    )["system"]
    mean_diff, ci = paired_comparison(per_query_rows, "vimfr", best_baseline)
    sig = "✅ có ý nghĩa" if ci[0] > 0 else "❌ không có ý nghĩa"
    print(f"  ViMFR vs {best_baseline}: Δ={mean_diff:.4f} CI=[{ci[0]:.4f},{ci[1]:.4f}] {sig}")

    mean_diff2, ci2 = paired_comparison(per_query_rows, "vimfr", "dual_encoder")
    sig2 = "✅ có ý nghĩa" if ci2[0] > 0 else "❌ không có ý nghĩa"
    print(f"  ViMFR vs dual_encoder: Δ={mean_diff2:.4f} CI=[{ci2[0]:.4f},{ci2[1]:.4f}] {sig2}")

    # ── Lưu kết quả ──────────────────────────────────────────────────
    # metrics_per_query.csv
    pq_fields = PQ_FIELDS
    with open(OUT_DIR/"metrics_per_query.csv","w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=pq_fields)
        w.writeheader(); w.writerows(per_query_rows)

    # metrics_summary.csv
    sm_fields = ["system", "ndcg_10", "ndcg_10_ci",
                 "recall_5_strict", "recall_10_strict", "recall_10_strict_ci", "mrr_strict",
                 "recall_5_broad", "recall_10_broad", "recall_10_broad_ci", "mrr_broad",
                 "judged_10", "n_queries"]
    with open(OUT_DIR/"metrics_summary.csv","w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=sm_fields)
        w.writeheader(); w.writerows(summary_rows)

    # metrics_by_group.csv
    gr_fields = ["system", "group_key", "group_val", "ndcg_10", "recall_10_strict", "recall_10_broad", "judged_10", "n_queries"]
    with open(OUT_DIR/"metrics_by_group.csv","w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=gr_fields)
        w.writeheader(); w.writerows(group_rows)

    # worst30.csv: 30 truy vấn có NDCG@10 thấp nhất của ViMFR
    vimfr_rows = [r for r in per_query_rows if r["system"] == "vimfr" and r["ndcg_10"] != ""]
    worst30    = sorted(vimfr_rows, key=lambda x: float(x["ndcg_10"]))[:30]
    with open(OUT_DIR/"worst30.csv","w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=pq_fields)
        w.writeheader(); w.writerows(worst30)

    print("\n=== Tóm tắt kết quả ===")
    print(f"{'System':<18} {'NDCG@10':>8} | {'R@5':>6} {'R@10':>6} {'MRR':>6} (chặt) | {'R@5':>6} {'R@10':>6} {'MRR':>6} (rộng) | {'judged@10':>9}")
    print("-" * 100)
    for r in summary_rows:
        print(f"{r['system']:<18} {r['ndcg_10']:>8} | {r['recall_5_strict']:>6} {r['recall_10_strict']:>6} {r['mrr_strict']:>6}         | "
              f"{r['recall_5_broad']:>6} {r['recall_10_broad']:>6} {r['mrr_broad']:>6}         | {r['judged_10']:>9}")
    print("Lưu ý: judged@10 thấp = nhiều sản phẩm top-10 chưa có nhãn (bị tính là 0); đưa cạnh bảng điểm khi báo cáo.")
    print(f"\nĐã lưu kết quả vào {OUT_DIR}/")
    print("V11 hoàn thành!")

if __name__ == "__main__":
    main()