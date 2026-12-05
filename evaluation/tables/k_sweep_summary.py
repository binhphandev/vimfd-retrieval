"""
k_sweep_summary.py — Tóm tắt chất lượng và độ trễ từ các lượt chạy V8 --top-k (Bảng 4.14, khảo sát K1).

Đầu vào: --root chứa k_10/, k_20/, k_30/, k_50/ (mỗi thư mục có runs/vimfr.run và logs/latency.csv do
    run_vimfr.py ghi), data/annotation/benchmark/{qrels_graded.txt, queries_200_checked.csv (nếu có, không thì queries_200.csv)}.
Đầu ra: <root>/k_sweep_summary.csv (hoặc --output): mỗi K một dòng, gồm Recall@10, NDCG@10, MRR@10, độ trễ trung vị/P95.

Quy ước chấm (theo V11): Recall@10 dùng nhãn >= 1 làm liên quan, mẫu số là toàn bộ mục liên quan trong qrels;
NDCG@10 có gain = 2^nhãn - 1; MRR@10. Truy vấn không có mục liên quan nào bị bỏ qua.
Tập truy vấn lấy từ queries_200.csv, không lấy từ qrels. Bỏ WARMUP_N truy vấn đầu khi tính độ trễ.

Chạy từ thư mục gốc:
    python evaluation/tables/k_sweep_summary.py --root results/v8_k_sweep/gpu_t4 --device gpu_t4
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WARMUP_N = 5
BENCH_DIR = ROOT / "data" / "annotation" / "benchmark"
DEFAULT_QRELS = BENCH_DIR / "qrels_graded.txt"   # graded 0/1/2; broad = nhãn>=1, strict = nhãn==2


def default_queries() -> Path:
    """Cùng quy tắc với labeling_utils.queries_path() của V11: queries_200_checked.csv nếu có."""
    checked = BENCH_DIR / "queries_200_checked.csv"
    return checked if checked.exists() else BENCH_DIR / "queries_200.csv"


DEFAULT_QUERIES = default_queries()


def read_qrels(path):
    qrels = defaultdict(dict)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        f = line.split()
        if len(f) >= 4:
            qrels[f[0]][f[2]] = int(f[3])
    return qrels


def read_run(path):
    rows = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        f = line.split()
        if len(f) >= 4:
            rows[f[0]].append((int(f[3]), f[2]))
    return {qid: [pid for _, pid in sorted(items)] for qid, items in rows.items()}


def read_query_ids(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [row["query_id"].strip() for row in csv.DictReader(stream)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="Thư mục chứa k_10/, k_20/, k_30/, k_50/")
    ap.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    ap.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    ap.add_argument("--device", default="", help="Nhãn thiết bị ghi vào cột device (vd gpu_t4, cpu)")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    qrels = read_qrels(args.qrels)
    query_ids = read_query_ids(args.queries)
    n_all = len(query_ids)
    output_rows = []
    for k in (10, 20, 30, 50):
        folder = args.root / f"k_{k}"
        run = read_run(folder / "runs" / "vimfr.run")

        # Run phải đủ mọi truy vấn của queries_200.csv, mỗi truy vấn đúng K ứng viên.
        missing = [q for q in query_ids if q not in run]
        assert not missing, f"K={k}: run thiếu {len(missing)} truy vấn, vd {missing[:3]}"
        bad = [q for q in query_ids if len(run[q]) != k]
        assert not bad, f"K={k}: {len(bad)} truy vấn không có đúng {k} ứng viên, vd {bad[:3]}"

        ndcgs, recalls, mrrs = [], [], []
        for qid in query_ids:
            labels = qrels.get(qid, {})
            r_total = sum(label >= 1 for label in labels.values())
            if r_total == 0:
                continue
            ranked = run[qid][:10]
            gains = [2 ** labels.get(pid, 0) - 1 for pid in ranked]
            dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
            ideal = sorted(labels.values(), reverse=True)[:10]
            idcg = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
            ndcgs.append(dcg / idcg if idcg else 0.0)
            recalls.append(sum(labels.get(pid, 0) >= 1 for pid in ranked) / r_total)
            first = next((i + 1 for i, pid in enumerate(ranked) if labels.get(pid, 0) >= 1), None)
            mrrs.append(1 / first if first else 0.0)

        latency_path = folder / "logs" / "latency.csv"
        with latency_path.open(newline="", encoding="utf-8-sig") as stream:
            totals = sorted(float(row["total_ms"]) for row in csv.DictReader(stream))
        assert len(totals) == n_all - WARMUP_N, \
            f"K={k}: {len(totals)} mẫu latency, mong đợi {n_all - WARMUP_N}"
        median = totals[len(totals) // 2]
        p95 = totals[min(int(len(totals) * 0.95), len(totals) - 1)]
        output_rows.append({
            "device": args.device,
            "K1": k,
            "Recall@10": f"{sum(recalls) / len(recalls):.4f}",
            "NDCG@10": f"{sum(ndcgs) / len(ndcgs):.4f}",
            "MRR@10": f"{sum(mrrs) / len(mrrs):.4f}",
            "latency_median_ms": f"{median:.1f}",
            "latency_P95_ms": f"{p95:.1f}",
            "latency_median_s": f"{median / 1000:.3f}",
            "latency_P95_s": f"{p95 / 1000:.3f}",
            "n_queries": len(recalls),
            "n_queries_total": n_all,
            "n_latency_samples": len(totals),
        })

    out = args.output or args.root / "k_sweep_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    for row in output_rows:
        print("K={K1}: R10={Recall@10}, NDCG10={NDCG@10}, MRR10={MRR@10}, "
              "median={latency_median_ms} ms, P95={latency_P95_ms} ms, "
              "n={n_queries}/{n_queries_total}".format(**row))
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
