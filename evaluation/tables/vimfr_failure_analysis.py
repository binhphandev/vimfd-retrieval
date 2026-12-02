"""
vimfr_failure_analysis.py — Phân tích các truy vấn ViMFR có Recall@10 = 0 (Bảng 4.10).

Đầu vào: results/benchmark/metrics_per_query.csv (V11), results/runs/{dual_encoder,vimfr}.run (V8),
    data/annotation/benchmark/{qrels_graded.txt, queries_200_checked.csv (nếu có, không thì queries_200.csv)}.
Đầu ra: results/report/tables/vimfr_failure_analysis.csv (một dòng/truy vấn lỗi; cột manual_cause để điền tay)
    và các số tổng hợp in ra màn hình.

Script chỉ đo độ phủ ứng viên và độ phủ qrels; không suy ra được nguyên nhân ngữ nghĩa (lệch đồng nghĩa,
thiếu mô tả sản phẩm...), phần đó phải đọc tay từ file xuất ra.

Chạy từ thư mục gốc: python evaluation/tables/vimfr_failure_analysis.py
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = ROOT / "results" / "benchmark" / "metrics_per_query.csv"
DEFAULT_DUAL_RUN = ROOT / "results" / "runs" / "dual_encoder.run"
DEFAULT_VIMFR_RUN = ROOT / "results" / "runs" / "vimfr.run"
BENCH_DIR = ROOT / "data" / "annotation" / "benchmark"
DEFAULT_QRELS = BENCH_DIR / "qrels_graded.txt"   # graded 0/1/2; broad = nhãn>=1, strict = nhãn==2


def default_queries() -> Path:
    """Cùng quy tắc với labeling_utils.queries_path() của V11: queries_200_checked.csv nếu có."""
    checked = BENCH_DIR / "queries_200_checked.csv"
    return checked if checked.exists() else BENCH_DIR / "queries_200.csv"


DEFAULT_QUERIES = default_queries()
RECALL_COL = "recall_10_broad"   # "recall_10_strict" nếu báo cáo dùng bản chặt
DEFAULT_OUTPUT = ROOT / "results" / "report" / "tables" / "vimfr_failure_analysis.csv"


def read_run(path: Path) -> dict[str, list[str]]:
    by_query: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.split()
            if len(fields) < 4:
                continue
            qid, _q0, docid, rank = fields[:4]
            by_query[qid].append((int(rank), docid))
    return {
        qid: [docid for _, docid in sorted(items)]
        for qid, items in by_query.items()
    }


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) >= 4:
                qid, _zero, docid, grade = fields[:4]
                labels[qid][docid] = int(grade)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân tích truy vấn ViMFR Recall@10 = 0")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--dual-run", type=Path, default=DEFAULT_DUAL_RUN)
    parser.add_argument("--vimfr-run", type=Path, default=DEFAULT_VIMFR_RUN)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with args.metrics.open(newline="", encoding="utf-8-sig") as stream:
        metric_rows = list(csv.DictReader(stream))
    failures = {
        row["query_id"]: row for row in metric_rows
        if row["system"] == "vimfr" and row[RECALL_COL] != "" and float(row[RECALL_COL]) == 0.0
    }
    dual = read_run(args.dual_run)
    vimfr = read_run(args.vimfr_run)
    qrels = read_qrels(args.qrels)
    with args.queries.open(newline="", encoding="utf-8-sig") as stream:
        query_rows = {row["query_id"]: row for row in csv.DictReader(stream)}

    output_rows = []
    first_stage_miss = 0
    rerank_loss = 0
    any_unjudged_top10 = 0
    top10_unjudged_total = 0
    top10_judged_total = 0

    for qid, metric in failures.items():
        known_relevant50 = [
            doc for doc in dual.get(qid, [])[:50]
            if qrels.get(qid, {}).get(doc, 0) >= 1
        ]
        vimfr_top10 = vimfr.get(qid, [])[:10]
        relevant_in_vimfr10 = [
            doc for doc in vimfr_top10 if qrels.get(qid, {}).get(doc, 0) >= 1
        ]
        unjudged = [doc for doc in vimfr_top10 if doc not in qrels.get(qid, {})]
        judged = len(vimfr_top10) - len(unjudged)

        if known_relevant50:
            bucket = "Có nhãn liên quan trong dual top-50, nhưng không vào ViMFR top-10"
            rerank_loss += 1
        else:
            bucket = "Không thấy nhãn liên quan trong dual top-50 (chưa đủ kết luận không có sản phẩm đúng)"
            first_stage_miss += 1
        if unjudged:
            any_unjudged_top10 += 1
        top10_unjudged_total += len(unjudged)
        top10_judged_total += judged

        query = query_rows.get(qid, {})
        output_rows.append({
            "query_id": qid,
            "query_text": query.get("query_text", ""),
            "category": metric.get("category") or query.get("category", ""),
            "n_attrs": metric.get("n_attrs", ""),
            "preliminary_bucket": bucket,
            "dual_top50_qrel_relevant_count": len(known_relevant50),
            "dual_top50_qrel_relevant_ids": ";".join(known_relevant50),
            "vimfr_top10_qrel_relevant_count": len(relevant_in_vimfr10),
            "vimfr_top10_unjudged_count": len(unjudged),
            "vimfr_top10_unjudged_ids": ";".join(unjudged),
            "vimfr_judged_at10": metric.get("judged_10", ""),
            "vimfr_top10_ids": ";".join(vimfr_top10),
            "dual_top50_ids": ";".join(dual.get(qid, [])[:50]),
            "manual_cause": "",
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(output_rows[0]) if output_rows else ["query_id"]
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"ViMFR Recall@10 = 0: {len(failures)} / {len({r['query_id'] for r in metric_rows if r['system'] == 'vimfr'})} queries")
    print(f"No relevant qrel item in dual top-50: {first_stage_miss}")
    print(f"Relevant qrel item in dual top-50 but not in ViMFR top-10: {rerank_loss}")
    print(f"Failures with at least one unjudged item in ViMFR top-10: {any_unjudged_top10}")
    print(f"Unjudged ViMFR top-10 items: {top10_unjudged_total}; judged: {top10_judged_total}")
    print(f"Manual review details: {args.output}")
    print("Note: top-50 counts use current qrels; absence from qrels does not prove irrelevance.")


if __name__ == "__main__":
    main()