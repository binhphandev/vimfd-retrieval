"""
condensed_list_metrics.py — NDCG@10 và Recall@10 trên danh sách rút gọn (Bảng 4.13, kiểm tra pool bias).

Đầu vào: results/runs/*.run của 8 hệ thống (V7, V8), data/annotation/benchmark/qrels_graded.txt (build_qrels.py) và
    results/benchmark/metrics_summary.csv (V11, tùy chọn: để ghép NDCG@10/judged@10 gốc vào cùng bảng).
Đầu ra: results/report/tables/condensed_list_metrics.csv.

Sản phẩm chưa được gán nhãn bị loại khỏi run (giữ nguyên thứ tự hạng), rồi chấm trên 10 sản phẩm đã gán nhãn đầu tiên.
Mẫu số của Recall và danh sách lý tưởng của NDCG dùng mọi mục liên quan trong qrels của truy vấn, đúng quy ước compute_benchmark_metrics.py (biến thể broad: nhãn >= 1).

Chạy từ thư mục gốc: python evaluation/tables/condensed_list_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "results" / "runs"
DEFAULT_QRELS = ROOT / "data" / "annotation" / "benchmark" / "qrels_graded.txt"
DEFAULT_SUMMARY = ROOT / "results" / "benchmark" / "metrics_summary.csv"
JUDGED_KEYS = ("judged_10", "judged@10", "judged_at_10")   # tên cột judged@10 có thể khác nhau giữa các bản V11
DEFAULT_OUTPUT = ROOT / "results" / "report" / "tables" / "condensed_list_metrics.csv"
SYSTEMS = [
    ("tfidf", "TF-IDF"),
    ("bm25", "BM25"),
    ("clip_vi2en", "CLIP gốc + dịch máy"),
    ("bienc_text", "Bi-encoder văn bản"),
    ("fashionclip_vi2en", "FashionCLIP + dịch máy"),
    ("viclip_ot", "ViCLIP-OT"),
    ("dual_encoder", "Bộ mã hóa kép"),
    ("vimfr", "ViMFR"),
]


def load_run(path: Path) -> dict[str, list[str]]:
    rows: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            f = line.split()
            if len(f) >= 4:
                rows[f[0]].append((int(f[3]), f[2]))
    return {qid: [pid for _, pid in sorted(items)] for qid, items in rows.items()}


def load_original_metrics(path: Path) -> dict[str, dict[str, str]]:
    """{system: dòng metrics_summary.csv} để ghép chỉ số gốc (chưa rút gọn); rỗng nếu thiếu file."""
    if not path.exists():
        print(f"Note: không có {path}, hai cột *_original sẽ để trống.")
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {row["system"]: row for row in csv.DictReader(stream)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tính chỉ số condensed-list cho Bảng 4.13")
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY,
                        help="metrics_summary.csv để ghép NDCG@10/judged@10 gốc")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with args.qrels.open(encoding="utf-8-sig") as stream:
        for line in stream:
            f = line.split()
            if len(f) >= 4:
                qrels[f[0]][f[2]] = int(f[3])

    original = load_original_metrics(args.summary)
    output = []
    for system, display in SYSTEMS:
        run_path = args.run_dir / f"{system}.run"
        run = load_run(run_path)
        query_ndcg = []
        query_recall = []
        short_lists = 0
        for qid, labels in qrels.items():
            relevant_total = sum(label >= 1 for label in labels.values())
            if relevant_total == 0:
                continue
            judged_ranked = [pid for pid in run.get(qid, []) if pid in labels][:10]
            if len(judged_ranked) < 10:
                short_lists += 1
            gains = [2 ** labels[pid] - 1 for pid in judged_ranked]
            dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
            ideal = sorted(labels.values(), reverse=True)[:10]
            idcg = sum((2 ** grade - 1) / math.log2(rank + 2)
                       for rank, grade in enumerate(ideal))
            if idcg:
                query_ndcg.append(dcg / idcg)
            hits = sum(labels[pid] >= 1 for pid in judged_ranked)
            query_recall.append(hits / relevant_total)

        orig = original.get(system, {})
        output.append({
            "system": system,
            "display_name": display,
            "j_at_10_original": next((orig[k] for k in JUDGED_KEYS if orig.get(k)), ""),
            "ndcg_10_original": orig.get("ndcg_10", ""),
            "ndcg_10_condensed": f"{sum(query_ndcg) / len(query_ndcg):.4f}",
            "recall_10_condensed": f"{sum(query_recall) / len(query_recall):.4f}",
            "n_queries": len(query_recall),
            "queries_with_fewer_than_10_judged_in_run": short_lists,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    for row in output:
        print(f"{row['system']}: NDCG10-cond={row['ndcg_10_condensed']}, "
              f"Recall10-cond={row['recall_10_condensed']}, n={row['n_queries']}, "
              f"short_lists={row['queries_with_fewer_than_10_judged_in_run']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()