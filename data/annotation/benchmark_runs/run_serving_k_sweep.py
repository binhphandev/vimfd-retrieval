"""Measure ranking quality and latency for serving-engine reranker K values.

Uses the held-out test gallery because the checked qrels only cover judged
products from that gallery. The production API uses the full gallery, so
latency can differ; do not infer quality from this run if qrels coverage is
incomplete.

Run from the repository root:
    python -m data.annotation.benchmark_runs.run_serving_k_sweep
    python -m data.annotation.benchmark_runs.run_serving_k_sweep --limit 10 --warmup 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = ROOT / "data" / "annotation" / "benchmark"
TEST_INDEX_DIR = ROOT / "index" / "experiments" / "test"
DEFAULT_QUERIES = BENCH_DIR / "queries_200_checked.csv"
DEFAULT_QRELS = BENCH_DIR / "qrels_graded.txt"
DEFAULT_KS = (10, 20, 30, 50)


def read_queries(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "query_id" not in rows[0] or "query_text" not in rows[0]:
        raise ValueError(f"{path} must contain query_id and query_text columns")
    return [
        {"query_id": row["query_id"].strip(), "query_text": row["query_text"]}
        for row in rows
    ]


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) >= 4:
            qrels[fields[0]][fields[2]] = int(fields[3])
    return qrels


def parse_ks(value: str) -> list[int]:
    try:
        ks = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("K values must be comma-separated integers") from exc
    if not ks or any(k < 1 or k > 200 for k in ks) or len(set(ks)) != len(ks):
        raise argparse.ArgumentTypeError("K values must be unique integers from 1 to 200")
    return ks


def query_metrics(ranked_ids: list[str], labels: dict[str, int]) -> dict[str, float | None]:
    top = ranked_ids[:10]
    judged = sum(pid in labels for pid in top) / len(top) if top else 0.0
    relevant_total = sum(label >= 1 for label in labels.values())
    if relevant_total == 0:
        return {"ndcg_at_10": None, "recall_at_10": None, "mrr_at_10": None, "judged_at_10": judged}

    gains = [2 ** labels.get(pid, 0) - 1 for pid in top]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sorted(labels.values(), reverse=True)[:10]
    idcg = sum((2 ** label - 1) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    relevant_hits = [rank for rank, pid in enumerate(top, start=1) if labels.get(pid, 0) >= 1]
    return {
        "ndcg_at_10": dcg / idcg if idcg else None,
        "recall_at_10": sum(labels.get(pid, 0) >= 1 for pid in top) / relevant_total,
        "mrr_at_10": 1 / relevant_hits[0] if relevant_hits else 0.0,
        "judged_at_10": judged,
    }


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", type=parse_ks, default=list(DEFAULT_KS), help="K values, e.g. 10,20,30,50")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--limit", type=int, default=None, help="Limit query count for a smoke run")
    parser.add_argument("--warmup", type=int, default=5, help="Exclude this many initial queries per K from latency")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "serving_k_sweep.csv")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.warmup < 0 or (args.limit is not None and args.warmup >= args.limit):
        parser.error("--warmup must be non-negative and smaller than the measured query count")

    queries = read_queries(args.queries)
    if args.limit is not None:
        queries = queries[:args.limit]
    qrels = read_qrels(args.qrels)
    missing_qrels = [row["query_id"] for row in queries if row["query_id"] not in qrels]
    if missing_qrels:
        raise ValueError(f"Missing qrels for {len(missing_qrels)} queries, e.g. {missing_qrels[:3]}")

    required = ("product_image.index", "id_mapping_image.json", "ckpt_fingerprint.json")
    missing = [name for name in required if not (TEST_INDEX_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Test gallery index is missing {missing}; build it with "
            "`python -m data.annotation.benchmark_runs.run_vimfr --rebuild-index`"
        )

    import config as cfg
    from src.serving.catalog import ckpt_fingerprint

    with (TEST_INDEX_DIR / "ckpt_fingerprint.json").open(encoding="utf-8") as stream:
        index_fingerprint = json.load(stream)
    if not index_fingerprint.get("sha256", "").startswith(ckpt_fingerprint(cfg.CHECKPOINT_BEST)):
        raise RuntimeError("Test index was built from a different checkpoint; rebuild the test index first")

    mapping_path = TEST_INDEX_DIR / "id_mapping_image.json"
    with mapping_path.open(encoding="utf-8") as stream:
        mapping = json.load(stream)
    if isinstance(mapping, list):
        mapping = {str(index): product_id for index, product_id in enumerate(mapping)}
    if not isinstance(mapping, dict):
        raise ValueError(f"{mapping_path} must contain a list or object mapping FAISS rows to product IDs")

    cfg.FAISS_IMAGE_INDEX_FILE = str(TEST_INDEX_DIR / "product_image.index")
    from src.serving.engine import SearchEngine

    with tempfile.TemporaryDirectory(prefix="serving-k-sweep-") as temp_dir:
        serving_mapping_path = Path(temp_dir) / "id_mapping_image.json"
        with serving_mapping_path.open("w", encoding="utf-8") as stream:
            json.dump(mapping, stream, ensure_ascii=False)
        cfg.FAISS_IMAGE_MAPPING_FILE = str(serving_mapping_path)
        engine = SearchEngine()
    if engine.reranker is None:
        raise RuntimeError("CE_ENABLED must be True to measure reranked results")

    device = str(engine.dev)
    if device == "cuda":
        import torch

        device = f"cuda:{torch.cuda.get_device_name(0)}"
    print(f"device={device}; gallery=test ({len(engine.pids)} products); queries={len(queries)}")

    summary: list[dict] = []
    details: list[dict] = []
    for k in args.ks:
        engine.rerank_k = k
        engine._ce_cache.clear()
        latencies: list[float] = []
        ndcgs: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        judged: list[float] = []
        reranked_queries = 0

        for index, query in enumerate(queries):
            result = engine.search(
                text=query["query_text"],
                sort="rel",
                page=1,
                page_size=10,
                rerank=True,
            )
            if not result["reranked"] or result["rerank_k"] != k:
                raise RuntimeError(
                    f"{query['query_id']} was not reranked with K={k}: "
                    f"rerank_k={result['rerank_k']}"
                )
            reranked_queries += 1
            ranked_ids = [str(item["id"]) for item in result["items"]]
            metrics = query_metrics(ranked_ids, qrels.get(query["query_id"], {}))
            judged.append(metrics["judged_at_10"])
            if metrics["ndcg_at_10"] is not None:
                ndcgs.append(metrics["ndcg_at_10"])
                recalls.append(metrics["recall_at_10"])
                mrrs.append(metrics["mrr_at_10"])
            if index >= args.warmup:
                latencies.append(float(result["took_ms"]))
            details.append({
                "K1": k,
                "query_id": query["query_id"],
                "engine_ms": result["took_ms"],
                "rerank_k": result["rerank_k"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "recall_at_10": metrics["recall_at_10"],
                "mrr_at_10": metrics["mrr_at_10"],
                "judged_at_10": metrics["judged_at_10"],
            })

        row = {
            "device": device,
            "gallery": "test",
            "K1": k,
            "NDCG@10": f"{statistics.mean(ndcgs):.4f}" if ndcgs else "",
            "Recall@10": f"{statistics.mean(recalls):.4f}" if recalls else "",
            "MRR@10": f"{statistics.mean(mrrs):.4f}" if mrrs else "",
            "judged@10": f"{statistics.mean(judged):.4f}" if judged else "",
            "latency_median_ms": f"{statistics.median(latencies):.1f}" if latencies else "",
            "latency_P95_ms": f"{percentile(latencies, 0.95):.1f}" if latencies else "",
            "n_queries": len(ndcgs),
            "n_queries_total": len(queries),
            "n_reranked": reranked_queries,
        }
        summary.append(row)
        print(
            f"K={k}: NDCG@10={row['NDCG@10']}, Recall@10={row['Recall@10']}, "
            f"MRR@10={row['MRR@10']}, judged@10={row['judged@10']}, "
            f"median={row['latency_median_ms']} ms, P95={row['latency_P95_ms']} ms"
        )

    write_rows(args.output, summary)
    details_path = args.output.with_name(f"{args.output.stem}_per_query.csv")
    write_rows(details_path, details)
    if any(float(row["judged@10"]) < 1.0 for row in summary):
        print("WARNING: judged@10 < 1; interpret qrels-based quality with pool-coverage caution.")
    print(f"Summary: {args.output}")
    print(f"Per-query results: {details_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
