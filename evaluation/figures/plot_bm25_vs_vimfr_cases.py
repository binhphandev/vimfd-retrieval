"""
plot_bm25_vs_vimfr_cases.py — Top-5 của BM25 và ViMFR cho một truy vấn ViMFR thành công và một truy vấn thất bại (Hình 4.4).

Đầu vào: results/runs/{bm25,vimfr}.run, data/annotation/benchmark/qrels_graded.txt,
    data/annotation/benchmark/queries_200_checked.csv (nếu có, không thì queries_200.csv),
    data/splits/test.jsonl và ảnh đại diện trong data/processed/images/.
Đầu ra: results/report/figures/fig_bm25_vs_vimfr_cases.png (hoặc --output).

Chọn truy vấn theo NDCG@10 của từng truy vấn trên qrels_graded (mọi sản phẩm top-10 đã có nhãn, judged@10 = 1,0).
  Thành công: ViMFR hơn BM25 nhiều nhất (chênh NDCG@10 lớn nhất).
  Thất bại : BM25 hơn ViMFR nhiều nhất.
Mặc định lấy truy vấn có chênh lệch lớn nhất; đổi bằng --success-query / --failure-query.
Viền ảnh: đỏ nhãn 0, cam nhãn 1, xanh nhãn 2 (xám chỉ khi sản phẩm không có trong qrels; không xảy ra với bộ nhãn hiện hành).

Chạy từ thư mục gốc: python evaluation/figures/plot_bm25_vs_vimfr_cases.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "report" / "figures" / "fig_bm25_vs_vimfr_cases.png"
RUNS = {"BM25": ROOT / "results" / "runs" / "bm25.run",
        "ViMFR": ROOT / "results" / "runs" / "vimfr.run"}
BENCH_DIR = ROOT / "data" / "annotation" / "benchmark"


def default_queries() -> Path:
    """Cùng quy tắc với labeling_utils.queries_path() của V11: queries_200_checked.csv nếu có."""
    checked = BENCH_DIR / "queries_200_checked.csv"
    return checked if checked.exists() else BENCH_DIR / "queries_200.csv"


DEFAULT_QUERIES = default_queries()
QUERIES = DEFAULT_QUERIES
TEST_FILE = ROOT / "data" / "splits" / "test.jsonl"   # các run chỉ gồm sản phẩm test
IMAGE_DIR = ROOT / "data" / "processed" / "images"
QRELS = BENCH_DIR / "qrels_graded.txt"
LABEL_COLOR = {0: "#dc2626", 1: "#f59e0b", 2: "#15803d", None: "#94a3b8"}
LABEL_TEXT = {0: "nhãn 0", 1: "nhãn 1", 2: "nhãn 2", None: "chưa có nhãn"}


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        f = line.split()
        if len(f) >= 4:
            qrels.setdefault(f[0], {})[f[2]] = int(f[3])
    return qrels


def ndcg10(ranked: list[str], rel: dict[str, int]) -> float:
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def load_run(path: Path) -> dict[str, list[str]]:
    run: dict[str, list[tuple[int, str]]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        run.setdefault(f[0], []).append((int(f[3]), f[2]))
    return {qid: [doc for _, doc in sorted(items)] for qid, items in run.items()}


def primary_image_path(product: dict) -> Path | None:
    """Ảnh đại diện theo quy tắc dataset.py: is_featured, nếu không có thì position nhỏ nhất."""
    images = [im for im in product.get("images") or [] if isinstance(im, dict) and im.get("local_path")]
    if not images:
        return None
    primary = next((im for im in images if im.get("is_featured")), None) or min(
        images, key=lambda im: im["position"] if isinstance(im.get("position"), (int, float)) else float("inf"))
    rel = Path(primary["local_path"])
    if rel.parts and rel.parts[0] == "images":   # local_path có tiền tố images/, IMAGE_DIR đã chứa sẵn
        rel = Path(*rel.parts[1:])
    return IMAGE_DIR / rel


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo Hình 4.4 so sánh top-5 BM25 và ViMFR")
    parser.add_argument("--success-query", help="Truy vấn ViMFR thành công (mặc định tự chọn)")
    parser.add_argument("--failure-query", help="Truy vấn ViMFR thất bại (mặc định tự chọn)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    query_map = {r["query_id"]: r for r in csv.DictReader(QUERIES.open(encoding="utf-8-sig", newline=""))}
    runs = {name: load_run(path) for name, path in RUNS.items()}

    with TEST_FILE.open(encoding="utf-8-sig") as stream:
        products = {item["id"]: item for item in map(json.loads, filter(str.strip, stream))}

    qrels = load_qrels(QRELS)
    diff = {q: ndcg10(runs["ViMFR"].get(q, []), qrels.get(q, {})) - ndcg10(runs["BM25"].get(q, []), qrels.get(q, {}))
            for q in sorted(query_map)}
    rules = {"THÀNH CÔNG": sorted(diff, key=lambda q: -diff[q]),
             "THẤT BẠI": sorted(diff, key=lambda q: diff[q])}
    examples = []
    for label, chosen in (("THÀNH CÔNG", args.success_query), ("THẤT BẠI", args.failure_query)):
        ordered = rules[label]
        print(f"{label}: 5 truy vấn chênh lệch lớn nhất: " + ", ".join(f"{q} ({diff[q]:+.3f})" for q in ordered[:5]))
        chosen = chosen or ordered[0]
        examples.append((label, chosen))

    fig, axes = plt.subplots(2, 10, figsize=(19, 7.3), squeeze=False)
    for row, (example_label, qid) in enumerate(examples):
        qtext = query_map[qid]["query_text"]
        fig.text(0.01, 0.965 - row * 0.49,
                 f"{example_label} · {qid}: {qtext}", fontsize=12, weight="bold", va="top")
        for system_index, system in enumerate(("BM25", "ViMFR")):
            ids = runs[system].get(qid, [])[:5]
            for rank in range(5):
                ax = axes[row, system_index * 5 + rank]
                ax.axis("off")
                if rank == 0:
                    ax.set_title(system, fontsize=10, weight="bold", pad=8)
                if rank >= len(ids):
                    ax.text(0.5, 0.5, "Không có kết quả", ha="center", va="center")
                    continue
                pid = ids[rank]
                lab = qrels.get(qid, {}).get(pid)
                product = products.get(pid)
                image_path = primary_image_path(product) if product else None
                if image_path and image_path.exists():
                    with Image.open(image_path) as im:
                        thumb = ImageOps.contain(im.convert("RGB"), (240, 240))
                        ax.imshow(thumb)
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_edgecolor(LABEL_COLOR[lab])
                        spine.set_linewidth(3)
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    ax.text(0.5, 0.5, "Thiếu ảnh", ha="center", va="center")
                ax.text(0.5, -0.04, f"Hạng {rank + 1} · {LABEL_TEXT[lab]}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=9,
                        color=LABEL_COLOR[lab], weight="bold")
                ax.text(0.5, -0.15, pid, transform=ax.transAxes, ha="center", va="top",
                        fontsize=7, color="#475569", wrap=True)

    fig.suptitle("So sánh 5 kết quả đầu của BM25 và ViMFR", y=1.01, fontsize=15)
    fig.text(0.5, -0.02,
             "Viền và nhãn theo qrels_graded (đỏ: nhãn 0, cam: nhãn 1, xanh: nhãn 2).\n"
             "Hình 4.4 Minh họa một truy vấn thành công và một truy vấn thất bại của ViMFR so với BM25 "
             "(Nguồn: nhóm thực hiện)",
             ha="center", va="top", fontsize=9)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.87, bottom=0.14,
                        hspace=0.68, wspace=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {args.output}")
    print(f"Success example: {examples[0][1]}")
    print(f"Failure example: {examples[1][1]}")


if __name__ == "__main__":
    main()