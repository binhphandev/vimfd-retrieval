"""
plot_ndcg_by_num_attrs.py — NDCG@10 theo số thuộc tính trong truy vấn (Hình 4.3, Bảng 4.8).

Đầu vào: results/benchmark/table_4_8.csv (do evaluation/tables/build_table_4_8.py tạo; cột system, ndcg_n1, ndcg_n2, ndcg_n3plus, ndcg_overall) và, nếu có,
    results/benchmark/metrics_summary.csv để đối chiếu cột ndcg_overall với ndcg_10.
Đầu ra: results/report/figures/fig_ndcg_by_num_attrs.png (hoặc --output).

Chạy từ thư mục gốc: python evaluation/figures/plot_ndcg_by_num_attrs.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "benchmark" / "table_4_8.csv"
DEFAULT_METRICS = ROOT / "results" / "benchmark" / "metrics_summary.csv"
DEFAULT_OUTPUT = ROOT / "results" / "report" / "figures" / "fig_ndcg_by_num_attrs.png"

# (khóa csv, nhãn, màu, hatch): cùng thứ tự và màu với hình so sánh hệ thống và Bảng 4.8.
SYSTEMS = [
    ("tfidf", "TF-IDF", "#64748b", ""),
    ("bm25", "BM25", "#2563eb", ""),
    ("clip_vi2en", "CLIP gốc + dịch máy", "#f59e0b", ""),
    ("bienc_text", "Bi-encoder văn bản", "#0ea5e9", ""),
    ("fashionclip_vi2en", "FashionCLIP + dịch máy", "#a855f7", ""),
    ("viclip_ot", "ViCLIP-OT", "#9ca3af", "//"),
    ("dual_encoder", "Bộ mã hóa kép", "#ef4444", "\\\\"),
    ("vimfr", "ViMFR", "#16a34a", ""),
]
GROUP_COLS = ["ndcg_n1", "ndcg_n2", "ndcg_n3plus"]
GROUP_LABELS = ["n = 1", "n = 2", "n ≥ 3"]


def load_table(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"system", *GROUP_COLS, "ndcg_overall"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Thiếu cột {', '.join(sorted(missing))} trong {path}")
        data = {
            row["system"]: {col: float(row[col]) for col in (*GROUP_COLS, "ndcg_overall")}
            for row in reader
        }
    absent = [key for key, *_ in SYSTEMS if key not in data]
    if absent:
        raise ValueError(f"Không tìm thấy hệ thống trong bảng: {', '.join(absent)}")
    return data


def cross_check(data: dict[str, dict[str, float]], metrics_path: Path) -> None:
    """Cảnh báo nếu cột overall của Bảng 4.8 lệch ndcg_10 trong metrics_summary.csv."""
    if not metrics_path.exists():
        print(f"Note: {metrics_path} không tồn tại, bỏ qua bước đối chiếu.")
        return
    with metrics_path.open("r", newline="", encoding="utf-8-sig") as stream:
        ref = {row["system"]: float(row["ndcg_10"]) for row in csv.DictReader(stream)}
    bad = [
        f"{key}: bảng 4.8={data[key]['ndcg_overall']:.4f} vs metrics={ref[key]:.4f}"
        for key, *_ in SYSTEMS
        if key in ref and abs(data[key]["ndcg_overall"] - ref[key]) > 5e-4
    ]
    print("Cross-check với metrics_summary.csv: " + ("OK" if not bad else "LỆCH"))
    for line in bad:
        print("  " + line)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Vẽ Hình 4.3 theo số thuộc tính truy vấn")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="CSV Bảng 4.8 (mặc định: results/benchmark/table_4_8.csv)")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS,
                        help="metrics_summary.csv để đối chiếu cột toàn tập")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Đường dẫn PNG đầu ra (mặc định: results/report/figures/fig_ndcg_by_num_attrs.png)")
    parser.add_argument("--with-caption", action="store_true",
                        help="Chèn caption vào ảnh (mặc định tắt vì Word/LaTeX tự đánh số)")
    args = parser.parse_args()

    data = load_table(args.input)
    cross_check(data, args.metrics)

    fig, ax = plt.subplots(figsize=(12, 6.4), constrained_layout=True)
    x = np.arange(len(GROUP_COLS))
    width = 0.1
    top = max(data[key][col] for key, *_ in SYSTEMS for col in GROUP_COLS)
    for i, (key, label, color, hatch) in enumerate(SYSTEMS):
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        values = [data[key][col] for col in GROUP_COLS]
        bars = ax.bar(x + offset, values, width, label=label, color=color, hatch=hatch,
                      edgecolor="white", linewidth=0.5)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values],
                     padding=2, fontsize=7, rotation=90)

    ax.set_xticks(x, GROUP_LABELS)
    ax.set_xlabel("Số thuộc tính xuất hiện trong truy vấn")
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0, top * 1.2)
    ax.set_title("NDCG@10 của các hệ thống theo số thuộc tính trong truy vấn", pad=44)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    if args.with_caption:
        fig.text(0.5, -0.025,
                 "Hình 4.3 Biến thiên NDCG@10 của các hệ thống theo số thuộc tính trong truy vấn "
                 "(Nguồn: nhóm thực hiện)",
                 ha="center", va="top", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {args.output}")

    labels = {key: label for key, label, *_ in SYSTEMS}
    print("Highest system by group:")
    for col, group in zip(GROUP_COLS, GROUP_LABELS):
        best_key = max((key for key, *_ in SYSTEMS), key=lambda k: data[k][col])
        print(f"  {group}: {labels[best_key]} ({data[best_key][col]:.4f})")


if __name__ == "__main__":
    main()