"""
plot_system_comparison.py — Cột nhóm so sánh 8 hệ thống theo Recall@5, Recall@10, NDCG@10, MRR (Hình 4.2, Bảng 4.7).

Đầu vào: results/benchmark/metrics_summary.csv (V11; Recall/MRR theo hằng VARIANT). Thêm --ci để vẽ CI 95% cho Recall@10 và NDCG@10
    (chỉ hai chỉ số này có cột CI dạng "[lo, hi]").
Đầu ra: results/report/figures/fig_system_comparison.png (hoặc --output).

Chạy từ thư mục gốc: python evaluation/figures/plot_system_comparison.py [--ci]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "benchmark" / "metrics_summary.csv"
DEFAULT_OUTPUT = ROOT / "results" / "report" / "figures" / "fig_system_comparison.png"

# (khóa csv, nhãn, màu, hatch): cùng thứ tự và màu với hình theo số thuộc tính và Bảng 4.7.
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
VARIANT = "broad"   # "strict" nếu báo cáo dùng Recall/MRR bản chặt (nhãn = 2)
VARIANT_LABEL = {"broad": "nhãn ≥ 1", "strict": "nhãn = 2"}[VARIANT]
# (khóa csv, nhãn, cột CI hoặc None)
METRICS = [
    (f"recall_5_{VARIANT}", "Recall@5", None),
    (f"recall_10_{VARIANT}", "Recall@10", f"recall_10_{VARIANT}_ci"),
    ("ndcg_10", "NDCG@10", "ndcg_10_ci"),
    (f"mrr_{VARIANT}", "MRR@10", None),
]


def load_metrics(path: Path, need_ci: bool) -> dict[str, dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"system", *(key for key, _, _ in METRICS)}
        if need_ci:
            required |= {ci for _, _, ci in METRICS if ci}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Thiếu cột {', '.join(sorted(missing))} trong {path}")
        data: dict[str, dict[str, object]] = {}
        for row in reader:
            entry: dict[str, object] = {key: float(row[key]) for key, _, _ in METRICS}
            if need_ci:
                for _, _, ci in METRICS:
                    if ci:
                        entry[ci] = tuple(json.loads(row[ci]))  # "[lo, hi]"
            data[row["system"]] = entry
    absent = [key for key, *_ in SYSTEMS if key not in data]
    if absent:
        raise ValueError(f"Không tìm thấy hệ thống trong bảng: {', '.join(absent)}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ Hình 4.2 từ bảng metric benchmark")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="CSV metrics_summary.csv (mặc định: results/benchmark/metrics_summary.csv)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Ảnh đầu ra PNG (mặc định: results/report/figures/fig_system_comparison.png)")
    parser.add_argument("--ci", action="store_true",
                        help="Vẽ khoảng tin cậy 95%% cho Recall@10 và NDCG@10")
    parser.add_argument("--with-caption", action="store_true",
                        help="Chèn caption vào ảnh (mặc định tắt vì Word/LaTeX tự đánh số)")
    args = parser.parse_args()
    data = load_metrics(args.input, args.ci)

    fig, ax = plt.subplots(figsize=(13, 6.6), constrained_layout=True)
    x = np.arange(len(METRICS))
    width = 0.1
    tops: list[float] = []
    for i, (key, label, color, hatch) in enumerate(SYSTEMS):
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        values = [data[key][metric] for metric, _, _ in METRICS]
        ax.bar(x + offset, values, width, label=label, color=color, hatch=hatch,
               edgecolor="white", linewidth=0.5)
        for j, (metric, _, ci_col) in enumerate(METRICS):
            top = values[j]
            if args.ci and ci_col:
                lo, hi = data[key][ci_col]
                ax.errorbar(x[j] + offset, values[j], yerr=[[values[j] - lo], [hi - values[j]]],
                            fmt="none", ecolor="#111827", elinewidth=0.8, capsize=1.8, zorder=4)
                top = hi
            tops.append(top)
            ax.text(x[j] + offset, top + 0.008, f"{values[j]:.2f}", rotation=90,
                    ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Điểm số")
    ax.set_ylim(0, max(tops) * 1.2)
    ax.set_xticks(x, [label for _, label, _ in METRICS])
    ax.set_title(f"So sánh các phương pháp truy hồi trên tập kiểm thử (Recall/MRR: {VARIANT_LABEL})", pad=44)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    if args.with_caption:
        fig.text(0.5, -0.025,
                 "Hình 4.2 So sánh các phương pháp theo Recall@5, Recall@10, NDCG@10 và MRR "
                 "(Nguồn: nhóm thực hiện)",
                 ha="center", va="top", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {args.output}")
    print("Highest system by metric:")
    labels = {key: label for key, label, *_ in SYSTEMS}
    for metric, label, _ in METRICS:
        best_key, best_value = max(
            ((key, data[key][metric]) for key, *_ in SYSTEMS), key=lambda item: item[1]
        )
        print(f"  {label}: {labels[best_key]} ({best_value:.4f})")


if __name__ == "__main__":
    main()