"""Build Table 4.8 from V11 grouped and overall benchmark summaries.

Inputs:
  results/benchmark/metrics_by_group.csv
  results/benchmark/metrics_summary.csv

Chạy từ thư mục gốc: python evaluation/tables/build_table_4_8.py

Outputs (by default):
  results/benchmark/table_4_8.csv  (numeric values use decimal points)
  results/benchmark/table_4_8.md   (Vietnamese table, decimal commas)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GROUPS = ROOT / "results" / "benchmark" / "metrics_by_group.csv"
DEFAULT_OVERALL = ROOT / "results" / "benchmark" / "metrics_summary.csv"
DEFAULT_CSV_OUT = ROOT / "results" / "benchmark" / "table_4_8.csv"
DEFAULT_MD_OUT = ROOT / "results" / "benchmark" / "table_4_8.md"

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
GROUPS = ("1", "2", "3+")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def fmt_vi(value: str) -> str:
    return f"{float(value):.4f}".replace(".", ",")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo Bảng 4.8 từ kết quả V11")
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS,
                        help="metrics_by_group.csv")
    parser.add_argument("--overall", type=Path, default=DEFAULT_OVERALL,
                        help="metrics_summary.csv")
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    grouped_rows = read_csv(args.groups)
    overall_rows = read_csv(args.overall)

    grouped: dict[tuple[str, str], dict[str, str]] = {}
    for row in grouped_rows:
        if row.get("group_key") == "n_attrs":
            key = (row["system"], row["group_val"])
            if key in grouped:
                raise ValueError(f"Trùng nhóm {key} trong {args.groups}")
            grouped[key] = row
    overall = {row["system"]: row for row in overall_rows}

    output_rows = []
    for system, display in SYSTEMS:
        missing_groups = [g for g in GROUPS if (system, g) not in grouped]
        if missing_groups:
            raise ValueError(f"Thiếu nhóm {missing_groups} của {system} trong {args.groups}")
        if system not in overall:
            raise ValueError(f"Thiếu hệ thống {system} trong {args.overall}")

        group_counts = [int(grouped[(system, g)]["n_queries"]) for g in GROUPS]
        if sum(group_counts) != 200:
            raise ValueError(f"Số truy vấn của {system} là {group_counts}, tổng không bằng 200")
        if int(overall[system]["n_queries"]) != 200:
            raise ValueError(f"metrics_summary báo n_queries != 200 cho {system}")

        output_rows.append({
            "system": system,
            "system_name": display,
            "ndcg_n1": f"{float(grouped[(system, '1')]['ndcg_10']):.4f}",
            "ndcg_n2": f"{float(grouped[(system, '2')]['ndcg_10']):.4f}",
            "ndcg_n3plus": f"{float(grouped[(system, '3+')]['ndcg_10']):.4f}",
            "ndcg_overall": f"{float(overall[system]['ndcg_10']):.4f}",
        })

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    md_lines = [
        "**Bảng 4.8. NDCG@10 của các hệ thống phân tầng theo số thuộc tính trong truy vấn**",
        "",
        "| Hệ thống | 1 thuộc tính (n = 1) | 2 thuộc tính (n = 2) | ≥ 3 thuộc tính (n ≥ 3) | Toàn tập (200) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in output_rows:
        md_lines.append(
            f"| {row['system_name']} | {fmt_vi(row['ndcg_n1'])} "
            f"| {fmt_vi(row['ndcg_n2'])} "
            f"| {fmt_vi(row['ndcg_n3plus'])} "
            f"| {fmt_vi(row['ndcg_overall'])} |"
        )
    md_lines += ["", "Nguồn: nhóm thực hiện, tổng hợp từ `metrics_by_group.csv` và `metrics_summary.csv`."]
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"CSV: {args.csv_out}")
    print(f"Markdown: {args.md_out}")


if __name__ == "__main__":
    main()