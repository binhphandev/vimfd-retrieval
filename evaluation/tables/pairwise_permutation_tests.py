"""
pairwise_permutation_tests.py — Kiểm định hoán vị có cặp, hai phía, cho sáu so sánh của Bảng 4.12.

Đầu vào: results/benchmark/metrics_per_query.csv (V11; cột system, query_id, recall_10_<biến thể>, ndcg_10, mrr_<biến thể>, n_attrs).
Đầu ra: results/report/tables/pairwise_permutation_tests.csv và bảng tóm tắt in ra màn hình.

Mỗi lần hoán vị lật dấu độc lập từng chênh lệch có cặp theo truy vấn; p-value dùng hiệu chỉnh Monte Carlo cộng một.
Ngưỡng ý nghĩa hiệu chỉnh Bonferroni theo số so sánh trong COMPARISONS.

Chạy từ thư mục gốc: python evaluation/tables/pairwise_permutation_tests.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "benchmark" / "metrics_per_query.csv"
DEFAULT_OUTPUT = ROOT / "results" / "report" / "tables" / "pairwise_permutation_tests.csv"
N_PERMUTATIONS = 100_000
SEED = 42

VARIANT = "broad"   # "strict" nếu báo cáo dùng Recall/MRR bản chặt (nhãn = 2)

COMPARISONS = [
    ("vimfr", "bm25", f"recall_10_{VARIANT}", "ViMFR so với BM25", "Recall@10", None),
    ("vimfr", "bm25", "ndcg_10", "ViMFR so với BM25", "NDCG@10", None),
    ("vimfr", "bm25", f"mrr_{VARIANT}", "ViMFR so với BM25", "MRR@10", None),
    ("vimfr", "dual_encoder", "ndcg_10", "ViMFR so với bộ mã hóa kép", "NDCG@10", None),
    ("dual_encoder", "clip_vi2en", "ndcg_10", "Bộ mã hóa kép so với CLIP gốc + dịch máy", "NDCG@10", None),
    ("vimfr", "bm25", "ndcg_10", "ViMFR so với BM25 (n ≥ 3 thuộc tính)", "NDCG@10", "3+"),
]
ALPHA = 0.05
ALPHA_ADJ = ALPHA / len(COMPARISONS)   # Bonferroni: chia theo số so sánh thực tế, không viết cứng


def permutation_test(differences: np.ndarray, rng: np.random.Generator) -> tuple[float, int]:
    observed = abs(float(differences.mean()))
    extreme = 0
    remaining = N_PERMUTATIONS
    # Chia khối để giới hạn bộ nhớ: 200 truy vấn x 100k lần lật dấu.
    while remaining:
        size = min(remaining, 5_000)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(differences)))
        permuted = np.abs((signs * differences).mean(axis=1))
        extreme += int(np.count_nonzero(permuted >= observed - 1e-15))
        remaining -= size
    p_value = (extreme + 1) / (N_PERMUTATIONS + 1)
    return p_value, extreme


def main() -> None:
    parser = argparse.ArgumentParser(description="Tính kiểm định hoán vị có cặp cho Bảng 4.12")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        raw = list(csv.DictReader(stream))
    by_system = {
        system: {row["query_id"]: row for row in raw if row["system"] == system}
        for system in {c[0] for c in COMPARISONS} | {c[1] for c in COMPARISONS}
    }
    rng = np.random.default_rng(SEED)
    output_rows = []

    for system_a, system_b, metric, pair_label, metric_label, subgroup in COMPARISONS:
        common = sorted(set(by_system[system_a]) & set(by_system[system_b]))
        if subgroup is not None:
            common = [qid for qid in common
                      if by_system[system_a][qid].get("n_attrs", "") == subgroup]
        differences = np.array([
            float(by_system[system_a][qid][metric]) - float(by_system[system_b][qid][metric])
            for qid in common
            if by_system[system_a][qid].get(metric, "") != ""
            and by_system[system_b][qid].get(metric, "") != ""
        ], dtype=float)
        if differences.size == 0:
            raise SystemExit(f"Không có truy vấn hợp lệ cho {pair_label} / {metric_label}")
        p_value, extreme = permutation_test(differences, rng)
        output_rows.append({
            "comparison": pair_label,
            "metric": metric_label,
            "n_queries": len(differences),
            "delta_mean_A_minus_B": f"{differences.mean():.6f}",
            "extreme_permutations": extreme,
            "permutations": N_PERMUTATIONS,
            "p_two_sided": f"{p_value:.6f}",
            "alpha_bonferroni": f"{ALPHA_ADJ:.6f}",
            "significant": "Có" if p_value < ALPHA_ADJ else "Không",
            "method": "paired sign-flip, two-sided, Monte Carlo plus-one",
            "seed": SEED,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Permutation tests: {N_PERMUTATIONS} per comparison; seed={SEED}; alpha'={ALPHA}/{len(COMPARISONS)}={ALPHA_ADJ:.6f}")
    for row in output_rows:
        print(f"{row['comparison'].encode('ascii', errors='backslashreplace').decode()} | "
              f"{row['metric']} | n={row['n_queries']} | "
              f"delta={row['delta_mean_A_minus_B']} | extreme={row['extreme_permutations']} | "
              f"p={row['p_two_sided']} | sig={row['significant']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()