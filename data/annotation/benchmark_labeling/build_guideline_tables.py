"""
Dựng bảng màu và kiểm bảng phân cấp loại cho hướng dẫn gán nhãn (không chạy lại V3)

Đầu vào : data/annotation/pseudo_queries/extract_product_attributes.py  (đọc bằng ast; KHÔNG import vì file đó chạy cả pipeline V3)
          data/annotation/benchmark/guideline/type_hierarchy.csv         (soạn tay: loai, parent, alias_of, ghi_chu)
Đầu ra  : data/annotation/benchmark/guideline/color_table.csv            (color_norm, family, raw_variants)
          in cảnh báo; thoát mã 1 nếu type_hierarchy thiếu loại của TYPE_MAP/REFINE_RULES, cha không tồn tại hoặc có vòng lặp
Chạy    : python -m data.annotation.benchmark_labeling.build_guideline_tables [--src đường_dẫn.py]
"""

import argparse
import ast
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V3_SRC = ROOT / "data/annotation/pseudo_queries/extract_product_attributes.py"
GUIDE = ROOT / "data/annotation/benchmark/guideline"
HIER_CSV = GUIDE / "type_hierarchy.csv"
COLOR_CSV = GUIDE / "color_table.csv"

# Họ màu: cùng họ nhưng khác màu chuẩn -> X (near_color); khác họ -> M. Điểm khởi đầu, chốt ở vòng thử.
COLOR_FAMILY = {
    "đen": "đen", "trắng": "trắng-kem-be", "kem": "trắng-kem-be", "be": "trắng-kem-be",
    "xám": "xám-bạc", "bạc": "xám-bạc",
    "xanh navy": "xanh dương", "xanh dương": "xanh dương",
    "xanh lá": "xanh lá", "xanh rêu": "xanh lá",
    "nâu": "nâu-kaki", "kaki": "nâu-kaki",
    "đỏ": "đỏ", "đỏ đô": "đỏ", "vàng": "vàng-cam", "cam": "vàng-cam",
    "hồng": "hồng", "tím": "tím",
}


def literal_assign(tree, name):
    # Lấy giá trị literal của một biến cấp module mà không thực thi file V3.
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"Không thấy biến {name} trong {V3_SRC.name}")


def check_hierarchy(rows, required):
    errs = []
    parent = {r["loai"]: r["parent"] for r in rows}
    if len(parent) != len(rows):
        errs.append("type_hierarchy.csv có loại lặp")
    for r in rows:
        if r["parent"] and r["parent"] not in parent:
            errs.append(f"cha không tồn tại: {r['loai']} -> {r['parent']}")
        if r["alias_of"] and r["alias_of"] not in parent:
            errs.append(f"alias_of không tồn tại: {r['loai']} -> {r['alias_of']}")
    for loai in parent:
        seen, cur = set(), loai
        while cur:
            if cur in seen:
                errs.append(f"vòng lặp tại {loai}")
                break
            seen.add(cur)
            cur = parent.get(cur, "")
    missing = sorted(required - set(parent))
    if missing:
        errs.append(f"thiếu loại của TYPE_MAP/REFINE_RULES: {missing}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=V3_SRC)
    a = ap.parse_args()

    tree = ast.parse(a.src.read_text(encoding="utf-8"))
    type_map = literal_assign(tree, "TYPE_MAP")
    refine = literal_assign(tree, "REFINE_RULES")
    groups = literal_assign(tree, "_COLOR_GROUPS")

    required = set(type_map.values()) | {v for rules in refine.values() for _, v in rules}
    with open(HIER_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    errs = check_hierarchy(rows, required)

    no_family = sorted(set(groups) - set(COLOR_FAMILY))
    if no_family:
        errs.append(f"màu chuẩn chưa có họ màu: {no_family}")
    if errs:
        print(f"{len(errs)} LỖI:")
        for e in errs:
            print("  ", e)
        sys.exit(1)

    with open(COLOR_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["color_norm", "family", "raw_variants"])
        for norm, raws in groups.items():
            w.writerow([norm, COLOR_FAMILY[norm], "; ".join(raws)])
    print(f"type_hierarchy: {len(rows)} loại, phủ đủ {len(required)} loại của TYPE_MAP/REFINE_RULES")
    print(f"Đã lưu {COLOR_CSV.name}: {len(groups)} màu chuẩn, {len(set(COLOR_FAMILY.values()))} họ màu")


if __name__ == "__main__":
    main()
