"""Lazada-specific cleaning on top of common.py.

Extra steps (applied before clean_dataset, in order):
  1. Skip crawl-failed rows (TargetClosedError duplicates: no name, or name == error string).
  2. Strip system SKU tokens ('SKU123_VNAMZ-456') glued into descriptions.
  3. Normalise local_path: strip leading 'data/raw/' prefix so paths match the
     convention used by local/tiki ('images/lazada/...').
  4. Drop cosplay / anime / Halloween items by name keyword.
  5. Drop children's clothing by name keyword.
  6. Drop blatant off-topic accessories by name keyword (tools, phone cases, etc.).
  7. Drop female-only items by name keyword (complementing common.in_scope which also runs).
  8. Normalise colours: remove pure-numeric codes ('893', '891') and '…' placeholders.
     Colour normalisation EN→VI happens later in common._norm_color / build_text.
  9. (after clean_dataset) Products with no colour keep only their first image.

Decisions deferred to clean_dataset (common.py):
  - Unisex / couple products (19%): kept — in_scope allows them.
  - Near-duplicate names (same shop, same price): grouped by text_group + sibling-name key
    in build_splits.py so they never straddle splits.
  - in_stock field: ignored (all False/None — meaningless).
  - Colour-image count mismatch: products WITH colours are kept as-is; products WITHOUT
    colours are trimmed to the first image (step 9).

Run AFTER images are downloaded (local_path must be set for every row).
"""
import re

import common as C

# 2. Lazada system SKU token in descriptions
_SKU_DESC = re.compile(r"SKU\d+_VNAMZ-\d+")

# 3. local_path prefix to strip (crawl stored full path from project root)
_LP_PREFIX = re.compile(r"^data/raw/")

# 4. Cosplay / anime / Halloween
_COSPLAY = re.compile(
    r"\b(?:cosplay|anime|halloween|hóa trang|nhân vật|mô hình|figure"
    r"|godzilla|naruto|one piece|dragon ball|attack on titan)\b",
    re.I,
)

# 5. Children / school
_CHILD = re.compile(
    r"\b(?:bé trai|bé gái|trẻ em|cho bé|đồ bé|em bé|học sinh"
    r"|30[-–]40\s*kg|size\s*(?:2|4|6|8|10|12)\b"
    r"|ba lô học sinh|cặp sách)\b",
    re.I,
)

# 6. Off-topic accessories / hardware (applies to all categories, most hits in phụ kiện)
_OFF_ACC = re.compile(
    r"\b(?:"
    r"ốp lưng|bàn phím|bộ dụng cụ|đục lỗ|máy khoan|bình hoa|kẹp bill"
    r"|túi đựng kẹo|bao đựng|bộ sạc|ắc quy|mô hình"
    r")\b",
    re.I,
)

# 7. Female-only items not caught by common._WOMEN_ITEM
# (đai váy, dây chuyền eo, nơ váy mis-categorised as thắt lưng)
_FEMALE_ACC = re.compile(
    r"\b(?:đai váy|dây chuyền eo|nơ váy|corset nữ|thắt lưng nữ|belt nữ)\b",
    re.I,
)

# 8. Colour values to discard: pure numeric codes or ellipsis placeholder
_COLOR_BAD = re.compile(r"^\d+$|^\s*…\s*$")


def _norm_local_path(lp):
    """Strip 'data/raw/' prefix if present → 'images/lazada/...'"""
    if not lp:
        return lp
    return _LP_PREFIX.sub("", lp.replace("\\", "/"))


def _clean_images_lp(images):
    """Normalise local_path on every image entry in-place (returns new list)."""
    out = []
    for im in images or []:
        im = dict(im, local_path=_norm_local_path(im.get("local_path") or ""))
        out.append(im)
    return out


def _clean_colors(colors):
    """Remove numeric-code and '…' colour values; keep the rest for common._norm_color."""
    if not colors:
        return colors
    kept = [c for c in colors if c and not _COLOR_BAD.match(str(c))]
    return kept or []


def _preprocess(d):
    """Per-row transforms applied before clean_dataset."""
    return dict(
        d,
        source="lazada",
        description=_SKU_DESC.sub(" ", d.get("description") or ""),
        images=_clean_images_lp(d.get("images")),
        colors=_clean_colors(d.get("colors")),
    )


def _early_drop(rows, n_raw):
    """Drops that are cheaper / more explicit to do before clean_dataset."""
    n0 = len(rows)
    print(f"lazada: {n_raw - n0} crawl-failed rows skipped (no name / TargetClosedError)")

    # 4. Cosplay / anime / Halloween
    rows = [r for r in rows if not _COSPLAY.search(r.get("name") or "")]
    print(f"lazada drop cosplay/anime: -{n0 - len(rows)}")
    n0 = len(rows)

    # 5. Children's clothing
    rows = [r for r in rows if not _CHILD.search(r.get("name") or "")]
    print(f"lazada drop children: -{n0 - len(rows)}")
    n0 = len(rows)

    # 6. Off-topic accessories
    rows = [r for r in rows if not _OFF_ACC.search(r.get("name") or "")]
    print(f"lazada drop off-topic accessories: -{n0 - len(rows)}")
    n0 = len(rows)

    # 7. Female-only accessories mis-categorised as thắt lưng
    rows = [r for r in rows if not _FEMALE_ACC.search(r.get("name") or "")]
    print(f"lazada drop female-only accessories: -{n0 - len(rows)}")

    return rows


def _keep_first_image_if_no_color(rows):
    """Sản phẩm không có màu chỉ giữ ảnh đầu tiên (position nhỏ nhất)."""
    n_rows = n_imgs = 0
    for r in rows:
        if not r.get("colors") and len(r["images"]) > 1:
            first = min(r["images"], key=lambda im: im.get("position") or 0)
            n_imgs += len(r["images"]) - 1
            r["images"] = [first]
            n_rows += 1
    print(f"lazada no-color: {n_rows} products trimmed to first image (-{n_imgs} images)")
    return rows


def main():
    a = C.parse_args("data/raw/lazada_products.jsonl")
    raw = C.load_jsonl(a.src)
    # Step 1: skip crawl-failed rows; steps 2–3: description + images normalisation
    data = [_preprocess(d) for d in raw if d.get("name")]
    data = _early_drop(data, len(raw))
    rows = C.clean_dataset(data, lambda r: "lazada", a.root, a.check_files, a.min_side)
    # Step 9: colors rỗng (sau cả bước điền màu từ tên trong clean_dataset) -> chỉ giữ ảnh đầu tiên.
    # Làm TRƯỚC save_dataset để ảnh dư không bao giờ được export ra images/lazada/.
    rows = _keep_first_image_if_no_color(rows)
    C.save_dataset(rows, a, "lazada")


if __name__ == "__main__":
    main()