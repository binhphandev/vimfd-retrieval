"""Tiki-specific cleaning on top of common.py.

Extra steps (applied in this order, before clean_dataset):
  1. Strip Tiki's tax/shipping notice glued to every description end.
  2. Drop 'Đang cập nhật' placeholder names.
  3. Drop non-fashion items by type slug (đồ lót, đồ bơi, đồ ngủ, bộ trang phục).
  4. Drop blatant off-topic products by name keyword (tools, appliances, cosmetics…)
     using a strict allowlist-override to avoid dropping real clothing with similar words.
  5. Drop children's clothing by name keyword.

Decisions deferred to clean_dataset (common.py):
  - Unisex / couple products: kept (in_scope allows them).
  - Phụ kiện in clothing types (thắt lưng in do-lot-nam, nón len in ao-ni-ao-len-nam):
    category remapping in norm_category handles this.
  - Duplicate-near names (same shop, same price): grouped by text_group + sibling-name key
    in build_splits.py so they never straddle splits.
"""
import re

import common as C

# 1. Tiki tax/shipping notice — glued to description end, not catchable at sentence level
NOTICE = re.compile(r"Giá sản phẩm trên Tiki.*$", re.S)

# 3. Type slugs that are definitively not everyday men's fashion
_DROP_TYPES = {
    "do-boi-do-di-bien-nam",# đồ bơi / đi biển
    "bo-trang-phuc-nam",    # bộ trang phục (chủ yếu áo bà ba, đồng phục, biểu diễn)
}

# 4. Off-topic keywords in product name — hardware, appliances, beauty tools, food, raw fabric
# Allowlist overrides: a few real clothing items whose names contain these substrings.
_OFF_NAME = re.compile(
    r"\b(?:"
    r"đèn xe|mỏ hàn|máy khoan|máy nước nóng|quạt mini|bộ sạc|ắc quy"
    r"|móng tay giả|đũa gỗ|sâm ngọc linh|cúc áo nhựa"
    r"|vải cuộn|vải tr\b|vải bamboo"
    r")\b",
    re.I,
)

# 5. Children's clothing — explicit age/weight markers or child-specific words in name
_CHILD_NAME = re.compile(
    r"\b(?:bé trai|bé gái|trẻ em|cho bé|đồ bé|em bé"
    r"|học sinh|30[-–]40\s*kg|size\s*(?:2|4|6|8|10|12)\b"
    r")\b",
    re.I,
)


def _preprocess(d):
    """Per-row transforms applied before clean_dataset."""
    return dict(
        d,
        source="tiki",
        description=NOTICE.sub("", d.get("description") or ""),
    )


def _early_drop(rows):
    """Drops that are cheaper to do before clean_dataset (saves image inspection time)."""
    n0 = len(rows)

    # 2. Placeholder name
    rows = [r for r in rows if r.get("name", "").strip() != "Đang cập nhật"]
    print(f"tiki placeholder name: -{n0 - len(rows)}")
    n0 = len(rows)

    # 3. Off-topic type slugs
    rows = [r for r in rows if r.get("type") not in _DROP_TYPES]
    print(f"tiki drop by type slug: -{n0 - len(rows)}")
    n0 = len(rows)

    # 4. Off-topic by name keyword (hardware / appliances / raw fabric / cosmetics)
    rows = [r for r in rows if not _OFF_NAME.search(r.get("name") or "")]
    print(f"tiki drop by off-topic name: -{n0 - len(rows)}")
    n0 = len(rows)

    # 5. Children's clothing
    rows = [r for r in rows if not _CHILD_NAME.search(r.get("name") or "")]
    print(f"tiki drop children: -{n0 - len(rows)}")

    return rows


def main():
    a = C.parse_args("data/raw/tiki_products.jsonl")
    data = [_preprocess(d) for d in C.load_jsonl(a.src)]
    data = _early_drop(data)
    rows = C.clean_dataset(data, lambda r: "tiki", a.root, a.check_files, a.min_side)
    C.save_dataset(rows, a, "tiki")


if __name__ == "__main__":
    main()