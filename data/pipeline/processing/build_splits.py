"""Merge local/tiki/lazada clean JSONL files and split into train/val/test.

Input : data/processed/{source}_clean.jsonl   (output of the per-source scripts using common.py)
Output: data/splits/{train,val,test}.jsonl  +  data/splits/split.json

Grouping (union-find) so that no near-duplicate text straddles two splits:
  - text_group      : identical model-input text
  - (source, shop, name_no_sku) : "sibling" products from the same shop whose names differ
                                   only by SKU code (D3); SKU stripped here for keying only,
                                   not stored back.
  - image URL       : same URL seen in several products (cross-source dedup)
  - image pHash     : near-identical image content (Hamming distance <= --phash-dist, default 4)
                      across products. Uses images[].phash saved by common.export_images (hash of the
                      exported 224x224 file); only images lacking the key are hashed here (cached).
  - "hub" images (same URL / same pHash in >= --hub-min-products products: banners, size charts,
    shared model shots) are NOT used for grouping, so they cannot chain unrelated products together.

Stratified split 80/10/10 by (source, category): groups assigned greedily, largest first,
to the split furthest below its target. Groups larger than --max-group-frac of the data ("mega
groups") go straight to train: with all counts at 0 the greedy tie is random, which is how one huge
group used to land in val and skew it. Every other split keeps roughly the mix of the whole data.
"""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm
from common import _inspect   # cùng hàm pHash với lúc làm sạch dữ liệu (cần numpy >= 2.0 cho bitwise_count)

REQUIRED = ("id", "source", "category", "text_seg", "text_group", "images")

# P5: giày vẫn có thể còn lọt; "Khác" drop ở per-source script nên không còn ở đây,
# nhưng giữ map phòng thủ.
CATEGORY_MAP = {"giày": "phụ kiện"}

# Regex bỏ SKU chỉ để tạo khoá nhóm anh em (D3); không lưu lại vào dữ liệu.
_SKU_KEY = re.compile(r"\b(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,}\b")


def _name_no_sku(name):
    """Tên sau khi bỏ token SKU-like, dùng làm khoá union-find cho nhóm anh em."""
    return re.sub(r"\s+", " ", _SKU_KEY.sub("", (name or ""))).strip().casefold()


# ---------------------------------------------------------------- Union-Find
class UnionFind:
    def __init__(self):
        self._p = {}

    def find(self, x):
        """Iterative find with path compression (avoids RecursionError on large chains)."""
        self._p.setdefault(x, x)
        root = x
        while self._p[root] != root:
            root = self._p[root]
        while self._p[x] != root:
            self._p[x], x = root, self._p[x]
        return root

    def union(self, a, b):
        self._p[self.find(a)] = self.find(b)


def attach_phash(rows, image_root, cache_path):
    """Dùng images[].phash do common.export_images lưu; chỉ tính (có cache) cho ảnh thiếu key 'phash'."""
    cache = {}
    if Path(cache_path).exists():
        cache = json.load(open(cache_path, encoding="utf8"))
    n_new = 0
    for r in tqdm(rows, desc="pHash"):
        for img in r["images"]:
            if "phash" in img:          # kể cả None (ảnh phẳng) -> không tính lại
                continue
            lp = img["local_path"].replace("\\", "/")
            if lp not in cache:
                cache[lp] = _inspect(Path(image_root) / lp, 1)
                n_new += 1
            img["phash"] = cache[lp]
    if n_new:
        with open(cache_path, "w", encoding="utf8") as f:
            json.dump(cache, f)
    print(f"  [pHash] {n_new:,} ảnh phải tính lại (còn lại dùng phash đã lưu trong jsonl)")


def find_hubs(rows, min_products):
    """URL ảnh / pHash xuất hiện ở >= min_products sản phẩm khác nhau (banner, bảng size, ảnh dùng chung)."""
    by_url, by_ph = defaultdict(set), defaultdict(set)
    for ri, r in enumerate(rows):
        for img in r["images"]:
            if img.get("url"):
                by_url[img["url"]].add(ri)
            if img.get("phash"):
                by_ph[img["phash"]].add(ri)
    hub_url = {k for k, v in by_url.items() if len(v) >= min_products}
    hub_ph = {k for k, v in by_ph.items() if len(v) >= min_products}
    print(f"  [hub] {len(hub_url):,} URL ảnh và {len(hub_ph):,} pHash xuất hiện ở >= {min_products} sản phẩm: "
          "bỏ khỏi việc gom nhóm")
    return hub_url, hub_ph


def drop_hub_images(rows, min_products):
    """Gỡ ảnh hub (URL/pHash có ở >= min_products sản phẩm: banner, ảnh giữ chỗ, bảng size) khỏi sản phẩm.

    Ảnh hub không thể gom nhóm được (sẽ nối cả trăm sản phẩm không liên quan) mà để lại thì làm rò rỉ
    URL giữa các split và tạo positive sai, nên gỡ hẳn. Sản phẩm chỉ còn ảnh hub thì bị loại.
    """
    hub_url, hub_ph = find_hubs(rows, min_products)
    if not hub_url and not hub_ph:
        return rows
    cnt = Counter()
    for r in rows:
        for im in r["images"]:
            if im.get("url") in hub_url:
                cnt[("url", im["url"])] += 1
            if im.get("phash") in hub_ph:
                cnt[("phash", im["phash"])] += 1
    for (kind, key), n in cnt.most_common(10):
        print(f"    hub {kind} x{n}: {str(key)[:110]}")
    kept, n_img, n_rows = [], 0, 0
    for r in rows:
        keep = [im for im in r["images"] if im.get("url") not in hub_url and im.get("phash") not in hub_ph]
        n_img += len(r["images"]) - len(keep)
        if not keep:
            n_rows += 1
            continue
        for pos, im in enumerate(keep, 1):
            im["position"] = pos
        r["images"] = keep
        kept.append(r)
    print(f"  [hub] gỡ {n_img:,} ảnh hub; loại {n_rows:,} sản phẩm chỉ còn ảnh hub")
    return kept


def union_near_phash(uf, rows, max_dist, hub_ph=frozenset(), block=512):
    """Gộp các sản phẩm có ảnh cách nhau <= max_dist bit (khoảng cách Hamming của pHash 64-bit)."""
    owners, hashes = [], []
    for ri, r in enumerate(rows):
        for img in r["images"]:
            if img.get("phash") and img["phash"] not in hub_ph:
                owners.append(ri)
                hashes.append(int(img["phash"], 16))
    if not hashes:
        print("  [pHash] không có ảnh nào có pHash, bỏ qua gom nhóm theo ảnh")
        return
    h = np.array(hashes, dtype=np.uint64)
    owners = np.array(owners)
    pairs = set()
    for s in range(0, len(h), block):
        d = np.bitwise_count(h[s:s + block, None] ^ h[None, :])
        i, j = np.nonzero(d <= max_dist)
        i = i + s
        m = (i < j) & (owners[i] != owners[j])
        pairs.update(zip(owners[i[m]].tolist(), owners[j[m]].tolist()))
    for a, b in pairs:
        uf.union(f"tg:{rows[a]['text_group']}", f"tg:{rows[b]['text_group']}")
    print(f"  [pHash] {len(pairs):,} cặp sản phẩm có ảnh cách <= {max_dist} bit được gộp nhóm")


def build_groups(rows, phash_dist=4, hub_min_products=30):
    """Canonical group id for every row.

    Union keys:
      tg:<text_group>                       — identical text
      url:<image_url>                       — shared image URL (skipped for hub URLs)
      ph:<phash>                            — same image content, exact pHash (skipped for hub pHashes)
      sib:<source>|<shop>|<name_no_sku>    — sibling products (same shop, same name sans SKU)
      + near pHash (Hamming <= phash_dist, hub pHashes excluded)
    """
    hub_url, hub_ph = find_hubs(rows, hub_min_products)
    uf = UnionFind()
    for r in rows:
        anchor = f"tg:{r['text_group']}"
        for img in r.get("images") or []:
            if img.get("url") and img["url"] not in hub_url:
                uf.union(anchor, f"url:{img['url']}")
            if img.get("phash") and img["phash"] not in hub_ph:
                uf.union(anchor, f"ph:{img['phash']}")
        # sibling grouping by (source, shop, name sans SKU)  — D3
        nsk = _name_no_sku(r.get("name", ""))
        if nsk:
            uf.union(anchor, f"sib:{r['source']}|{r.get('shop', '')}|{nsk}")
    union_near_phash(uf, rows, phash_dist, hub_ph)
    return [uf.find(f"tg:{r['text_group']}") for r in rows]


# ---------------------------------------------------------------- CLI / IO
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="directory containing {source}_clean.jsonl")
    ap.add_argument("--out-dir", default="data/splits")
    ap.add_argument("--sources", nargs="+", default=["local", "tiki", "lazada"])
    ap.add_argument("--val", type=float, default=0.10, help="val fraction")
    ap.add_argument("--test", type=float, default=0.10, help="test fraction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-root", default="data/processed", help="thư mục gốc của local_path ảnh")
    ap.add_argument("--phash-cache", default="data/processed/phash_cache.json")
    ap.add_argument("--phash-dist", type=int, default=4,
                    help="gộp sản phẩm có ảnh cách nhau <= số bit này (khớp ngưỡng của data_validation)")
    ap.add_argument("--hub-min-products", type=int, default=30,
                    help="URL/pHash ảnh có ở >= số sản phẩm này bị coi là ảnh hub: gỡ khỏi sản phẩm")
    ap.add_argument("--max-group-frac", type=float, default=0.01,
                    help="nhóm lớn hơn tỉ lệ này của toàn bộ dữ liệu được đưa thẳng vào train")
    return ap.parse_args()


def load_all(in_dir, sources):
    rows = []
    for src in sources:
        path = Path(in_dir) / f"{src}_clean.jsonl"
        with open(path, encoding="utf8") as f:
            chunk = [json.loads(l) for l in f if l.strip()]
        print(f"  {src:8}: {len(chunk):>7,} rows")
        for r in chunk:
            r["category"] = CATEGORY_MAP.get(r["category"], r["category"])
        rows.extend(chunk)
    return rows


def validate(rows):
    """Fail early on missing fields / duplicate ids instead of training on broken data."""
    for i, r in enumerate(rows):
        missing = [k for k in REQUIRED if not r.get(k)]
        if missing:
            raise ValueError(f"row {i} (id={r.get('id')}) is missing {missing}; "
                             "re-run the per-source scripts with the updated common.py")
    dup = [k for k, n in Counter(str(r["id"]) for r in rows).items() if n > 1]
    if dup:
        raise ValueError(f"{len(dup)} duplicated ids, e.g. {dup[:5]}")


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- stratified greedy split
def stratum(r):
    return (r["source"], r["category"])


def split_stratified(rows, group_ids, val_ratio, test_ratio, seed, max_group=None):
    """Assign whole groups to splits so every (source, category) stratum hits ~ratio in each split."""
    ratios = {"train": 1.0 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    total = Counter(stratum(r) for r in rows)
    target = {s: {k: n * ratios[s] for k, n in total.items()} for s in ratios}
    count = {s: Counter() for s in ratios}

    groups = defaultdict(list)
    for r, g in zip(rows, group_ids):
        groups[g].append(r)
    rng = random.Random(seed)
    items = list(groups.items())
    rng.shuffle(items)                          # unbiased order among equal-size groups
    items.sort(key=lambda x: -len(x[1]))        # big groups first (stable sort keeps the shuffle)

    assignment = {}
    for gid, grp in items:
        comp = Counter(stratum(r) for r in grp)
        if max_group is not None and len(grp) > max_group:   # mega group: không để val/test bị một nhóm chiếm
            assignment[gid] = "train"
            count["train"].update(comp)
            continue

        def need(s):  # how far split s is below target, summed over the strata of this group
            return sum(n * (target[s][k] - count[s][k]) / max(target[s][k], 1.0) for k, n in comp.items())

        best = max(ratios, key=lambda s: need(s) + 1e-9 * rng.random())
        assignment[gid] = best
        count[best].update(comp)

    splits = {s: [] for s in ratios}
    for r, g in zip(rows, group_ids):
        splits[assignment[g]].append(r)
    return splits["train"], splits["val"], splits["test"], assignment


# ---------------------------------------------------------------- reporting / checks
def report(splits):
    """P5-6: báo cáo theo từng nguồn và từng category riêng lẻ (không theo ô)."""
    n_total = sum(len(v) for v in splits.values())
    sources = sorted({r["source"] for v in splits.values() for r in v})
    cats = sorted({r["category"] for v in splits.values() for r in v})
    header = "".join(f"{c:>11}" for c in sources + cats)
    print(f"\n{'split':6}{'rows':>8}{'%':>7}  {header}")
    for name, v in splits.items():
        cnt = Counter(r["source"] for r in v) + Counter(r["category"] for r in v)
        cells = "".join(f"{cnt[c] / max(len(v), 1):>11.1%}" for c in sources + cats)
        print(f"{name:6}{len(v):>8,}{len(v) / n_total:>7.1%}  {cells}")

    # Phân tách theo từng (source, category) để dễ kiểm tra ô nhỏ
    print()
    all_strata = sorted({(r["source"], r["category"]) for v in splits.values() for r in v})
    print(f"  {'source':8} {'category':12}  " + "  ".join(f"{s:>6}" for s in splits))
    for src, cat in all_strata:
        counts = {s: sum(1 for r in v if r["source"] == src and r["category"] == cat)
                  for s, v in splits.items()}
        total_sc = sum(counts.values())
        row = "  ".join(f"{counts[s]:>6}" for s in splits)
        print(f"  {src:8} {cat:12}  {row}  (total {total_sc})")


def _keys(rows, fn):
    return {k for r in rows for k in fn(r)}


def leak_check(splits):
    """Assert không có text_group, image URL, hay id nào nằm ở hai split."""
    checks = {
        "text_group": lambda r: [r["text_group"]],
        "image URL":  lambda r: [i["url"] for i in r["images"] if i.get("url")],
        "id":         lambda r: [str(r["id"])],
    }
    print()
    ok = True
    for label, fn in checks.items():
        k = {n: _keys(v, fn) for n, v in splits.items()}
        leaks = len(k["train"] & k["val"]) + len(k["train"] & k["test"]) + len(k["val"] & k["test"])
        ok &= leaks == 0
        status = "OK" if leaks == 0 else "<-- LEAK, investigate build_groups()"
        print(f"overlap {label:11}: {leaks} shared  {status}")
    return ok


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    print("Loading:")
    rows = load_all(a.in_dir, a.sources)
    validate(rows)
    n_text_groups = len({r["text_group"] for r in rows})
    print(f"  {'total':8}: {len(rows):>7,} rows  {n_text_groups:,} unique text groups")

    attach_phash(rows, a.image_root, a.phash_cache)
    rows = drop_hub_images(rows, a.hub_min_products)

    group_ids = build_groups(rows, a.phash_dist, a.hub_min_products)
    sizes = Counter(group_ids)
    max_group = max(1, int(len(rows) * a.max_group_frac))
    print("Top nhóm lớn nhất:", [n for _, n in sizes.most_common(5)],
          f"(> {max_group} = {a.max_group_frac:.1%} dữ liệu sẽ đưa thẳng vào train)")
    for gid, n in sizes.most_common(5):
        if n > max_group:
            comp = Counter(f"{r['source']}/{r.get('shop', '')}" for r, g in zip(rows, group_ids) if g == gid)
            print(f"  mega group {n:,} sp -> train; thành phần: {dict(comp.most_common(4))}")
    n_ext = len(set(group_ids))
    print(f"Extended groups: {n_ext:,}  ({n_text_groups - n_ext:+,} merges via URL/sibling-name/pHash)")

    train, val, test, assignment = split_stratified(rows, group_ids, a.val, a.test, a.seed, max_group)
    splits = {"train": train, "val": val, "test": test}

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, v in splits.items():
        save_jsonl(v, out / f"{name}.jsonl")

    # FIX-GROUP_ID: lưu group_id thật (canonical root của union-find) thay vì tên split.
    # group_id này cho phép truy ngược nhóm anh em: hai sản phẩm có cùng group_id
    # = cùng nhóm union-find = có thể là anh em (cùng text, cùng ảnh, hoặc cùng tên/shop).
    row_to_gid = {str(r["id"]): gid for r, gid in zip(rows, group_ids)}

    manifest = {
        str(r["id"]): {
            "split": s,
            "group_id": row_to_gid[str(r["id"])],   # FIX-GROUP_ID: id nhóm thật, không phải tên split
        }
        for s, v in splits.items()
        for r in v
    }

    with open(out / "split.json", "w", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    report(splits)
    ok = leak_check(splits)
    print(f"\nSaved to {out}/  (train.jsonl  val.jsonl  test.jsonl  split.json)")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()