"""Crawl sản phẩm thời trang nam từ các shop Shopify → JSONL + ảnh theo màu.

    python local_brand_crawl.py                     # full, tự resume
    python local_brand_crawl.py --test              # 2 sp/category → data/test
    python local_brand_crawl.py --shops aristino    # chỉ crawl vài shop

Output:
    data/raw/local_brand_products.jsonl             # 1 sản phẩm / dòng
    data/raw/images/{brand}/{brand}_{product_id}_{n}.jpg   # 1 ảnh / màu
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

Json = dict[str, Any]

# ── Cấu hình ─────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
TEST_DIR = ROOT / "data" / "test"
JSONL_NAME = "local_brand_products.jsonl"
TEST_PRODUCTS_PER_CAT = 2

REQUEST_DELAY = (1.0, 2.5)  # giây, giữa mỗi sản phẩm (polite crawl)
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3
IMG_TIMEOUT = 20
IMG_MAX_RETRIES = 3
IMG_WORKERS = 6

SHOPIFY_PAGE_SIZE = 250
SHOPIFY_MAX_PAGES = 500
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}

COLOR_KEYWORDS = ("màu", "color", "mau")
SIZE_KEYWORDS = ("size", "cỡ", "kích", "co")

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
})

log = logging.getLogger("vimfd")

# ── Shop & category ──────────────────────────────────────────────
# Mỗi entry: (category, type, collection_url)
SHOPS: dict[str, Json] = {
    "aristino": {
        "base_url": "https://aristino.com",
        "categories": [
            ("ao", "ao-so-mi", "https://aristino.com/collections/ao-so-mi"),
            ("ao", "ao-polo", "https://aristino.com/collections/ao-polo"),
            ("ao", "ao-thun", "https://aristino.com/collections/ao-thun"),
            ("ao", "ao-khoac", "https://aristino.com/collections/ao-khoac"),
            ("ao", "ao-tanktop", "https://aristino.com/collections/ao-tanktop"),
            ("ao", "ao-dai", "https://aristino.com/collections/ao-dai"),
            ("ao", "suits-blazer","https://aristino.com/collections/suits-blazer"),
            ("ao", "ao-lot", "https://aristino.com/collections/ao-lot-1"),
            ("quan", "quan-au", "https://aristino.com/collections/quan-au"),
            ("quan", "quan-jeans", "https://aristino.com/collections/quan-jeans"),
            ("quan", "quan-kaki", "https://aristino.com/collections/quan-kaki"),
            ("quan", "quan-short", "https://aristino.com/collections/quan-short"),
            ("quan", "quan-boxer", "https://aristino.com/collections/quan-boxer"),
            ("quan", "quan-brief", "https://aristino.com/collections/quan-brief"),
            ("quan", "do-giu-nhiet", "https://aristino.com/collections/do-giu-nhiet"),
            ("phu-kien", "tui", "https://aristino.com/collections/tui"),
            ("phu-kien", "vi-da", "https://aristino.com/collections/vi-da"),
            ("phu-kien", "cap-da", "https://aristino.com/collections/cap-da"),
            ("phu-kien", "ca-vat", "https://aristino.com/collections/ca-vat"),
            ("phu-kien", "giay-dep", "https://aristino.com/collections/giay-dep-nam"),
            ("phu-kien", "that-lung-da", "https://aristino.com/collections/that-lung-da"),
            ("phu-kien", "tat", "https://aristino.com/collections/tat"),
            ("phu-kien", "mu", "https://aristino.com/collections/mu-nam"),
            ("phu-kien", "khan-quang-co", "https://aristino.com/collections/khan-quang-co"),
            ("phu-kien", "nuoc-hoa", "https://aristino.com/collections/nuoc-hoa"),
            ("phu-kien", "mang-set", "https://aristino.com/collections/mang-set"),
            ("phu-kien", "gang-tay", "https://aristino.com/collections/gang-tay"),
            ("phu-kien", "moc-khoa", "https://aristino.com/collections/moc-khoa"),
        ],
    },
    "icondenim": {
        "base_url": "https://icondenim.com",
        "categories": [
            ("ao", "ao-thun", "https://icondenim.com/collections/ao-thun"),
            ("ao", "ao-polo", "https://icondenim.com/collections/ao-polo"),
            ("ao", "ao-so-mi", "https://icondenim.com/collections/ao-somi"),
            ("ao", "ao-khoac", "https://icondenim.com/collections/ao-khoac"),
            ("ao", "ao-ni", "https://icondenim.com/collections/ao-ni"),
            ("ao", "ao-hoodies", "https://icondenim.com/collections/hoodies"),
            ("ao", "ao-tanktop", "https://icondenim.com/collections/tank-top-ao-ba-lo"),
            ("ao", "set-quan-ao", "https://icondenim.com/collections/set-quan-ao"),
            ("quan", "quan-jean", "https://icondenim.com/collections/quan-jean"),
            ("quan", "quan-short", "https://icondenim.com/collections/quan-short"),
            ("quan", "quan-kaki", "https://icondenim.com/collections/quan-kaki"),
            ("quan", "quan-jogger", "https://icondenim.com/collections/jogger"),
            ("quan", "quan-tay", "https://icondenim.com/collections/quan-tay"),
            ("quan", "quan-boxer", "https://icondenim.com/collections/quan-boxer"),
            ("phu-kien", "giay", "https://icondenim.com/collections/nhom-giay"),
            ("phu-kien", "tui-vi-balo", "https://icondenim.com/collections/tui-vi-balo"),
            ("phu-kien", "non", "https://icondenim.com/collections/non"),
            ("phu-kien", "that-lung", "https://icondenim.com/collections/that-lung"),
            ("phu-kien", "vo", "https://icondenim.com/collections/vo"),
            ("phu-kien", "mat-kinh", "https://icondenim.com/collections/mat-kinh"),
        ],
    },
    "henstore": {
        "base_url": "https://henstore.net",
        "categories": [
            ("ao", "ao-khoac", "https://henstore.net/collections/ao-khoac"),
            ("ao", "ao-thun", "https://henstore.net/collections/ao-thun"),
            ("ao", "ao-so-mi", "https://henstore.net/collections/ao-so-mi"),
            ("ao", "ao-polo", "https://henstore.net/collections/ao-polos"),
            ("ao", "ao-sweater", "https://henstore.net/collections/sweater"),
            ("ao", "ao-len", "https://henstore.net/collections/ao-len"),
            ("ao", "set-quan-ao", "https://henstore.net/collections/set-quan-ao"),
            ("quan", "quan-jean", "https://henstore.net/collections/quan-jean"),
            ("quan", "quan-jogger", "https://henstore.net/collections/quan-joggers"),
            ("quan", "quan-tay", "https://henstore.net/collections/quan-tay"),
            ("quan", "quan-short", "https://henstore.net/collections/quan-shorts"),
            ("quan", "quan-kaki", "https://henstore.net/collections/quan-kaki"),
            ("quan", "do-lot", "https://henstore.net/collections/underwear"),
            ("phu-kien", "balo-tui-xach", "https://henstore.net/collections/balo-tui-xach"),
            ("phu-kien", "non", "https://henstore.net/collections/non"),
            ("phu-kien", "vo", "https://henstore.net/collections/vo"),
            ("phu-kien", "giay-dep", "https://henstore.net/collections/giay-dep"),
            ("phu-kien", "vi", "https://henstore.net/collections/vi"),
            ("phu-kien", "day-nit", "https://henstore.net/collections/day-nit"),
            ("phu-kien", "kinh-mat", "https://henstore.net/collections/kinh-mat"),
        ],
    },
    "johnhenry": {
        "base_url": "https://johnhenry.vn",
        "categories": [
            ("ao", "ao-polo", "https://johnhenry.vn/collections/ao-polo-john-henry"),
            ("ao", "ao-thun", "https://johnhenry.vn/collections/ao-thun-john-henry"),
            ("ao", "ao-so-mi", "https://johnhenry.vn/collections/ao-so-mi-john-henry"),
            ("ao", "ao-khoac", "https://johnhenry.vn/collections/ao-khoac-john-henry"),
            ("ao", "ao-len", "https://johnhenry.vn/collections/ao-len-john-henry"),
            ("ao", "ao-vest-blazer", "https://johnhenry.vn/collections/ao-vest-john-henry"),
            ("quan", "quan-tay", "https://johnhenry.vn/collections/quan-tay-john-henry"),
            ("quan", "quan-jean", "https://johnhenry.vn/collections/quan-jeans-john-henry"),
            ("quan", "quan-kaki", "https://johnhenry.vn/collections/quan-khaki-john-henry"),
            ("quan", "quan-short", "https://johnhenry.vn/collections/quan-short-john-henry"),
            ("quan", "quan-lot", "https://johnhenry.vn/collections/quan-lot-nam-john-henry"),
            ("phu-kien", "balo", "https://johnhenry.vn/collections/balo"),
            ("phu-kien", "vi", "https://johnhenry.vn/collections/wallet"),
            ("phu-kien", "mat-kinh", "https://johnhenry.vn/collections/mat-kinh"),
            ("phu-kien", "non-luoi-trai", "https://johnhenry.vn/collections/non-luoi-trai"),
            ("phu-kien", "ca-vat", "https://johnhenry.vn/collections/ca-vat"),
            ("phu-kien", "that-lung", "https://johnhenry.vn/collections/belt"),
            ("phu-kien", "giay-dep", "https://johnhenry.vn/collections/giay-dep"),
            ("phu-kien", "vo", "https://johnhenry.vn/collections/vo-john-henry"),
            ("phu-kien", "khan-choang", "https://johnhenry.vn/collections/khan-choang-john-henry"),
        ],
    },
}


# ── Parse dữ liệu Shopify (không mạng, không đĩa) ────────────────

def make_product_id(shop: str, shopify_id: int) -> str:
    # Dùng Shopify numeric ID thay vì URL slug vì slug có thể đổi khi SEO rename
    return f"{shop}_{shopify_id}"


def html_to_plain_text(html: str | None) -> str | None:
    if not html:
        return None
    return BeautifulSoup(html, "lxml").get_text(" ", strip=True) or None


def parse_price(raw_value: Any) -> float | None:
    if raw_value in (None, ""):
        return None
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def classify_option_role(option_name: str) -> str | None:
    name = option_name.lower()
    if any(k in name for k in COLOR_KEYWORDS):
        return "color"
    if any(k in name for k in SIZE_KEYWORDS):
        return "size"
    return None


def dedupe_preserving_order(values: list[str | None]) -> list[str]:
    seen: list[str] = []
    for v in values:
        if v and v not in seen:
            seen.append(v)
    return seen


def parse_tags(raw_tags: Any) -> list[str]:
    # Shopify trả tags dạng list hoặc string CSV
    if not raw_tags:
        return []
    if isinstance(raw_tags, list):
        return [t.strip() for t in raw_tags if t and t.strip()]
    return [t.strip() for t in str(raw_tags).split(",") if t.strip()]


def is_product_photo(url: str) -> bool:
    # Infographic trên hstatic thường là PNG + tên file bắt đầu bằng số_
    fname = url.rsplit("/", 1)[-1].split("?")[0].lower()
    stem = fname.rsplit(".", 1)[0]
    ext = fname.rsplit(".", 1)[-1] if "." in fname else ""
    return not (ext == "png" and bool(re.match(r"^\d+_", stem)))


def parse_variants(raw_variants: list[Json], option_names: list[str]) -> list[Json]:
    # Chỉ dùng nội bộ để lấy màu / size / giá / image_id, không đưa vào output
    variants: list[Json] = []
    for v in raw_variants:
        option_values = (v.get("option1"), v.get("option2"), v.get("option3"))
        color, size = None, None
        for name, value in zip(option_names, option_values):
            role = classify_option_role(name)
            if role == "color" and value:
                color = value
            elif role == "size" and value:
                size = value
        variants.append({
            "color": color,
            "size": size,
            "price": parse_price(v.get("price")),
            "compare_at_price": parse_price(v.get("compare_at_price")),
            "image_id": v.get("image_id"),
        })
    return variants


def summarize_price(variants: list[Json]) -> Json:
    current_prices = [v["price"] for v in variants if v["price"] is not None]
    compare_prices = [v["compare_at_price"] for v in variants if v["compare_at_price"] is not None]
    current = min(current_prices) if current_prices else 0
    original = max(compare_prices) if compare_prices else None
    # Bỏ original khi không thực sự sale để tránh tính discount sai
    if original is not None and original <= current:
        original = None
    return {"current": current, "original": original, "currency": "VND"}


def find_color_image(color: str, variants: list[Json], by_id: dict[int, Json], imgs: list[Json]) -> Json | None:
    # Ưu tiên ảnh Shopify gắn với variant của màu đó (variant.image_id)
    for v in variants:
        if v["color"] == color and v["image_id"] in by_id:
            return by_id[v["image_id"]]
    # Fallback: ảnh đầu tiên có alt trùng tên màu
    return next((i for i in imgs if (i.get("alt") or "").strip() == color), None)


def select_images(raw_images: list[Json], variants: list[Json], shop: str, product_id: str) -> list[Json]:
    """Mỗi màu 1 ảnh đúng màu; sản phẩm không có màu thì lấy ảnh đầu tiên."""
    imgs = sorted(
        (i for i in raw_images if i.get("src")),
        key=lambda x: x.get("position", 999),
    )
    if not imgs:
        return []

    by_id = {i["id"]: i for i in imgs if i.get("id") is not None}
    colors = dedupe_preserving_order([v["color"] for v in variants])

    if colors:
        chosen: list[tuple[Json, str | None]] = []
        fallback = next((i for i in imgs if is_product_photo(i["src"])), imgs[0])
        for color in colors:
            img = find_color_image(color, variants, by_id, imgs)
            if img is None:
                log.warning(f"{shop}_{product_id}: không tìm thấy ảnh cho màu '{color}', dùng ảnh fallback")
                img = fallback
            chosen.append((img, color))
    else:
        first = next((i for i in imgs if is_product_photo(i["src"])), imgs[0])
        chosen = [(first, None)]

    result: list[Json] = []
    for n, (img, color) in enumerate(chosen, start=1):
        url = img["src"].split("?")[0]
        ext = os.path.splitext(url)[1].lstrip(".").lower() or "jpg"
        result.append({
            "url": url,
            "position": n,
            "alt": color,
            "local_path": f"images/{shop}/{shop}_{product_id}_{n}.{ext}",  # relative so với thư mục chứa .jsonl
        })
    return result


def transform_shopify_product(raw: Json, shop: str, cat: str, typ: str, base_url: str) -> Json:
    shopify_id = raw["id"]
    option_names = [opt.get("name", "") for opt in raw.get("options", [])]
    variants = parse_variants(raw.get("variants", []), option_names)

    images = select_images(raw.get("images", []), variants, shop, str(shopify_id))
    # Lấy colors từ images để đảm bảo 1:1 (alt = tên màu, None nếu không có màu)
    colors_from_images = [img["alt"] for img in images if img.get("alt")]
    colors = colors_from_images if colors_from_images else []

    return {
        "id": make_product_id(shop, shopify_id),
        "shop": shop,
        "name": raw.get("title", ""),
        "url": f"{base_url}/products/{raw['handle']}",
        "category": cat,
        "type": typ,
        "colors": colors,
        "sizes": dedupe_preserving_order([v["size"] for v in variants]),
        "price": summarize_price(variants),
        "description": html_to_plain_text(raw.get("body_html")),
        "crawl_date": datetime.now(timezone.utc).isoformat(),
        "images": images,
    }


# ── Mạng ─────────────────────────────────────────────────────────

def say(message: str, bar: tqdm | None = None) -> None:
    """Ghi log ra file, đồng thời in ra console mà không phá progress bar."""
    log.info(message)
    (bar.write if bar is not None else print)(message)


def polite_sleep() -> None:
    time.sleep(random.uniform(*REQUEST_DELAY))


def fetch_url(url: str, bar: tqdm | None = None) -> requests.Response | None:
    """GET với retry cho lỗi tạm thời (429/500/502/503/504)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as e:
            say(f"[ERR mạng lần {attempt}/{MAX_RETRIES}] {e}", bar)
            time.sleep(3 * attempt)
            continue

        if response.status_code == 200:
            return response
        if response.status_code in RETRYABLE_HTTP_STATUS:
            wait = 10 * attempt
            say(f"[HTTP {response.status_code}] retry {attempt}/{MAX_RETRIES} — chờ {wait}s", bar)
            time.sleep(wait)
            continue

        say(f"[HTTP {response.status_code}] {url}", bar)  # 404, 403, ... không retry
        return None
    return None


def fetch_shopify_category(
    cat_url: str, limit: int | None = None, bar: tqdm | None = None,
) -> tuple[list[Json], bool]:
    """Tải sản phẩm của một collection qua /products.json.

    Trả về (products, completed); completed=False nếu dừng do lỗi mạng,
    nghĩa là category có thể thiếu sản phẩm.
    """
    api_url = cat_url.rstrip("/") + "/products.json"
    products: list[Json] = []

    for page in range(1, SHOPIFY_MAX_PAGES + 1):
        response = fetch_url(f"{api_url}?limit={SHOPIFY_PAGE_SIZE}&page={page}", bar)
        if response is None:
            say(f"[FETCH FAIL] trang {page} — dừng sau {MAX_RETRIES} lần retry", bar)
            return products, False

        try:
            batch = response.json().get("products", [])
        except ValueError as e:
            say(f"[FETCH FAIL] JSON không hợp lệ trang {page}: {e}", bar)
            return products, False

        if not batch:
            break
        products.extend(batch)
        if limit and len(products) >= limit:
            return products[:limit], True
        polite_sleep()

    return products, True


def download_image(url: str, dest: Path, referer: str) -> tuple[bool, str]:
    """Tải một ảnh về dest. Trả về (success, reason)."""
    if dest.exists():
        return True, "cached"

    headers = {
        "Referer": referer,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    for attempt in range(1, IMG_MAX_RETRIES + 1):
        try:
            response = SESSION.get(url, timeout=IMG_TIMEOUT, stream=True, headers=headers)
        except requests.RequestException as e:
            if attempt == IMG_MAX_RETRIES:
                return False, f"network-error: {e}"
            time.sleep(2 * attempt)
            continue

        with response:
            status = response.status_code
            if status == 200:
                content_type = response.headers.get("Content-Type", "")
                if not content_type.startswith("image/"):
                    return False, f"wrong-content-type: {content_type}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")  # ghi tạm rồi đổi tên, tránh file dở
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(8192):
                        f.write(chunk)
                os.replace(tmp, dest)
                return True, "ok"

        if status in RETRYABLE_HTTP_STATUS:
            if attempt == IMG_MAX_RETRIES:
                return False, f"http-{status}-after-{attempt}-retries"
            time.sleep(5 * attempt)
            continue
        return False, f"http-{status}"  # 403, 404, ... không retry

    return False, "max-retries"


def download_product_images(images: list[Json], referer: str, out_dir: Path, bar: tqdm | None = None) -> None:
    """Tải song song ảnh của một sản phẩm; local_path = "" nếu tải thất bại."""
    if not images:
        return

    def job(img: Json) -> tuple[bool, str]:
        try:
            return download_image(img["url"], out_dir / img["local_path"], referer)
        except Exception as e:
            return False, f"exception: {e}"

    with ThreadPoolExecutor(max_workers=IMG_WORKERS) as pool:
        results = list(pool.map(job, images))

    fails = []
    for img, (ok, reason) in zip(images, results):
        if not ok:
            fails.append(reason)
            img["local_path"] = ""
    if fails:
        summary = ", ".join(f"{r}×{c}" if c > 1 else r for r, c in Counter(fails).items())
        say(f"  [IMG FAIL ×{len(fails)}] {summary}", bar)


# ── JSONL ────────────────────────────────────────────────────────

def read_jsonl(path: Path) -> Iterator[Json]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:  # dòng cuối bị cắt do ngắt giữa chừng
                continue


def open_for_append(path: Path):
    if path.exists() and path.stat().st_size:
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            head, _, tail = data.rpartition(b"\n")
            try:
                json.loads(tail)
                path.write_bytes(data + b"\n")  # dòng cuối đủ nhưng thiếu xuống dòng
            except json.JSONDecodeError:
                path.write_bytes(head + b"\n" if head else b"")  # bỏ dòng cuối bị cắt
    return open(path, "a", encoding="utf-8", newline="\n")


# ── Điều phối crawl ──────────────────────────────────────────────

def crawl_category(
    shop: str, base_url: str, cat: str, typ: str, cat_url: str,
    out_dir: Path, out_file, done_ids: set[str], limit: int | None, bar: tqdm,
) -> tuple[int, int]:
    """Crawl một collection, trả về (crawled, skipped)."""
    raw_products, completed = fetch_shopify_category(cat_url, limit, bar)
    if not completed:
        say(f" [WARN] {cat}/{typ}: lấy được {len(raw_products)} sp nhưng category có thể chưa hết.", bar)

    crawled = skipped = 0
    for raw in raw_products:
        product_id = make_product_id(shop, raw["id"])
        if product_id in done_ids:
            skipped += 1
            continue

        product = transform_shopify_product(raw, shop, cat, typ, base_url)
        download_product_images(product["images"], base_url, out_dir, bar)

        if not product["images"]:
            # Sản phẩm không có ảnh → bỏ qua hoàn toàn, không ghi
            say(f" [SKIP] {product_id}: không có ảnh, bỏ qua.", bar)
            done_ids.add(product_id)  # checkpoint để không retry vô ích
            continue

        if not any(img["local_path"] for img in product["images"]):
            # Có ảnh nhưng tất cả download fail → không ghi, sẽ retry lần sau
            say(f" [WARN] {product_id}: tất cả ảnh fail, sẽ retry lần sau.", bar)
            continue

        out_file.write(json.dumps(product, ensure_ascii=False) + "\n")
        out_file.flush()
        done_ids.add(product_id)
        crawled += 1
        bar.update(1)
        bar.set_postfix_str(f"{shop} › {typ}")
        polite_sleep()

    bar.set_postfix_str("")
    return crawled, skipped


def check_output(out_dir: Path, jsonl_path: Path) -> None:
    products = list(read_jsonl(jsonl_path))
    images = [img for p in products for img in p["images"]]
    dup_ids = [pid for pid, c in Counter(p["id"] for p in products).items() if c > 1]
    wrong_count = [p["id"] for p in products if p.get("colors") and len(p["images"]) != len(p["colors"])]
    missing = [
        img["local_path"] for img in images
        if not img["local_path"] or not (out_dir / img["local_path"]).exists()
    ]

    print("=" * 55)
    print(f" {len(products):,} sản phẩm | {len(images):,} ảnh")
    print(f" Thiếu description : {sum(1 for p in products if not p.get('description'))}")
    print(f" Giá = 0/None      : {sum(1 for p in products if not p['price']['current'])}")
    print(f" ID trùng          : {len(dup_ids)} {dup_ids[:3]}")
    print(f" Số ảnh ≠ số màu   : {len(wrong_count)} {wrong_count[:3]}")
    print(f" Ảnh thiếu/lỗi     : {len(missing)} {missing[:3]}")
    print("=" * 55)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Crawl sản phẩm thời trang nam (Shopify)")
    ap.add_argument("--test", action="store_true",
                    help=f"{TEST_PRODUCTS_PER_CAT} sp/category, ghi vào {TEST_DIR.relative_to(ROOT)} (xóa dữ liệu test cũ)")
    ap.add_argument("--shops", nargs="+", choices=list(SHOPS), default=list(SHOPS),
                    help="chỉ crawl các shop này (mặc định: tất cả)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = TEST_DIR if args.test else RAW_DIR
    if args.test:
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=out_dir / "crawl.log", level=logging.INFO, encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
    )

    jsonl_path = out_dir / JSONL_NAME
    done_ids = {p["id"] for p in read_jsonl(jsonl_path)}
    limit = TEST_PRODUCTS_PER_CAT if args.test else None
    print(f"{'[TEST] ' if args.test else ''}Đã có {len(done_ids):,} sản phẩm | Output: {out_dir}")

    total = 0
    start = time.time()
    with open_for_append(jsonl_path) as out_file, \
            tqdm(desc="crawl", unit="sp", dynamic_ncols=True, mininterval=2.0) as bar:
        for shop in args.shops:
            cfg = SHOPS[shop]
            bar.write(f"[SHOP] {shop.upper()}")
            for cat, typ, cat_url in cfg["categories"]:
                crawled, skipped = crawl_category(
                    shop, cfg["base_url"], cat, typ, cat_url,
                    out_dir, out_file, done_ids, limit, bar,
                )
                total += crawled
                bar.write(f" ✓ {cat}/{typ}: {crawled} crawled, {skipped} skipped")

    h, r = divmod(int(time.time() - start), 3600)
    m, s = divmod(r, 60)
    print(f"[DONE] crawled mới: {total} | Thời gian: {h:02d}:{m:02d}:{s:02d}")
    check_output(out_dir, jsonl_path)


if __name__ == "__main__":
    main()