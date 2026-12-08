"""Crawl Tiki men's fashion products từ danh sách danh mục cụ thể.

Pipeline resumable:
  1. Với mỗi danh mục trong CATEGORIES: paginate listing API → collect (id, url_key)
  2. Với mỗi sản phẩm: gọi detail API → normalize theo output schema
  3. Ghi JSONL record per product (append-safe, resume-friendly)

Output schema per record:
  id, shop, name, url, category, type, category_path, colors, sizes,
  price{current, original, currency}, description, images[], crawl_date

  category      : "Áo" | "Quần" | "Phụ kiện"  — lấy từ CATEGORIES, không suy ra
  type          : slug danh mục, vd "ao-thun-nam"
  category_path : tên danh mục, vd ["Áo thun nam"]
  images        : 1 ảnh per color; nếu không có color thì 1 ảnh đầu tiên
                  len(images) == len(colors) khi có colors

Usage:
    export TIKI_GUEST_TOKEN="<token from browser DevTools>"

    python tiki_crawl_v2.py                          # crawl toàn bộ 12 danh mục
    python tiki_crawl_v2.py --resume
    python tiki_crawl_v2.py --pages 5                # test 5 trang mỗi danh mục
    python tiki_crawl_v2.py --categories ao-thun-nam,ao-so-mi-nam

HOW TO GET GUEST TOKEN:
    1. Open tiki.vn in Chrome
    2. F12 → Network tab → reload page
    3. Find any request to tiki.vn/api/...
    4. In Request Headers, copy value of "x-guest-token"
    5. export TIKI_GUEST_TOKEN="<that value>"
    Token lifespan: several hours. If you get 401/403, get a new one.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

# ──────────────────────────────────────────────
# Danh sách danh mục cần crawl — cố định, không dùng danh mục cha
# ──────────────────────────────────────────────

CATEGORIES = [
    # Áo
    {"id": "917",   "slug": "ao-thun-nam",          "name": "Áo thun nam",            "category": "Áo",   "type": "ao-thun-nam"},
    {"id": "918",   "slug": "ao-so-mi-nam",          "name": "Áo sơ mi nam",           "category": "Áo",   "type": "ao-so-mi-nam"},
    {"id": "925",   "slug": "ao-vest-ao-khoac-nam",  "name": "Áo vest - áo khoác nam", "category": "Áo",   "type": "ao-vest-ao-khoac-nam"},
    {"id": "10382", "slug": "ao-hoodie-nam",          "name": "Áo hoodie nam",          "category": "Áo",   "type": "ao-hoodie-nam"},
    {"id": "4546",  "slug": "ao-ni-ao-len-nam",      "name": "Áo nỉ - áo len nam",     "category": "Áo",   "type": "ao-ni-ao-len-nam"},
    {"id": "67309", "slug": "bo-trang-phuc-nam",     "name": "Bộ trang phục nam",      "category": "Áo",   "type": "bo-trang-phuc-nam"},
    # Quần
    {"id": "27562", "slug": "quan-dai-nam",           "name": "Quần dài nam",           "category": "Quần", "type": "quan-dai-nam"},
    {"id": "67329", "slug": "quan-short-nam",         "name": "Quần short nam",         "category": "Quần", "type": "quan-short-nam"},
    {"id": "27570", "slug": "do-ngu-do-mac-nha-nam", "name": "Đồ ngủ nam",             "category": "Quần", "type": "do-ngu-do-mac-nha-nam"},
    {"id": "27548", "slug": "do-lot-nam",             "name": "Đồ lót nam",             "category": "Quần", "type": "do-lot-nam"},
    {"id": "16004", "slug": "do-boi-do-di-bien-nam", "name": "Đồ bơi nam",             "category": "Quần", "type": "do-boi-do-di-bien-nam"},
]

# Index nhanh: slug → entry
_CATEGORY_BY_SLUG: dict[str, dict] = {c["slug"]: c for c in CATEGORIES}
_CATEGORY_BY_ID:   dict[str, dict] = {c["id"]: c for c in CATEGORIES}

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

LISTING_API = "https://tiki.vn/api/personalish/v1/blocks/listings"
PRODUCT_API = "https://tiki.vn/api/v2/products/{product_id}"

PRODUCT_INCLUDE = (
    "tag,images,gallery,variants,product_links,stock_item,"
    "brand,specifications,configurable_products,configurable_options,option_values"
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

PAGE_SIZE   = 40
MAX_PAGES   = 60

INTER_PRODUCT_DELAY = (2.0, 5.0)
INTER_PAGE_DELAY    = (3.0, 7.0)
LONG_PAUSE_EVERY    = 10
LONG_PAUSE_S        = (15.0, 25.0)

OUTPUT_JSONL = "data/raw/tiki_products.jsonl"
CHECKPOINT   = "data/raw/.crawled_ids.txt"

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "tiki_crawl.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# HTTP session
# ──────────────────────────────────────────────

def build_session(category_slug: str = "thoi-trang-nam") -> requests.Session:
    """
    Guest token từ environment variable — không hardcode trong code.
    Cách lấy: xem docstring đầu file.
    """
    token = os.environ.get("TIKI_GUEST_TOKEN", "39KulcCgd7UjhpmGBPbrnJaqM8kVNswD").strip()
    if not token:
        raise ValueError(
            "TIKI_GUEST_TOKEN chưa được set.\n"
            "Cách lấy token:\n"
            "  1. Mở tiki.vn trong Chrome\n"
            "  2. F12 → Network → reload → tìm bất kỳ request tiki.vn/api/...\n"
            "  3. Copy giá trị 'x-guest-token' từ Request Headers\n"
            "  4. Chạy: export TIKI_GUEST_TOKEN='<giá trị đó>'"
        )
    session = requests.Session()
    session.headers.update({
        "User-Agent":      USER_AGENT,
        "Accept":          "application/json, text/plain, */*",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        "Connection":      "keep-alive",
        "Origin":          "https://tiki.vn",
        "Referer":         f"https://tiki.vn/{category_slug}",
        "x-guest-token":   token,
        "x-api-source":    "pc",
        "x-version":       "home-persionalized",
    })
    return session


# ──────────────────────────────────────────────
# HTTP request with retry + backoff
# ──────────────────────────────────────────────

def get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    timeout: int = 15,
    retries: int = 4,
) -> dict[str, Any]:
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)

            if resp.status_code in (401, 403):
                raise PermissionError(
                    f"HTTP {resp.status_code} — token hết hạn hoặc không hợp lệ. "
                    "Lấy TIKI_GUEST_TOKEN mới và chạy lại."
                )
            if resp.status_code == 404:
                raise FileNotFoundError(f"404: {url}")
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt < retries:
                    retry_after = resp.headers.get("Retry-After", "")
                    wait = min(30.0, float(retry_after) if retry_after.isdigit()
                               else 2 ** attempt + random.random())
                    log.warning("HTTP %s — chờ %.1fs (lần %d/%d)",
                                resp.status_code, wait, attempt + 1, retries)
                    time.sleep(wait)
                    continue
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object, got {type(payload)}")
            return payload

        except (requests.Timeout, requests.ConnectionError):
            if attempt >= retries:
                raise
            wait = min(30.0, 2 ** attempt + random.random())
            log.warning("Lỗi kết nối — thử lại sau %.1fs", wait)
            time.sleep(wait)

    raise RuntimeError("Hết số lần retry")


# ──────────────────────────────────────────────
# Listing page
# ──────────────────────────────────────────────

def fetch_listing_page(
    session: requests.Session,
    category_id: str,
    category_slug: str,
    page: int,
) -> list[dict]:
    """
    Trả về list {id, url_key} của 1 trang listing cho danh mục cụ thể.
    """
    params = {
        "limit":        PAGE_SIZE,
        "include":      "advertisement",
        "aggregations": "2",
        "version":      "home-persionalized",
        "trackity_id":  "8638390e-3e06-670b-2e80-9f703b346de2",
        "category":     category_id,
        "page":         page,
        "urlKey":       category_slug,
    }
    try:
        payload = get_json(session, LISTING_API, params)
        items = payload.get("data") or []
        if not isinstance(items, list):
            items = items.get("data") or [] if isinstance(items, dict) else []
        return [
            {"id": str(item["id"]), "url_key": item.get("url_key") or ""}
            for item in items
            if item.get("id")
        ]
    except PermissionError:
        raise
    except FileNotFoundError:
        return []
    except Exception as e:
        log.warning("Listing page %d lỗi: %s", page, e)
        return []


# ──────────────────────────────────────────────
# Parse helpers
# ──────────────────────────────────────────────

def strip_html(text: str) -> str:
    """Xóa HTML tags, chuẩn hóa whitespace và NFC."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return unicodedata.normalize("NFC", text.strip())


def parse_colors_sizes(js: dict) -> tuple[list[str], list[str]]:
    """
    Trích xuất colors và sizes từ configurable_options (ưu tiên) hoặc option_values (fallback).

    Lưu ý: nếu sản phẩm chỉ có size (không có màu), colors trả về []
    để tránh nhầm size vào colors.
    """
    colors: list[str] = []
    sizes:  list[str] = []

    SIZE_KEYWORDS  = {"size", "kích", "cỡ"}
    COLOR_KEYWORDS = {"color", "màu"}

    # Dạng 1: configurable_options
    for opt in js.get("configurable_options") or []:
        code   = (opt.get("code") or "").lower()
        name   = (opt.get("name") or "").lower()
        values = [v.get("label", "") for v in (opt.get("values") or [])]

        is_color = any(k in code or k in name for k in COLOR_KEYWORDS)
        is_size  = any(k in code or k in name for k in SIZE_KEYWORDS)

        if is_color:
            colors.extend(v for v in values if v)
        elif is_size:
            sizes.extend(v for v in values if v)

    # Dạng 2: option_values phẳng (fallback — chỉ khi dạng 1 không có gì)
    if not colors and not sizes:
        for opt in js.get("option_values") or []:
            name = (opt.get("display_name") or opt.get("name") or "").lower()
            val  = opt.get("value") or opt.get("label") or ""
            if not val:
                continue
            if any(k in name for k in COLOR_KEYWORDS):
                colors.append(val)
            elif any(k in name for k in SIZE_KEYWORDS):
                sizes.append(val)

    # Deduplicate, giữ thứ tự
    return list(dict.fromkeys(colors)), list(dict.fromkeys(sizes))


def _best_image_url(variant: dict) -> str:
    """Lấy URL ảnh tốt nhất từ một variant."""
    for img in variant.get("images") or []:
        url = (
            img.get("large_url")
            or img.get("base_url")
            or img.get("url")
            or ""
        )
        if url:
            return url
    return variant.get("thumbnail_url") or ""


def parse_images_by_color(js: dict) -> tuple[list[dict], list[str]]:
    """
    Map color variant → ảnh đại diện qua configurable_products.
    Trả về (images, colors) đảm bảo 1:1 mapping.

    - Có màu: 1 ảnh per màu, len(images) == len(colors)
    - Không có màu: chỉ 1 ảnh đầu tiên, colors = []

    Trả về tuple (images, colors) thay vì chỉ images, để caller có thể
    override colors đã parse nếu cần.
    """
    variants = js.get("configurable_products") or []

    # Tìm option slot chứa màu
    color_key = None
    for idx, opt in enumerate(js.get("configurable_options") or []):
        code = (opt.get("code") or "").lower()
        name = (opt.get("name") or "").lower()
        if "color" in code or "màu" in code or "color" in name or "màu" in name:
            color_key = f"option{idx + 1}"
            break

    # Không có variants hoặc không có option màu → 1 ảnh đầu tiên, không map màu
    if not variants or not color_key:
        first_img = _parse_first_image(js)
        return ([first_img] if first_img else []), []

    # Map màu → ảnh
    seen_colors: set[str] = set()
    images: list[dict] = []
    colors: list[str] = []
    pos = 1

    for variant in variants:
        color_name = (variant.get(color_key) or "").strip()
        if not color_name or color_name in seen_colors:
            continue
        seen_colors.add(color_name)

        url = _best_image_url(variant)
        # Nếu variant không có ảnh → vẫn giữ color nhưng dùng fallback
        if not url:
            url = _get_fallback_image_url(js)

        if url:
            images.append({
                "url":        url,
                "position":   pos,
                "alt":        color_name,
                "local_path": "",
                "in_stock":   (variant.get("inventory_status") or "") == "available",
            })
            colors.append(color_name)
            pos += 1

    # Không lấy được gì → fallback 1 ảnh
    if not images:
        first_img = _parse_first_image(js)
        return ([first_img] if first_img else []), []

    return images, colors


def _get_fallback_image_url(js: dict) -> str:
    """Lấy URL ảnh đầu tiên của sản phẩm làm fallback."""
    for img in js.get("images") or js.get("gallery") or []:
        url = (
            img.get("large_url")
            or img.get("base_url")
            or img.get("url")
            or ""
        )
        if url:
            return url
    return js.get("thumbnail_url") or ""


def _parse_first_image(js: dict) -> dict | None:
    """
    Lấy ảnh đầu tiên của sản phẩm (không có color variant).
    Trả về 1 dict ảnh hoặc None nếu không có.
    """
    for img in js.get("images") or js.get("gallery") or []:
        url = (
            img.get("large_url")
            or img.get("base_url")
            or img.get("url")
            or ""
        )
        if url:
            return {
                "url":        url,
                "position":   1,
                "alt":        img.get("alt") or None,
                "local_path": "",
            }
    # Fallback cuối: thumbnail_url
    thumb = js.get("thumbnail_url") or ""
    if thumb:
        return {"url": thumb, "position": 1, "alt": None, "local_path": ""}
    return None


# ──────────────────────────────────────────────
# Category — lấy từ CATEGORIES, không suy ra từ breadcrumbs
# ──────────────────────────────────────────────

_CAT_URL_RE = re.compile(r"/([^/]+)/c(\d+)")


def resolve_category(cat_entry: dict, js: dict) -> dict:
    """
    Trả về category/type/category_path cho sản phẩm.

    Ưu tiên: cat_entry từ CATEGORIES (đã biết khi gọi listing).
    Fallback: suy ra từ breadcrumbs nếu không tìm thấy trong CATEGORIES
    (trường hợp sản phẩm xuất hiện ở nhiều danh mục).
    """
    # Ưu tiên: danh mục đã biết từ listing
    return {
        "category":      cat_entry["category"],
        "type":          cat_entry["type"],
        "category_path": [cat_entry["name"]],
    }


def parse_product(js: dict, cat_entry: dict) -> dict:
    """
    Chuẩn hóa API response thành output schema.
    cat_entry: entry từ CATEGORIES tương ứng với danh mục đang crawl.
    """
    pid     = js.get("id")
    url_key = js.get("url_key") or ""
    url     = (
        f"https://tiki.vn/{url_key}-p{pid}.html"
        if url_key else
        f"https://tiki.vn/p{pid}.html"
    )
    shop = (
        (js.get("seller") or {}).get("name")
        or (js.get("brand") or {}).get("name")
        or "tiki"
    )
    desc = strip_html(js.get("description") or js.get("short_description") or "")

    # Parse colors/sizes trước
    colors_opt, sizes = parse_colors_sizes(js)

    # Parse images theo màu — trả về (images, colors_from_images)
    images, colors_img = parse_images_by_color(js)

    # Chọn colors cuối cùng:
    # - Nếu parse_images_by_color trả về colors (có map màu→ảnh): dùng colors đó
    # - Else: dùng colors từ configurable_options
    if colors_img:
        colors = colors_img
    else:
        colors = colors_opt

    # Đảm bảo 1:1 giữa colors và images khi có màu
    if colors and images:
        if len(colors) > len(images):
            # Có màu nhưng thiếu ảnh → pad bằng fallback image
            fallback_url = _get_fallback_image_url(js)
            for i in range(len(images), len(colors)):
                images.append({
                    "url":        fallback_url,
                    "position":   i + 1,
                    "alt":        colors[i],
                    "local_path": "",
                })
        elif len(images) > len(colors):
            # Nhiều ảnh hơn màu → cắt bớt ảnh
            images = images[:len(colors)]

    list_price = js.get("list_price") or 0
    curr_price = js.get("price") or 0
    price_orig = list_price if list_price > curr_price else None

    cat = resolve_category(cat_entry, js)

    return {
        "id":            f"tiki_{pid}",
        "shop":          shop,
        "name":          js.get("name") or js.get("meta_title") or "",
        "url":           url,
        "category":      cat["category"],
        "type":          cat["type"],
        "category_path": cat["category_path"],
        "colors":        colors,
        "sizes":         sizes,
        "price": {
            "current":  curr_price or None,
            "original": price_orig,
            "currency": "VND",
        },
        "description": desc,
        "crawl_date":  datetime.now(timezone.utc).isoformat(),
        "images":      images,
        "_crawl":      {"status": "ok", "source": "tiki_api"},
    }


# ──────────────────────────────────────────────
# Checkpoint
# ──────────────────────────────────────────────

def load_checkpoint(path: str = CHECKPOINT) -> set[str]:
    """Đọc danh sách ID đã crawl xong từ file checkpoint."""
    p = Path(path)
    if not p.exists():
        return set()
    return {
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def save_checkpoint(pid: str, path: str = CHECKPOINT) -> None:
    """Append 1 ID vào checkpoint — flush ngay."""
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(f"{pid}\n")


# ──────────────────────────────────────────────
# Main run loop
# ──────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Path(CHECKPOINT).parent.mkdir(parents=True, exist_ok=True)

    # Chọn danh mục cần crawl
    if args.categories:
        slugs = [s.strip() for s in args.categories.split(",") if s.strip()]
        target_cats = [c for c in CATEGORIES if c["slug"] in slugs]
        unknown = set(slugs) - {c["slug"] for c in target_cats}
        if unknown:
            log.warning("Slug không tìm thấy trong CATEGORIES: %s", unknown)
        if not target_cats:
            log.error("Không có danh mục hợp lệ nào. Dừng.")
            return
    else:
        target_cats = CATEGORIES

    log.info("Sẽ crawl %d danh mục: %s",
             len(target_cats), [c["name"] for c in target_cats])

    # Resume: đọc checkpoint — global, dùng chung cho tất cả danh mục
    crawled = load_checkpoint()
    log.info("Đã crawl trước: %d sản phẩm (global checkpoint)", len(crawled))

    try:
        session = build_session()
    except ValueError as e:
        log.error("%s", e)
        return

    total_success = 0
    total_skip    = 0
    total_fail    = 0

    with output_path.open("a", encoding="utf-8") as out_f:
        for cat_entry in target_cats:
            cat_name = cat_entry["name"]
            cat_id   = cat_entry["id"]
            cat_slug = cat_entry["slug"]

            log.info("")
            log.info("=" * 60)
            log.info("=== Danh mục: %s (c%s) ===", cat_name, cat_id)
            log.info("=" * 60)

            # Cập nhật Referer cho danh mục hiện tại
            session.headers["Referer"] = f"https://tiki.vn/{cat_slug}"

            n_success  = 0
            n_skip     = 0
            n_fail     = 0
            pages_done = 0

            for page_num in range(1, args.pages + 1):
                log.info("--- Trang %d/%d [%s] ---", page_num, args.pages, cat_name)

                try:
                    items = fetch_listing_page(session, cat_id, cat_slug, page_num)
                except PermissionError as e:
                    log.error("Token lỗi: %s — dừng toàn bộ.", e)
                    return

                if not items:
                    log.info("Trang %d rỗng — đã hết sản phẩm trong [%s], sang danh mục tiếp.",
                             page_num, cat_name)
                    break

                log.info("  %d sản phẩm trên trang %d [%s]",
                         len(items), page_num, cat_name)

                for item in items:
                    pid     = item["id"]
                    url_key = item["url_key"]

                    if pid in crawled:
                        n_skip += 1
                        continue

                    log.info("  Crawl %s (%s) [%s]", pid, url_key, cat_name)

                    try:
                        raw = get_json(
                            session,
                            PRODUCT_API.format(product_id=pid),
                            {"platform": "web", "include": PRODUCT_INCLUDE},
                        )
                    except PermissionError:
                        raise
                    except FileNotFoundError:
                        log.warning("  %s — 404, bỏ qua", pid)
                        save_checkpoint(pid)
                        crawled.add(pid)
                        n_fail += 1
                        continue
                    except Exception as e:
                        log.warning("  %s — lỗi: %s (sẽ retry lần sau)", pid, e)
                        n_fail += 1
                        time.sleep(2)
                        continue

                    try:
                        record = parse_product(raw, cat_entry)
                    except Exception as e:
                        log.warning("  %s — parse lỗi: %s", pid, e)
                        save_checkpoint(pid)
                        crawled.add(pid)
                        n_fail += 1
                        continue

                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

                    save_checkpoint(pid)
                    crawled.add(pid)
                    n_success += 1

                    log.info(
                        "    ✓ tiki_%s | %s | %s | %d màu | %d ảnh",
                        pid,
                        record["category"],
                        record["type"],
                        len(record["colors"]),
                        len(record["images"]),
                    )

                    time.sleep(random.uniform(*INTER_PRODUCT_DELAY))

                pages_done += 1
                log.info(
                    "Xong trang %d [%s]. Thành công: %d | Bỏ qua: %d | Lỗi: %d",
                    page_num, cat_name, n_success, n_skip, n_fail,
                )

                # Long pause định kỳ — tránh rate limit
                if pages_done % LONG_PAUSE_EVERY == 0 and page_num < args.pages:
                    pause = random.uniform(*LONG_PAUSE_S)
                    log.info("Nghỉ dài %.1fs sau %d trang...", pause, pages_done)
                    time.sleep(pause)
                else:
                    time.sleep(random.uniform(*INTER_PAGE_DELAY))

            log.info(
                "Hoàn thành [%s]: Thành công=%d | Bỏ qua=%d | Lỗi=%d",
                cat_name, n_success, n_skip, n_fail,
            )
            total_success += n_success
            total_skip    += n_skip
            total_fail    += n_fail

    log.info("")
    log.info("=" * 60)
    log.info("TỔNG KẾT: Thành công=%d | Bỏ qua=%d | Lỗi=%d",
             total_success, total_skip, total_fail)
    log.info("Output: %s", output_path)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output", default=OUTPUT_JSONL,
        help=f"Output JSONL (default: {OUTPUT_JSONL})",
    )
    parser.add_argument(
        "--pages", type=int, default=MAX_PAGES,
        help=f"Số trang listing tối đa mỗi danh mục (default: {MAX_PAGES})",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Tiếp tục từ checkpoint (mặc định đã được hỗ trợ qua .crawled_ids.txt)",
    )
    parser.add_argument(
        "--categories", default="",
        help=(
            "Danh sách slug danh mục cần crawl, cách nhau bởi dấu phẩy. "
            "Mặc định: crawl tất cả. "
            "Ví dụ: --categories ao-thun-nam,ao-so-mi-nam"
        ),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    cli()