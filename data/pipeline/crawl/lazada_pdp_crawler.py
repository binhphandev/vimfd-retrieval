"""Crawl PDP data and color-specific images from a Lazada catalog CSV.

Reads catalog.csv (from lazada_listing_crawler.py), visits each product page,
extracts name, price, description, colors, sizes, images, and writes JSONL.

Captcha handling:
- Interactive (--show-browser): waits for manual solve, then reloads.
- Unattended (--unattended): all workers pause together, wait a cooldown
  (doubling each time, capped at 15 min), close+reopen their tab, retry.
  Stops after --max-cooldowns consecutive failures — rerun with --resume.

Usage:
    python lazada_pdp_crawler.py --input catalog.csv --show-browser --male-only
    python lazada_pdp_crawler.py --input catalog.csv --unattended --workers 2 --resume
    python lazada_pdp_crawler.py --input catalog.csv --unattended --per-category 200 --resume
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import random
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from playwright.async_api import BrowserContext, Page, async_playwright

from lazada_common import (
    CaptchaBlocked, extract_item_id, has_vietnamese,
    handle_captcha, is_captcha,
)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
PAGE_RESET_EVERY         = 50
PROFILE_DIR              = "./lazada_profile"
INTER_PRODUCT_DELAY_MS   = (2_000, 5_000)
LONG_PAUSE_EVERY         = 20
LONG_PAUSE_MS            = (10_000, 20_000)
INTER_COLOR_DELAY_MS     = (500, 1_000)
IMAGE_CHANGE_TIMEOUT_MS  = 2_500
SKU_BLOCK_TIMEOUT_MS     = 15_000
FALLBACK_H1_TIMEOUT_MS   = 10_000
MIN_IMAGE_WIDTH_PX       = 80
PAGE_LOAD_TIMEOUT_MS     = 45_000
BLOCK_LOG_FILE           = "blocked_log.csv"

# Size values that are placeholders, not real measurements
_MEANINGLESS_SIZES = frozenset({
    "int", "one size", "free size", "freesize", "universal", "os", "none",
})

# Regex to parse sizes from product name when SKU data has none
_SIZE_FROM_NAME_RE = re.compile(
    r"\b(XS|S|M|L|XL|2XL|3XL|4XL|5XL|XXL|XXXL|XXXXL|[3-9]XL|\d{2,3})\b"
)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Exception types
# ──────────────────────────────────────────────

class ProductUnavailable(Exception):
    """Product page no longer exists on Lazada."""


class PageReopen(Exception):
    """Worker must close its tab and open a fresh one (after unattended cooldown)."""


class ProductFilteredOut(Exception):
    """Product dropped by --male-only or --vi-only filters."""


# ──────────────────────────────────────────────
# Gender filter (--male-only)
# ──────────────────────────────────────────────

_FEMALE_KW = [
    "nữ", "nu", "phụ nữ", "phu nu", "con gái", "con gai",
    "lady", "ladies", "women", "woman", "female", "girl", "girls",
]
_MALE_KW = [
    "nam", "đàn ông", "dan ong", "men", "man", "male", "boy", "boys",
]
_UNISEX_KW = [
    "unisex", "cặp đôi", "cap doi", "couple",
    "nam nữ", "nam nu", "nữ nam", "nu nam",
]


def _tokens(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    return " ".join(re.findall(r"\w+", t))


def _kw_in(tokens: str, kws: list[str]) -> bool:
    padded = f" {tokens} "
    return any(f" {k} " in padded for k in kws)


def is_male_product(name: str) -> bool:
    """Return False only when the name has a female signal and no male/unisex signal."""
    t = _tokens(name)
    if not t or not _kw_in(t, _FEMALE_KW):
        return True
    return _kw_in(t, _MALE_KW) or _kw_in(t, _UNISEX_KW)


# ──────────────────────────────────────────────
# Unattended captcha gate (shared across workers)
# ──────────────────────────────────────────────

_UNATTENDED    = False
_COOLDOWN_S    = 120.0
_COOLDOWN_MAX_S = 900.0
_MAX_COOLDOWNS = 5

CAPTCHA_WAIT_S = 300


class _Gate:
    def __init__(self) -> None:
        self.resume    = asyncio.Event()
        self.resume.set()
        self.cooldowns = 0
        self.ok_streak = 0
        self.slowdown  = 1.0
        self.failed    = False


_GATE: _Gate | None = None


async def _pause_all_workers(page: Page) -> bool:
    """Block all workers until the captcha is handled. Returns True → caller should reload."""
    g = _GATE
    if not g.resume.is_set():           # another worker is already handling it
        await g.resume.wait()
        if g.failed:
            raise CaptchaBlocked("Captcha gate failed — stopping (use --resume).")
        return True
    g.resume.clear()
    try:
        if not _UNATTENDED:
            # Manual solve — wait for human
            log.warning("CAPTCHA — solve it in the browser (up to %ds)...", CAPTCHA_WAIT_S)
            for _ in range(max(1, CAPTCHA_WAIT_S // 3)):
                await page.wait_for_timeout(3000)
                if not await is_captcha(page):
                    log.info("Captcha cleared.")
                    await page.wait_for_timeout(random.randint(2000, 4000))
                    return True
            g.failed = True
            raise CaptchaBlocked("Captcha not solved within the time limit.")

        # Unattended cooldown
        if g.cooldowns >= _MAX_COOLDOWNS:
            g.failed = True
            raise CaptchaBlocked(
                f"Captcha after {g.cooldowns} cooldowns — stopping. Rerun with --resume."
            )
        wait_s = min(_COOLDOWN_S * (2 ** g.cooldowns), _COOLDOWN_MAX_S)
        g.cooldowns += 1
        g.ok_streak  = 0
        g.slowdown   = min(g.slowdown * 1.5, 4.0)
        log.warning("Captcha — pausing ALL workers %.1f min (cooldown %d/%d); "
                    "inter-product delay now x%.1f.",
                    wait_s / 60, g.cooldowns, _MAX_COOLDOWNS, g.slowdown)
        await asyncio.sleep(wait_s)
        return True
    finally:
        g.resume.set()


async def _handle_captcha(page: Page, url: str, interactive: bool) -> bool:
    """Handle captcha if present. True → reloaded; False → no captcha."""
    from lazada_common import _BLOCK_TEXT_MARKERS, _CAPTCHA_HTML_MARKERS
    try:
        html = (await page.content()).lower()
    except Exception:
        html = ""

    has_block = any(m in html for m in _BLOCK_TEXT_MARKERS)
    has_slider = "nc_1_n1z" in html or "baxia-punish" in html
    if has_block and not has_slider:
        raise CaptchaBlocked(
            "IP blocked ('unusual traffic', no slider). Wait several hours, then --resume."
        )

    if not await is_captcha(page):
        return False

    if not interactive and not _UNATTENDED:
        raise CaptchaBlocked(
            "Captcha in headless mode. Use --show-browser or --unattended."
        )

    handled = await _pause_all_workers(page)
    if not handled:
        return False

    if _UNATTENDED:
        raise PageReopen("cooldown done — reopening tab")

    # Interactive: reload the original URL
    await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_LOAD_TIMEOUT_MS)
    if await is_captcha(page):
        raise CaptchaBlocked("Captcha reappeared immediately after solving.")
    return True


# ──────────────────────────────────────────────
# Catalog row helpers
# ──────────────────────────────────────────────

def _value(row: dict, *names: str, default: str = "") -> str:
    for name in names:
        v = row.get(name)
        if v is not None and str(v).strip():
            return str(v).strip()
    return default


def _item_id(row: dict) -> str:
    raw = _value(row, "itemId", "ID", "id", "product_id")
    if not raw:
        url = _value(row, "url", "Link")
        m = re.search(r"-i(\d+)(?:\.html|/|$)", url)
        raw = m.group(1) if m else ""
    return raw.removeprefix("lazada_")


def _parse_price(raw: str) -> float | None:
    digits = re.sub(r"[^\d]", "", raw or "")
    return float(digits) if digits else None


# ──────────────────────────────────────────────
# Category mapping (listing category_id → group)
# ──────────────────────────────────────────────

_CATEGORY_TABLE = [
    ("ao-phong-ba-lo",    "Áo phông & Áo ba lỗ",   "áo"),
    ("ao-so-mi",          "Áo sơ mi",               "áo"),
    ("ao-polo",           "Áo polo",                "áo"),
    ("ao-khoac-nhe",      "Áo khoác nhẹ",           "áo"),
    ("ao-khoac-bomber",   "Áo khoác bomber",        "áo"),
    ("hoodie-sweatshirt", "Áo hoodie & Sweatshirt", "áo"),
    ("quan-jeans",        "Quần jeans",             "quần"),
    ("quan-ngan",         "Quần shorts",            "quần"),
    ("quan",              "Quần dài",               "quần"),
    ("giay-sneaker",      "Giày sneaker",           "giày"),
    ("giay-chay-bo",      "Giày chạy bộ",           "giày"),
    ("dep-xo-ngon",       "Dép xỏ ngón",            "giày"),
    ("giay-cong-so",      "Giày công sở",           "giày"),
    ("ba-lo",             "Ba lô nam",              "phụ kiện"),
    ("tui-deo-cheo",      "Túi đeo chéo & đeo vai", "phụ kiện"),
    ("vi-nam",            "Ví nam",                 "phụ kiện"),
    ("that-lung",         "Thắt lưng",              "phụ kiện"),
    ("mat-kinh",          "Mắt kính",               "phụ kiện"),
]

_GROUP_BY_ID   = {cid: grp  for cid, _, grp  in _CATEGORY_TABLE}
_NAME_BY_ID    = {cid: name for cid, name, _ in _CATEGORY_TABLE}
_GROUP_BY_NAME = {
    unicodedata.normalize("NFC", name).strip().casefold(): grp
    for _, name, grp in _CATEGORY_TABLE
}


def _category_fields(row: dict) -> tuple[str, str]:
    cat_id    = _value(row, "category_id")
    type_name = _value(row, "category") or _NAME_BY_ID.get(cat_id, "")
    group     = _GROUP_BY_ID.get(cat_id) or _GROUP_BY_NAME.get(
        unicodedata.normalize("NFC", type_name).strip().casefold(), ""
    )
    return group, type_name


# ──────────────────────────────────────────────
# Page extraction helpers
# ──────────────────────────────────────────────

async def _first_text(page: Page, selectors: list[str],
                      timeout: int = 2000) -> str | None:
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if await loc.count():
                text = (await loc.inner_text(timeout=timeout)).strip()
                if text:
                    return text
        except Exception:
            continue
    return None


async def _full_description(page: Page) -> str:
    """Extract product description. Scrolls into view first to trigger lazy-load."""
    # Scroll to lower part of page where description usually lives
    try:
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight * 0.6)")
        await page.wait_for_timeout(800)
    except Exception:
        pass

    # Click "Xem thêm" / "See more" if present
    for label in ("Xem thêm", "See more", "Show more", "Xem thêm chi tiết"):
        try:
            ctrl = page.get_by_text(label, exact=True).last
            if await ctrl.count() and await ctrl.is_visible():
                await ctrl.click(timeout=800)
                await page.wait_for_timeout(200)
        except Exception:
            continue

    return (
        await _first_text(page, [
            ".pdp-product-desc",
            "#module_product_detail .html-content",
            "#module_product_detail",
            ".html-content",
            "[class*='description'] .html-content",
            "[class*='detail'] .html-content",
        ], timeout=3000)
    ) or ""


def _abs_url(src: str | None) -> str | None:
    src = (src or "").strip()
    if src.startswith("//"):
        return "https:" + src
    return src if src.startswith("http") else None


_THUMB_RE = re.compile(r"^(.*?\.(?:jpe?g|png|webp))_\d+x\d+[^/]*$", re.I)


def _full_size_url(url: str | None) -> str | None:
    """Strip Lazada thumbnail suffix (e.g. _80x80q80.jpg) to get full-size image."""
    url = _abs_url(url)
    if not url:
        return None
    m = _THUMB_RE.match(url)
    return m.group(1) if m else url


async def _main_image_url(page: Page) -> str | None:
    """Find the largest visible product image URL on the page."""
    for selector in [".pdp-mod-common-image img", ".pdp-product-detail img"]:
        imgs = page.locator(selector)
        count = await imgs.count()
        for i in range(count):
            img = imgs.nth(i)
            try:
                box = await img.bounding_box()
                if not box or box["width"] < MIN_IMAGE_WIDTH_PX:
                    continue
                if not await img.is_visible():
                    continue
                for attr in ("src", "data-src", "data-lazy-src"):
                    src = _abs_url(await img.get_attribute(attr))
                    if src:
                        return src
            except Exception:
                continue
    # og:image fallback
    try:
        og = page.locator('meta[property="og:image"]').first
        if await og.count():
            return _abs_url(await og.get_attribute("content", timeout=800))
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────
# SKU JSON extraction (primary source for colors, sizes, price)
# ──────────────────────────────────────────────

_COLOR_NAME_RE = re.compile(r"màu|color|colour", re.I)
_SIZE_NAME_RE  = re.compile(r"\bsize\b|kích|cỡ", re.I)


def _extract_json_after(text: str, key: str):
    """Parse the JSON object/array that follows `"key":` in text."""
    for m in re.finditer(r'"%s"\s*:\s*' % re.escape(key), text):
        start = m.end()
        if start >= len(text) or text[start] not in "{[":
            continue
        open_c  = text[start]
        close_c = "}" if open_c == "{" else "]"
        depth, in_str, esc = 0, False, False
        for j in range(start, len(text)):
            c = text[j]
            if in_str:
                esc = (c == "\\" and not esc)
                if not esc and c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == open_c:
                depth += 1
            elif c == close_c:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:j + 1])
                    except ValueError:
                        break
    return None


async def _read_sku_data(page: Page) -> dict | None:
    """Return {'skuBase': ..., 'skuInfos': ...} from the page JS, or None."""
    # Primary: window.__moduleData__
    try:
        data = await page.evaluate("""() => {
            const f = window.__moduleData__?.data?.root?.fields;
            if (f && f.skuBase) return {skuBase: f.skuBase, skuInfos: f.skuInfos ?? null};
            return null;
        }""")
        if data and data.get("skuBase"):
            return data
    except Exception:
        pass
    # Fallback: parse raw HTML
    try:
        html = await page.content()
    except Exception:
        return None
    sku_base = _extract_json_after(html, "skuBase")
    if not isinstance(sku_base, dict):
        return None
    return {"skuBase": sku_base, "skuInfos": _extract_json_after(html, "skuInfos")}


# ──────────────────────────────────────────────
# Price extraction
# ──────────────────────────────────────────────

def _to_number(x) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if re.fullmatch(r"\d+(\.\d+)?", s):
            return float(s)
        return _parse_price(s)
    return None


def _money(node) -> float | None:
    if not isinstance(node, dict):
        return None
    val = _to_number(node.get("value"))
    return val if val is not None else _to_number(node.get("text"))


def _price_from_sku(data: dict | None) -> tuple[float | None, float | None]:
    """(sale_price, original_price) from skuInfos — lowest sale price across all SKUs."""
    infos = (data or {}).get("skuInfos")
    if not isinstance(infos, dict):
        return None, None
    best_cur = best_orig = None
    for info in infos.values():
        if not isinstance(info, dict):
            continue
        price = info.get("price") or {}
        cur  = _money(price.get("salePrice"))
        orig = _money(price.get("originalPrice"))
        if cur is not None and (best_cur is None or cur < best_cur):
            best_cur  = cur
            best_orig = orig
    return best_cur, best_orig


async def _price_from_js(page: Page) -> tuple[float | None, float | None]:
    """Read price directly from the page's JS model (catches non-skuInfos layouts)."""
    try:
        result = await page.evaluate("""() => {
            const f = window.__moduleData__?.data?.root?.fields;
            if (!f) return null;
            const p = f.price || {};
            return {
                cur:  p.salePrice?.value  ?? p.price?.value  ?? null,
                orig: p.originalPrice?.value ?? null,
            };
        }""")
        if result:
            return result.get("cur"), result.get("orig")
    except Exception:
        pass
    return None, None


async def _price_from_dom(page: Page) -> tuple[float | None, float | None]:
    """DOM fallback — tries multiple known Lazada price selectors."""
    cur_text = await _first_text(page, [
        # Lazada VN 2024-2025 UI
        ".pdp-price_type_normal",
        ".pdp-v2-product-price-content-salePrice-amount",
        "[class*='pdp-price'] [class*='sale']",
        # Generic price block
        ".pdp-product-price .pdp-price",
    ])
    orig_text = await _first_text(page, [
        ".pdp-price_type_deleted",
        ".pdp-v2-product-price-content-originalPrice-amount",
        "[class*='pdp-price'] [class*='origin'], [class*='pdp-price'] [class*='deleted']",
        ".origin-block .pdp-price",
    ])
    return _parse_price(cur_text or ""), _parse_price(orig_text or "")


async def _extract_price(page: Page, sku_data: dict | None,
                         row: dict) -> tuple[float | None, float | None]:
    """Try skuInfos → JS model → DOM → catalog CSV, in order."""
    cur, orig = _price_from_sku(sku_data)
    if cur is not None:
        return cur, orig
    cur, orig = await _price_from_js(page)
    if cur is not None:
        return cur, orig
    cur, orig = await _price_from_dom(page)
    if cur is not None:
        return cur, orig
    # Last resort: use whatever is in the catalog CSV
    cur  = _parse_price(_value(row, "price", "Giá hiển thị", "Giá"))
    orig = _parse_price(_value(row, "original_price", "Giá gốc"))
    return cur, orig


# ──────────────────────────────────────────────
# Variants: colors, images, sizes
# ──────────────────────────────────────────────

def _extract_variants_from_sku(
    data: dict | None, name: str = ""
) -> tuple[list[str], list[dict], list[str]]:
    """
    Returns (colors, images, sizes) from skuBase JSON.
    - Filters out meaningless size values ('Int', 'Free Size', …)
    - Falls back to parsing sizes from the product name when SKU has none
    """
    base  = (data or {}).get("skuBase") or {}
    infos = (data or {}).get("skuInfos")
    props = [p for p in (base.get("properties") or []) if isinstance(p, dict)]

    # Identify color and size properties
    color_prop = next(
        (p for p in props if _COLOR_NAME_RE.search(str(p.get("name", "")))), None
    )
    size_prop = next(
        (p for p in props
         if p is not color_prop and _SIZE_NAME_RE.search(str(p.get("name", "")))), None
    )
    # If color prop not found by name, pick the one whose values carry images
    if color_prop is None:
        color_prop = next(
            (p for p in props if p is not size_prop
             and any(v.get("image") for v in (p.get("values") or []))), None
        )

    # Stock status per (propId, variantId)
    def in_stock(pid, vid) -> bool | None:
        skus = base.get("skus") or []
        if not isinstance(infos, dict) or not skus:
            return None
        seen = avail = False
        prop_key = f"{pid}:{vid}"
        for s in skus:
            prop_path = str(s.get("propPath", ""))
            if prop_key not in prop_path.split(";"):
                continue
            try:
                stock = int((infos.get(str(s.get("skuId"))) or {}).get("stock", 0))
                seen  = True
                avail = avail or stock > 0
            except (TypeError, ValueError):
                continue
        return avail if seen else None

    colors: list[str] = []
    images: list[dict] = []
    if color_prop:
        for pos, v in enumerate(color_prop.get("values") or [], 1):
            color_name = " ".join(str(v.get("name") or "").split()) or f"Color {pos}"
            colors.append(color_name)
            images.append({
                "url":        _full_size_url(v.get("image")),
                "position":   pos,
                "alt":        color_name,
                "local_path": None,
                "in_stock":   in_stock(color_prop.get("pid"), v.get("vid")),
            })

    sizes: list[str] = []
    if size_prop:
        for v in size_prop.get("values") or []:
            s = " ".join(str(v.get("name") or "").split())
            if s and s.lower() not in _MEANINGLESS_SIZES and s not in sizes:
                sizes.append(s)

    # If still no sizes, try to parse from the product name (e.g. "S M L XL")
    if not sizes and name:
        sizes = list(dict.fromkeys(
            m.upper() for m in _SIZE_FROM_NAME_RE.findall(name)
        ))

    return colors, images, sizes


async def _fallback_image(page: Page) -> list[dict]:
    """Single-entry image list from the main product image (last resort)."""
    url = await _main_image_url(page)
    if not url:
        return []
    return [{"url": url, "position": 1, "alt": None, "local_path": None, "in_stock": None}]


# ──────────────────────────────────────────────
# Unavailable page detection
# ──────────────────────────────────────────────

_UNAVAILABLE_MARKERS = (
    "sản phẩm không còn",
    "sản phẩm không tồn tại",
    "product not found",
    "this item is no longer available",
    "không tìm thấy sản phẩm",
)


async def _wait_for_pdp(page: Page, url: str, interactive: bool) -> None:
    """Wait for the product page to load. Handles captchas and detects removed products."""
    for _ in range(2):
        try:
            await page.locator(".pdp-block__skus, .sku-selector").wait_for(
                timeout=SKU_BLOCK_TIMEOUT_MS
            )
            return
        except Exception:
            if await _handle_captcha(page, url, interactive):
                continue
            break

    # No SKU block — maybe a simple product (no variants). Try h1.
    try:
        await page.locator("h1").first.wait_for(timeout=FALLBACK_H1_TIMEOUT_MS)
        return
    except Exception:
        pass

    # Check if Lazada shows a "product removed" page
    try:
        html = (await page.content()).lower()
        if any(m in html for m in _UNAVAILABLE_MARKERS):
            raise ProductUnavailable("Product no longer available on Lazada.")
    except ProductUnavailable:
        raise
    except Exception:
        pass


# ──────────────────────────────────────────────
# Single product crawl
# ──────────────────────────────────────────────

async def _crawl_one(page: Page, row: dict, interactive: bool,
                     male_only: bool = False, vi_only: bool = False) -> dict:
    pid = _item_id(row)
    url = _value(row, "url", "Link")
    if not pid or not url:
        raise ValueError("Row missing itemId or url")

    await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_LOAD_TIMEOUT_MS)
    await _handle_captcha(page, url, interactive)
    await _wait_for_pdp(page, url, interactive)
    await page.wait_for_timeout(500)

    name = await _first_text(page, [
        "h1.pdp-mod-product-badge-title",
        "h1[class*='title']",
        "h1",
    ])

    # Apply filters early (before the expensive extraction steps)
    if male_only and name and not is_male_product(name):
        raise ProductFilteredOut(f"Female product: {name!r}")
    if vi_only and name and not has_vietnamese(name):
        raise ProductFilteredOut(f"Non-Vietnamese name: {name!r}")

    description = await _full_description(page)
    sku_data    = await _read_sku_data(page)

    colors, images, sizes = _extract_variants_from_sku(sku_data, name or "")
    # If color images are all missing, grab the main product image
    if not any(img.get("url") for img in images):
        images = await _fallback_image(page)

    price_cur, price_orig = await _extract_price(page, sku_data, row)

    warnings: list[str] = []
    if not sku_data:
        warnings.append("sku_json_missing")
    if price_cur is None:
        warnings.append("price_missing")
    if not description:
        warnings.append("description_empty")

    category, type_name = _category_fields(row)

    return {
        "id":          f"lazada_{pid}",
        "shop":        "lazada",
        "name":        name or _value(row, "name"),
        "url":         url,
        "category":    category,
        "type":        type_name,
        "colors":      colors,
        "sizes":       sizes,
        "price":       {
            "current":  price_cur,
            "original": price_orig,
            "currency": "VND",
        },
        "description": description,
        "crawl_date":  datetime.now(timezone.utc).isoformat(),
        "images":      images,
        "_crawl":      {
            "status":   "ok",
            "source":   "pdp_json" if sku_data else "pdp_dom",
            "warnings": warnings,
        },
    }


async def crawl_product(page: Page, row: dict, interactive: bool,
                        male_only: bool = False, vi_only: bool = False) -> dict:
    """Crawl one product, with one retry if a captcha overlay was the real cause."""
    url = _value(row, "url", "Link")
    for attempt in (1, 2):
        try:
            return await _crawl_one(page, row, interactive, male_only, vi_only)
        except (CaptchaBlocked, PageReopen, ProductUnavailable, ProductFilteredOut):
            raise
        except Exception:
            if not await is_captcha(page):
                raise
            if attempt == 2:
                raise CaptchaBlocked("Captcha reappeared while crawling the product.")
            await _handle_captcha(page, url, interactive)


# ──────────────────────────────────────────────
# Stratified sample (--per-category)
# ──────────────────────────────────────────────

def _sample_per_category(candidates: list[tuple[int, dict]],
                         n: int, seed: int) -> list[tuple[int, dict]]:
    """Up to `n` rows per category, then shuffled. Deterministic: same CSV+n+seed → same set."""
    by_cat: dict[str, list] = {}
    for item in candidates:
        key = _value(item[1], "category_id", "category")
        by_cat.setdefault(key, []).append(item)
    rng = random.Random(seed)
    picked: list[tuple[int, dict]] = []
    for key in sorted(by_cat):
        items = by_cat[key]
        rng.shuffle(items)
        picked.extend(items[:n])
    rng.shuffle(picked)
    return picked


# ──────────────────────────────────────────────
# Block log
# ──────────────────────────────────────────────

def _log_block(item_id: str, reason: str) -> None:
    p = Path(BLOCK_LOG_FILE)
    new = not p.exists()
    with p.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "item_id", "reason"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), item_id, reason])


# ──────────────────────────────────────────────
# Main run loop
# ──────────────────────────────────────────────

async def run(args: argparse.Namespace) -> None:
    global _GATE, _UNATTENDED, _COOLDOWN_S, _MAX_COOLDOWNS
    _GATE          = _Gate()
    _UNATTENDED    = args.unattended
    _COOLDOWN_S    = args.cooldown_min * 60
    _MAX_COOLDOWNS = args.max_cooldowns

    input_path  = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: collect already-finished IDs
    done: set[str] = set()
    if args.resume and output_path.exists():
        with output_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("_crawl", {}).get("status") in ("ok", "unavailable", "filtered"):
                        done.add(rec["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
        log.info("Resuming — %d already done/unavailable/filtered.", len(done))

    with input_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    log.info("Loaded %d rows from %s.", len(rows), input_path)

    interactive = args.show_browser or bool(args.cdp_url)

    async with async_playwright() as pw:
        if args.cdp_url:
            browser = await pw.chromium.connect_over_cdp(args.cdp_url)
            context = (browser.contexts[0] if browser.contexts
                       else await browser.new_context())
            log.info("Attached to Chrome at %s.", args.cdp_url)
        else:
            context = await pw.chromium.launch_persistent_context(
                user_data_dir=args.profile_dir,
                channel="chrome" if args.chrome else None,
                headless=not args.show_browser,
                locale="vi-VN",
                timezone_id="Asia/Ho_Chi_Minh",
            )

        # Build work queue
        candidates: list[tuple[int, dict]] = []
        skipped_vi = skipped_gender = 0
        for i, row in enumerate(rows, 1):
            if not _item_id(row):
                continue
            name_csv = _value(row, "name")
            if args.vi_only and name_csv and not has_vietnamese(name_csv):
                skipped_vi += 1
                continue
            if args.male_only and name_csv and not is_male_product(name_csv):
                skipped_gender += 1
                continue
            candidates.append((i, row))

        pool = len(candidates)
        if args.per_category > 0:
            candidates = _sample_per_category(candidates, args.per_category, args.seed)
            log.info("--per-category %d: sampled %d / %d eligible.",
                     args.per_category, len(candidates), pool)

        queue: asyncio.Queue[tuple[int, dict]] = asyncio.Queue()
        for i, row in candidates:
            if f"lazada_{_item_id(row)}" not in done:
                await queue.put((i, row))

        total_queued = queue.qsize()
        log.info("%d to crawl (%d done, %d skipped vi-only, %d skipped female).",
                 total_queued, len(candidates) - total_queued, skipped_vi, skipped_gender)

        write_lock = asyncio.Lock()
        is_running = asyncio.Event()
        is_running.set()
        stats = {"ok": 0, "unavailable": 0, "filtered": 0, "error": 0}

        write_mode = "a" if args.resume else "w"
        out_file   = output_path.open(write_mode, encoding="utf-8")

        async def worker(wid: int) -> None:
            page = await context.new_page()
            await page.set_viewport_size({
                "width":  random.randint(1280, 1440),
                "height": random.randint(800, 900),
            })
            products_done = 0

            while True:
                await _GATE.resume.wait()
                if not is_running.is_set():
                    break
                try:
                    global_idx, row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

                pid     = _item_id(row)
                full_id = f"lazada_{pid}"

                # Periodic page reset to avoid memory / stale-state issues
                if products_done > 0 and products_done % PAGE_RESET_EVERY == 0:
                    log.info("[W%d] Resetting page after %d products.", wid, products_done)
                    await page.close()
                    page = await context.new_page()

                record = None
                status = "error"
                try:
                    for _ in range(_MAX_COOLDOWNS + 2):
                        try:
                            record = await crawl_product(
                                page, row, interactive, args.male_only, args.vi_only
                            )
                            status = "ok"
                            break
                        except PageReopen:
                            log.info("[W%d] Reopening tab, retrying %s.", wid, full_id)
                            try:
                                await page.close()
                            except Exception:
                                pass
                            await asyncio.sleep(random.uniform(2, 5))
                            page = await context.new_page()
                    else:
                        raise CaptchaBlocked("Captcha kept coming after tab reopens.")

                    # Count healthy streak to slowly relax slowdown
                    if _GATE.resume.is_set():
                        _GATE.ok_streak += 1
                        if _GATE.ok_streak >= 5:
                            _GATE.cooldowns = 0
                            _GATE.slowdown  = max(1.0, _GATE.slowdown * 0.97)

                except CaptchaBlocked as e:
                    is_running.clear()
                    _log_block(pid, str(e))
                    log.error("[W%d] BLOCKED [%d/%d] %s: %s",
                              wid, global_idx, len(rows), full_id, e)
                    queue.task_done()
                    break

                except ProductUnavailable as e:
                    log.info("[W%d] [%d/%d] %s — unavailable: %s",
                             wid, global_idx, len(rows), full_id, e)
                    record = {
                        "id": full_id, "shop": "lazada",
                        "url": _value(row, "url", "Link"),
                        "_crawl": {"status": "unavailable", "errors": [str(e)]},
                    }
                    status = "unavailable"

                except ProductFilteredOut as e:
                    log.info("[W%d] [%d/%d] %s — filtered: %s",
                             wid, global_idx, len(rows), full_id, e)
                    record = {
                        "id": full_id, "shop": "lazada",
                        "url": _value(row, "url", "Link"),
                        "_crawl": {"status": "filtered", "errors": [str(e)]},
                    }
                    status = "filtered"

                except Exception as e:
                    log.error("[W%d] [%d/%d] %s — %s: %s",
                              wid, global_idx, len(rows), full_id, type(e).__name__, e)
                    record = {
                        "id": full_id, "shop": "lazada",
                        "url": _value(row, "url", "Link"),
                        "_crawl": {
                            "status": "error",
                            "errors": [f"{type(e).__name__}: {e}"],
                        },
                    }

                if record:
                    async with write_lock:
                        out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_file.flush()
                        done.add(full_id)
                        stats[status] += 1

                    log.info("[W%d] [%d/%d] %s — %s (%d colors, %d images)",
                             wid, global_idx, len(rows), full_id, status,
                             len(record.get("colors", [])),
                             len(record.get("images", [])))

                products_done += 1
                queue.task_done()

                # Anti-bot delay
                slow = _GATE.slowdown
                if products_done % LONG_PAUSE_EVERY == 0:
                    pause = int(random.randint(*LONG_PAUSE_MS) * slow)
                    log.info("[W%d] Long pause: %.1fs", wid, pause / 1000)
                    await page.wait_for_timeout(pause)
                else:
                    await page.wait_for_timeout(
                        int(random.randint(*INTER_PRODUCT_DELAY_MS) * slow))

            await page.close()

        try:
            await asyncio.gather(*[worker(i) for i in range(args.workers)])
        finally:
            out_file.close()
            if not args.cdp_url:
                await context.close()

    if not is_running.is_set():
        log.error(
            "Stopped by captcha. Data in %s. Wait 30+ min then rerun with --resume.",
            output_path,
        )
    else:
        log.info("Done. ok=%d unavailable=%d filtered=%d error=%d",
                 stats["ok"], stats["unavailable"], stats["filtered"], stats["error"])


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",   required=True,
                        help="catalog.csv from lazada_listing_crawler.py")
    parser.add_argument("--output",  default="data/raw/lazada_products.jsonl")
    parser.add_argument("--show-browser",  action="store_true",
                        help="Visible browser window — required for manual captcha solving")
    parser.add_argument("--resume",        action="store_true",
                        help="Append to existing output, skip already-done products")
    parser.add_argument("--vi-only",       action="store_true",
                        help="Skip products whose PDP name has no Vietnamese diacritics")
    parser.add_argument("--male-only",     action="store_true",
                        help="Skip products whose name signals women's items")
    parser.add_argument("--per-category",  type=int, default=0,
                        help="Max products per category (0 = all). Stratified + reproducible.")
    parser.add_argument("--seed",          type=int, default=42,
                        help="Random seed for --per-category (keep same when resuming)")
    parser.add_argument("--unattended",    action="store_true",
                        help="Auto-cooldown on captcha (no manual solve needed)")
    parser.add_argument("--cooldown-min",  type=float, default=2,
                        help="First unattended cooldown in minutes (doubles each time, cap 15)")
    parser.add_argument("--max-cooldowns", type=int, default=5,
                        help="Stop after N consecutive cooldowns (default 5)")
    parser.add_argument("--workers",       type=int, default=2,
                        help="Parallel browser tabs (default 2)")
    parser.add_argument("--cdp-url",       default="",
                        help="Attach to running Chrome at http://localhost:9222")
    parser.add_argument("--chrome",        action="store_true",
                        help="Use installed Google Chrome instead of bundled Chromium")
    parser.add_argument("--profile-dir",   default=PROFILE_DIR)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    cli()