"""Crawl Lazada listing pages for men's fashion categories.

Reads lazada_categories.json, paginates through each category up to MAX_PAGES,
extracts product itemId + URL + name, and writes catalog.csv for lazada_pdp_crawler.py.

Usage:
    python lazada_listing_crawler.py --show-browser          # first run, solve captcha if needed
    python lazada_listing_crawler.py --resume --show-browser
    python lazada_listing_crawler.py --resume --max-categories 6
    python lazada_listing_crawler.py --max-pages 10
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import random
import re
import shutil
from pathlib import Path

from playwright.async_api import BrowserContext, Page, async_playwright

from lazada_common import (
    CaptchaBlocked, extract_item_id, gentle_scroll,
    handle_captcha, is_captcha, page_url, strip_spm,
)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
MAX_PAGES                = 60       # Lazada hard-caps at 60 pages per category
INTER_PAGE_DELAY_MS      = (4_000, 9_000)
INTER_CATEGORY_DELAY_MS  = (8_000, 15_000)
LONG_PAUSE_EVERY         = 4       # long break every N categories
LONG_PAUSE_MS            = (30_000, 60_000)
PAGE_LOAD_TIMEOUT_MS     = 45_000
PRODUCT_GRID_TIMEOUT_MS  = 15_000
EMPTY_PAGE_RETRIES       = 2
EMPTY_PAGE_RETRY_DELAY_MS = 20_000
EMPTY_PAGE_BACKOFF_MS    = (60_000, 120_000)
MAX_CONSECUTIVE_EMPTY    = 3       # stop category after N consecutive empty pages

PROFILE_DIR      = "./lazada_profile"
CATEGORIES_FILE  = "lazada_categories.json"
OUTPUT_CSV       = "catalog.csv"
PROGRESS_FILE    = "listing_progress.json"
BLOCK_LOG_FILE   = "blocked_log.csv"

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Categories — men's fashion only (no jewelry)
# ──────────────────────────────────────────────
DEFAULT_CATEGORIES = [
    # Tops
    {"id": "ao-phong-ba-lo",    "name": "Áo phông & Áo ba lỗ",      "url": "https://www.lazada.vn/shop-t-shirts-&-tanks/"},
    {"id": "ao-so-mi",          "name": "Áo sơ mi",                  "url": "https://www.lazada.vn/shop-mens-shirts/"},
    {"id": "ao-polo",           "name": "Áo polo",                   "url": "https://www.lazada.vn/ao-thun-polo-shirts-thoi-trang-nam/"},
    {"id": "ao-khoac-nhe",      "name": "Áo khoác nhẹ",              "url": "https://www.lazada.vn/ao-gio-co-mu-nam/"},
    {"id": "ao-khoac-bomber",   "name": "Áo khoác bomber",           "url": "https://www.lazada.vn/ao-khoac-bomber-nam/"},
    {"id": "hoodie-sweatshirt", "name": "Áo hoodie & Sweatshirt",    "url": "https://www.lazada.vn/ao-hoodie-cua-nam/"},
    # Bottoms
    {"id": "quan-jeans",        "name": "Quần jeans",                "url": "https://www.lazada.vn/shop-men-jeans/"},
    {"id": "quan-ngan",         "name": "Quần shorts",               "url": "https://www.lazada.vn/shop-mens-short/"},
    {"id": "quan",              "name": "Quần dài",                  "url": "https://www.lazada.vn/shop-mens-pants/"},
    # Shoes
    {"id": "giay-sneaker",      "name": "Giày sneaker",              "url": "https://www.lazada.vn/giay-sneaker-nam/"},
    {"id": "giay-chay-bo",      "name": "Giày chạy bộ",              "url": "https://www.lazada.vn/giay-chay-bo-cho-nam/"},
    {"id": "dep-xo-ngon",       "name": "Dép xỏ ngón",               "url": "https://www.lazada.vn/shop-mens-slides-&-flip-flops/"},
    {"id": "giay-cong-so",      "name": "Giày công sở",              "url": "https://www.lazada.vn/giay-cong-so-nam-thoi-trang/"},
    # Bags & accessories
    {"id": "ba-lo",             "name": "Ba lô nam",                 "url": "https://www.lazada.vn/ba-lo-nam/"},
    {"id": "tui-deo-cheo",      "name": "Túi đeo chéo & đeo vai",    "url": "https://www.lazada.vn/shop-men-crossbody-&-shoulder-bags/"},
    {"id": "vi-nam",            "name": "Ví nam",                    "url": "https://www.lazada.vn/vi-nam/"},
    {"id": "that-lung",         "name": "Thắt lưng",                 "url": "https://www.lazada.vn/that-lung-nu/"},
    {"id": "mat-kinh",          "name": "Mắt kính",                  "url": "https://www.lazada.vn/mat-kinh/"},
]


# ──────────────────────────────────────────────
# Product extraction from listing page
# ──────────────────────────────────────────────

_CARD_SELECTORS = [
    "div[data-tracking='product-card'] a",
    ".Bm3ON a",
    "[data-qa-locator='product-item'] a",
    ".c16H9d a",
]

_JS_EXTRACT_ANCHORS = """(sel) => Array.from(document.querySelectorAll(sel)).map(a => {
    const img = a.querySelector('img');
    return {
        href: a.href || '',
        title: (a.getAttribute('title') || (img && img.alt) || '').trim(),
    };
})"""


def _merge_rows(rows: list[dict], by_id: dict[str, dict]) -> None:
    for row in rows:
        href = row.get("href") or ""
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://www.lazada.vn" + href
        item_id = extract_item_id(href)
        if not item_id:
            continue
        name = " ".join((row.get("title") or "").split())
        if item_id not in by_id:
            clean_url = strip_spm(href)
            by_id[item_id] = {"itemId": item_id, "url": clean_url, "name": name}
        elif not by_id[item_id]["name"] and name:
            by_id[item_id]["name"] = name


async def _extract_products(page: Page) -> list[dict]:
    """Return [{itemId, url, name}] from the current listing page."""
    by_id: dict[str, dict] = {}
    for selector in _CARD_SELECTORS:
        try:
            rows = await page.evaluate(_JS_EXTRACT_ANCHORS, selector)
            _merge_rows(rows, by_id)
            if by_id:
                break
        except Exception:
            continue

    # Fallback: any anchor whose href looks like a Lazada product URL
    if not by_id:
        try:
            rows = await page.evaluate(_JS_EXTRACT_ANCHORS, "a[href*='-i']")
            _merge_rows([r for r in rows if "lazada.vn" in (r.get("href") or "")], by_id)
        except Exception:
            pass

    return list(by_id.values())


# ──────────────────────────────────────────────
# Pagination end-detection (JS evaluation — selector-class-agnostic)
# ──────────────────────────────────────────────

async def _is_last_page(page: Page, current_page: int) -> bool:
    """True when we have reached the end of Lazada's paginator."""
    try:
        result = await page.evaluate("""() => {
            // Check disabled state of the Next button
            const next = document.querySelector(
                '.ant-pagination-next, [aria-label="Next Page"], [aria-label="next"]'
            );
            if (next) {
                if (next.classList.contains('ant-pagination-disabled')) return {last: true};
                if (next.getAttribute('aria-disabled') === 'true')      return {last: true};
                const btn = next.querySelector('button');
                if (btn && btn.disabled) return {last: true};
            }
            // Find the highest page number shown in the paginator
            const nums = Array.from(
                document.querySelectorAll('.ant-pagination-item')
            ).map(el => parseInt(el.textContent || '0')).filter(n => n > 0);
            return {last: false, maxPage: nums.length ? Math.max(...nums) : 0};
        }""")
        if result.get("last"):
            return True
        max_page = result.get("maxPage", 0)
        if max_page > 0 and current_page >= max_page:
            return True
    except Exception:
        pass
    return False


# ──────────────────────────────────────────────
# Category crawler
# ──────────────────────────────────────────────

async def _load_listing(page: Page, url: str, interactive: bool) -> None:
    await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_LOAD_TIMEOUT_MS)
    if await handle_captcha(page, interactive):
        await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_LOAD_TIMEOUT_MS)
        if await is_captcha(page):
            raise CaptchaBlocked("Captcha reappeared immediately after solving.")
    try:
        await page.locator(
            "div[data-tracking='product-card'], .Bm3ON, [data-qa-locator='product-item']"
        ).first.wait_for(timeout=PRODUCT_GRID_TIMEOUT_MS)
    except Exception:
        await page.wait_for_timeout(2000)
    await gentle_scroll(page)


async def crawl_category(
    page: Page,
    category: dict,
    max_pages: int,
    already_seen: set[str],
    sink: list[dict],
    interactive: bool,
) -> None:
    """Crawl all pages of one category, appending new products to sink."""
    base_url = strip_spm(category["url"])
    cat_id   = category["id"]
    cat_name = category["name"]
    consecutive_empty = 0

    for page_num in range(1, max_pages + 1):
        url = page_url(base_url, page_num)
        log.info("  [%s] page %d/%d → %s", cat_id, page_num, max_pages, url)

        try:
            await _load_listing(page, url, interactive)
            products = await _extract_products(page)

            # Retry on empty extraction (transient block / slow render)
            if not products:
                for attempt in range(1, EMPTY_PAGE_RETRIES + 1):
                    log.warning("  [%s] page %d empty — retry %d/%d (%.0fs wait)",
                                cat_id, page_num, attempt, EMPTY_PAGE_RETRIES,
                                EMPTY_PAGE_RETRY_DELAY_MS / 1000)
                    await page.wait_for_timeout(EMPTY_PAGE_RETRY_DELAY_MS)
                    await page.reload(wait_until="domcontentloaded",
                                      timeout=PAGE_LOAD_TIMEOUT_MS)
                    if await handle_captcha(page, interactive):
                        await page.goto(url, wait_until="domcontentloaded",
                                        timeout=PAGE_LOAD_TIMEOUT_MS)
                    await page.wait_for_timeout(2000)
                    await gentle_scroll(page)
                    products = await _extract_products(page)
                    if products:
                        break

            if not products:
                consecutive_empty += 1
                log.info("  No products after retries (%d/%d consecutive empty).",
                         consecutive_empty, MAX_CONSECUTIVE_EMPTY)
                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY:
                    log.info("  Stopping [%s] — %d consecutive empty pages.",
                             cat_id, MAX_CONSECUTIVE_EMPTY)
                    break
                cool = random.randint(*EMPTY_PAGE_BACKOFF_MS)
                log.info("  Cooling down %.0fs.", cool / 1000)
                await page.wait_for_timeout(cool)
                continue
            else:
                consecutive_empty = 0

            new_on_page = 0
            for p in products:
                if p["itemId"] in already_seen:
                    continue
                already_seen.add(p["itemId"])
                p["category"] = cat_name
                p["category_id"] = cat_id
                sink.append(p)
                new_on_page += 1
            log.info("    → %d products (%d new)", len(products), new_on_page)

            if await _is_last_page(page, page_num):
                log.info("  Reached last page (%d) for [%s].", page_num, cat_id)
                break

        except CaptchaBlocked:
            raise
        except Exception as e:
            log.error("  Error on [%s] page %d: %s: %s",
                      cat_id, page_num, type(e).__name__, e)
            await page.wait_for_timeout(5000)

        await page.wait_for_timeout(random.randint(*INTER_PAGE_DELAY_MS))


# ──────────────────────────────────────────────
# Progress persistence
# ──────────────────────────────────────────────

CSV_FIELDS = ["itemId", "url", "category", "category_id", "name"]


def _ensure_name_column(path: Path) -> None:
    """Add empty 'name' column to older catalogs that pre-date this field."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "name" in fields:
        return
    backup = path.with_name(path.stem + ".bak" + path.suffix)
    shutil.copyfile(path, backup)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r["name"] = ""
            w.writerow(r)
    log.info("Added 'name' column to %d rows in %s (backup: %s).",
             len(rows), path, backup)


def _load_progress(path: str) -> dict:
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"done_categories": [], "seen_item_ids": []}


def _save_progress(path: str, done_categories: list[str],
                   seen_item_ids: set[str]) -> None:
    Path(path).write_text(
        json.dumps({
            "done_categories": done_categories,
            "seen_item_ids": list(seen_item_ids),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _log_block(cat_id: str, reason: str) -> None:
    import datetime as _dt
    p = Path(BLOCK_LOG_FILE)
    new = not p.exists()
    with p.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "category_id", "reason"])
        w.writerow([_dt.datetime.now().isoformat(timespec="seconds"), cat_id, reason])


# ──────────────────────────────────────────────
# Main run loop
# ──────────────────────────────────────────────

async def run(args: argparse.Namespace) -> None:
    cat_path = Path(CATEGORIES_FILE)
    if not cat_path.exists():
        cat_path.write_text(
            json.dumps(DEFAULT_CATEGORIES, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info("Created %s with %d categories.", CATEGORIES_FILE, len(DEFAULT_CATEGORIES))

    categories = json.loads(cat_path.read_text(encoding="utf-8"))
    log.info("Loaded %d categories from %s.", len(categories), CATEGORIES_FILE)

    progress = (_load_progress(PROGRESS_FILE) if args.resume
                else {"done_categories": [], "seen_item_ids": []})
    done_categories: list[str] = progress["done_categories"]
    seen_item_ids: set[str] = set(progress["seen_item_ids"])
    if args.resume:
        log.info("Resuming — %d done, %d seen.", len(done_categories), len(seen_item_ids))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "a" if args.resume else "w"
    if args.resume:
        _ensure_name_column(output_path)

    csv_file = output_path.open(write_mode, encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    if write_mode == "w" or output_path.stat().st_size == 0:
        writer.writeheader()

    interactive = args.show_browser or bool(args.cdp_url) or args.chrome
    total_new = 0
    categories_done_this_run = 0
    blocked = False

    async with async_playwright() as pw:
        if args.cdp_url:
            browser = await pw.chromium.connect_over_cdp(args.cdp_url)
            context = (browser.contexts[0] if browser.contexts
                       else await browser.new_context())
            page = await context.new_page()
            log.info("Attached to Chrome at %s.", args.cdp_url)
        else:
            context = await pw.chromium.launch_persistent_context(
                user_data_dir=args.profile_dir,
                channel="chrome" if args.chrome else None,
                headless=not args.show_browser,
                locale="vi-VN",
                timezone_id="Asia/Ho_Chi_Minh",
                viewport={"width": 1366, "height": 850},
            )
            page = context.pages[0] if context.pages else await context.new_page()

        try:
            for cat_index, category in enumerate(categories, 1):
                cat_id = category["id"]
                if cat_id in done_categories:
                    log.info("[%d/%d] Skipping done: %s", cat_index, len(categories), cat_id)
                    continue

                if args.max_categories and categories_done_this_run >= args.max_categories:
                    log.info("Reached --max-categories=%d. Run again with --resume.",
                             args.max_categories)
                    break

                log.info("[%d/%d] Category: %s — %s",
                         cat_index, len(categories), cat_id, category["name"])

                new_products: list[dict] = []
                try:
                    await crawl_category(
                        page, category,
                        max_pages=args.max_pages,
                        already_seen=seen_item_ids,
                        sink=new_products,
                        interactive=interactive,
                    )
                except CaptchaBlocked as e:
                    blocked = True
                    log.error("BLOCKED on [%s]: %s", cat_id, e)
                    _log_block(cat_id, str(e))

                for p in new_products:
                    writer.writerow(p)
                csv_file.flush()
                total_new += len(new_products)

                if blocked:
                    _save_progress(PROGRESS_FILE, done_categories, seen_item_ids)
                    log.error("Stopped. %d new products saved. Wait 30+ min then: "
                              "python lazada_listing_crawler.py --resume --show-browser",
                              len(new_products))
                    break

                done_categories.append(cat_id)
                categories_done_this_run += 1
                _save_progress(PROGRESS_FILE, done_categories, seen_item_ids)
                log.info("  ✓ [%s] done — %d new (total: %d)",
                         cat_id, len(new_products), total_new)

                if cat_index < len(categories):
                    if categories_done_this_run % LONG_PAUSE_EVERY == 0:
                        pause = random.randint(*LONG_PAUSE_MS)
                        log.info("Long pause: %.1fs", pause / 1000)
                        await page.wait_for_timeout(pause)
                    else:
                        await page.wait_for_timeout(random.randint(*INTER_CATEGORY_DELAY_MS))
        finally:
            csv_file.close()
            if args.cdp_url:
                await page.close()
            else:
                await context.close()

    log.info("Done. %d new products written to %s.", total_new, output_path)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=OUTPUT_CSV)
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES)
    parser.add_argument("--max-categories", type=int, default=0,
                        help="Stop after N categories this session (0 = no limit)")
    parser.add_argument("--profile-dir", default=PROFILE_DIR)
    parser.add_argument("--chrome", action="store_true",
                        help="Use installed Google Chrome")
    parser.add_argument("--cdp-url", default="",
                        help="Attach to running Chrome at e.g. http://localhost:9222")
    parser.add_argument("--show-browser", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from listing_progress.json, append to existing CSV")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    cli()