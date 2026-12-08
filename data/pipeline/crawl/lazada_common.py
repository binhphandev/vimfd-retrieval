"""Shared utilities for Lazada crawlers.

Imported by lazada_listing_crawler.py and lazada_pdp_crawler.py.
"""
from __future__ import annotations

import logging
import random
import re
import unicodedata

from playwright.async_api import Page

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# URL helpers
# ──────────────────────────────────────────────

def strip_spm(url: str) -> str:
    """Remove ?spm=... and similar tracking params."""
    return re.sub(r"[?&](?:spm|from|search|sugg|_t)=[^&]*", "", url).rstrip("?&")


def page_url(base_url: str, page: int) -> str:
    """Build paginated URL. Page 1 = base, page N = base?page=N."""
    base = strip_spm(base_url).rstrip("/")
    if page == 1:
        return base + "/"
    sep = "&" if "?" in base else "?"
    return f"{base}/{sep}page={page}"


def extract_item_id(url: str) -> str | None:
    """Extract numeric itemId from a Lazada product URL."""
    m = re.search(r"-i(\d+)(?:\.html|/|$)", url)
    return m.group(1) if m else None


# ──────────────────────────────────────────────
# Vietnamese text detection
# ──────────────────────────────────────────────

_VI_CHARS = set(
    "ăâđêôơư"
    "àáảãạằắẳẵặầấẩẫậ"
    "èéẻẽẹềếểễệ"
    "ìíỉĩị"
    "òóỏõọồốổỗộờớởỡợ"
    "ùúủũụừứửữự"
    "ỳýỷỹỵ"
)


def has_vietnamese(text: str) -> bool:
    """True if text contains at least one Vietnamese diacritic character."""
    text = unicodedata.normalize("NFC", text or "").lower()
    return any(ch in _VI_CHARS for ch in text)


# ──────────────────────────────────────────────
# Captcha detection & handling
# ──────────────────────────────────────────────

_CAPTCHA_URL_MARKERS = ("punish", "_____tmd_____", "captcha")
_BLOCK_TEXT_MARKERS  = ("unusual traffic", "lưu lượng truy cập bất thường")
_CAPTCHA_HTML_MARKERS = ("nc_1_n1z", "baxia-punish", "slide to verify", "kéo thanh trượt")

CAPTCHA_WAIT_S = 300


class CaptchaBlocked(Exception):
    """Raised when a captcha/punish page cannot be cleared."""


async def is_captcha(page: Page) -> bool:
    """True when the page is a captcha / punish interstitial."""
    url = page.url.lower()
    if any(m in url for m in _CAPTCHA_URL_MARKERS):
        return True
    try:
        html = (await page.content()).lower()
        return any(m in html for m in _CAPTCHA_HTML_MARKERS)
    except Exception:
        return False


async def _wait_for_manual_solve(page: Page, timeout_s: int = CAPTCHA_WAIT_S) -> bool:
    log.warning("CAPTCHA — solve it in the browser window (up to %ds)...", timeout_s)
    for _ in range(max(1, timeout_s // 3)):
        await page.wait_for_timeout(3000)
        if not await is_captcha(page):
            log.info("Captcha cleared.")
            await page.wait_for_timeout(random.randint(2000, 4000))
            return True
    return False


async def handle_captcha(page: Page, interactive: bool) -> bool:
    """
    Returns True if a captcha was present and cleared (caller should reload page).
    Returns False if no captcha.
    Raises CaptchaBlocked if it cannot be cleared.
    """
    try:
        html = (await page.content()).lower()
    except Exception:
        html = ""

    # Hard IP block — no slider to solve, nothing to do but wait hours
    has_block_text = any(m in html for m in _BLOCK_TEXT_MARKERS)
    has_slider = "nc_1_n1z" in html or "baxia-punish" in html
    if has_block_text and not has_slider:
        raise CaptchaBlocked(
            "IP blocked ('unusual traffic', no slider). Wait several hours before resuming."
        )

    if not await is_captcha(page):
        return False

    if not interactive:
        raise CaptchaBlocked(
            "Captcha in headless mode. Re-run with --show-browser --resume to solve by hand."
        )
    if await _wait_for_manual_solve(page):
        return True
    raise CaptchaBlocked("Captcha not solved within the time limit.")


# ──────────────────────────────────────────────
# Human-like scroll
# ──────────────────────────────────────────────

async def gentle_scroll(page: Page) -> None:
    """Scroll down in small random steps to trigger lazy-load."""
    try:
        height = await page.evaluate("document.body.scrollHeight")
        y = 0
        while y < height:
            step = random.randint(350, 700)
            y += step
            await page.mouse.wheel(0, step)
            await page.wait_for_timeout(random.randint(200, 600))
            if random.random() < 0.15:
                await page.wait_for_timeout(random.randint(600, 1500))
    except Exception:
        pass
