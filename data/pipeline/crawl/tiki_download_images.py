"""Download product images from tiki_products.jsonl và điền local_path.

Reads  : data/raw/tiki_products.jsonl
Writes : data/raw/images/tiki/tiki_{id}_{position}.{ext}
         JSONL ghi đè in-place ở cuối run (bản gốc backup thành .bak lần đầu).

Resume: file ảnh đã có thì bỏ qua; crash giữa chừng → JSONL gốc không đổi, chạy lại là tiếp tục.
Chạy: pip install httpx tqdm && python tiki_download_images.py [--concurrency 10]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
from pathlib import Path

import httpx
from tqdm.asyncio import tqdm as atqdm

DEFAULT_INPUT = Path("data/raw/tiki_products.jsonl")
IMAGE_DIR_NAME = "images/tiki"          # tương đối so với thư mục chứa JSONL
TIMEOUT_SEC = 20
RETRIES = 3
RETRYABLE = {429, 500, 502, 503, 504}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://tiki.vn/",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


def ext_from_url(url: str) -> str:
    m = re.search(r"\.(jpg|jpeg|png|webp)(\?|$)", url, re.I)
    return f".{m.group(1).lower()}" if m else ".jpg"


async def download_one(client: httpx.AsyncClient, url: str, dest: Path, sem: asyncio.Semaphore) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    async with sem:
        for attempt in range(1, RETRIES + 1):
            try:
                r = await client.get(url, timeout=TIMEOUT_SEC)
                if r.status_code in RETRYABLE:
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                if r.status_code != 200:
                    log.warning("HTTP %d: %s", r.status_code, url)
                    return False
                if not r.headers.get("content-type", "").startswith("image/") or not r.content:
                    log.warning("Không phải ảnh (%s): %s", r.headers.get("content-type"), url)
                    return False
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")   # ghi tạm rồi đổi tên → không để file dở
                tmp.write_bytes(r.content)
                os.replace(tmp, dest)
                return True
            except Exception as e:
                if attempt == RETRIES:
                    log.warning("Fail sau %d lần: %s — %s", RETRIES, url, e)
                    return False
                await asyncio.sleep(1.5 * attempt)
    return False


async def process_product(p: dict, base: Path, client: httpx.AsyncClient, sem: asyncio.Semaphore) -> dict:
    jobs: dict[str, tuple[Path, asyncio.Task]] = {}   # url → (dest, task); cùng URL chỉ tải 1 lần
    entries = []
    for img in p.get("images") or []:
        url = (img.get("url") or "").strip()
        if not url:
            continue
        if url not in jobs:
            dest = base / IMAGE_DIR_NAME / f"tiki_{p['id'].removeprefix('tiki_')}_{img.get('position') or 0}{ext_from_url(url)}"
            jobs[url] = (dest, asyncio.ensure_future(download_one(client, url, dest, sem)))
        entries.append((img, url))
    ok = {u: await t for u, (_, t) in jobs.items()}
    for img, url in entries:
        img["local_path"] = jobs[url][0].relative_to(base).as_posix() if ok[url] else ""
    return p


async def run(args: argparse.Namespace) -> None:
    src = Path(args.input)
    products = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
    n_img = sum(len(p.get("images") or []) for p in products)
    log.info("Loaded %d products, %d images", len(products), n_img)

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 5)
    async with httpx.AsyncClient(headers=HEADERS, limits=limits, follow_redirects=True) as client:
        done = await atqdm.gather(*(process_product(p, src.parent, client, sem) for p in products),
                                  desc="Products", unit="product")

    bak = src.with_suffix(src.suffix + ".bak")
    if not bak.exists():
        shutil.copy2(src, bak)
    tmp = src.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for p in done:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    tmp.replace(src)

    imgs = [i for p in done for i in p.get("images") or [] if i.get("url")]
    ok = sum(1 for i in imgs if i["local_path"])
    log.info("Images: %d ok / %d fail → %s", ok, len(imgs) - ok, src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--concurrency", type=int, default=10)
    asyncio.run(run(ap.parse_args()))