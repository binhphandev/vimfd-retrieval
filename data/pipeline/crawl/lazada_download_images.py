"""Download Lazada product images and fill in `local_path` in the JSONL data file.

Reads  data/raw/lazada_products.jsonl  (output of lazada_pdp_crawler.py), downloads
every image in `images[]` and saves it as

    data/raw/images/lazada/lazada_{product_id}_{n}.{ext}

where n is the 1-based index of the image inside the product (same as `position`).
`local_path` is stored relative to the folder of the JSONL, with "/" separators
(e.g. "images/lazada/lazada_123_1.jpg"), so it does not depend on the working
directory. The JSONL is
rewritten in place (a one-time backup is kept as lazada_products.jsonl.bak).

Details:
- The extension is detected from the file's real bytes (jpg / png / webp / gif), so
  URLs such as "xxx.jpg_webp" get the right extension.
- The same URL used by several colors of one product is downloaded once and saved
  under each index, so every image entry still has its own file.
- Resumable: images whose file already exists are skipped, failed ones keep
  local_path = null and are retried on the next run. The JSONL is saved every
  --save-every downloads and on Ctrl-C, atomically (temp file + rename).
- Failures are listed in logs/lazada_image_failed.csv.

Usage:
    python lazada_download_images.py --limit 20      # test on the first 20 products
    python lazada_download_images.py                 # everything
    python lazada_download_images.py --workers 12
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
DATA_FILE = "data/raw/lazada_products.jsonl"
IMAGE_SUBDIR = "images/lazada"     # relative to the folder of DATA_FILE
FAILED_LOG = "logs/lazada_image_failed.csv"

DEFAULT_WORKERS = 8
SAVE_EVERY = 1000              # save the JSONL after this many download jobs
REQUEST_TIMEOUT_S = 30
RETRIES = 3
MIN_IMAGE_BYTES = 200          # anything smaller is an error page / empty body

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "image/jpeg,image/png,image/webp;q=0.9,*/*;q=0.5",   # no AVIF: PIL cannot open it
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.lazada.vn/",
}

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

_tls = threading.local()


class PermanentError(Exception):
    """The image will never download (404, not an image, ...) — do not retry."""


# ──────────────────────────────────────────────
# Download helpers
# ──────────────────────────────────────────────

def _session() -> requests.Session:
    """One requests.Session per worker thread."""
    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _tls.session = s
    return s


def _abs_url(url: str) -> str:
    url = (url or "").strip()
    return "https:" + url if url.startswith("//") else url


def sniff_ext(data: bytes) -> str | None:
    """Detect the image type from its first bytes."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


def fetch_image(url: str) -> tuple[bytes, str]:
    """Download one image → (bytes, extension). Retries transient errors."""
    url = _abs_url(url)
    last: Exception | None = None
    for attempt in range(RETRIES + 1):
        try:
            resp = _session().get(url, timeout=REQUEST_TIMEOUT_S)
            if resp.status_code in (400, 401, 403, 404, 410):
                raise PermanentError(f"HTTP {resp.status_code}")
            if resp.status_code == 429 or resp.status_code >= 500:
                last = RuntimeError(f"HTTP {resp.status_code}")
                time.sleep(min(30.0, 2 ** attempt + random.random()))
                continue
            resp.raise_for_status()
            data = resp.content
            ext = sniff_ext(data) if len(data) >= MIN_IMAGE_BYTES else None
            if ext is None:
                raise PermanentError(
                    f"not an image ({len(data)} bytes, "
                    f"{resp.headers.get('Content-Type', '?')})"
                )
            return data, ext
        except PermanentError:
            raise
        except (requests.Timeout, requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as e:
            last = e
            time.sleep(min(30.0, 2 ** attempt + random.random()))
        except requests.RequestException as e:
            raise PermanentError(str(e)) from e
    raise RuntimeError(f"gave up after {RETRIES + 1} attempts: {last}")


def run_job(job: dict, image_dir: Path) -> dict:
    """Download job['url'] once and save it under every stem in job['stems'].
    Returns {'files': {stem: filename}} or {'error': str}."""
    try:
        data, ext = fetch_image(job["url"])
    except Exception as e:  # noqa: BLE001 — reported, retried on the next run
        return {"error": f"{type(e).__name__}: {e}"}

    files: dict[str, str] = {}
    try:
        for stem in job["stems"]:
            name = f"{stem}.{ext}"
            tmp = image_dir / f".{name}.{os.getpid()}.{threading.get_ident()}.part"
            tmp.write_bytes(data)
            os.replace(tmp, image_dir / name)   # atomic: no half-written image files
            files[stem] = name
    except OSError as e:
        return {"error": f"OSError: {e}"}
    return {"files": files}


# ──────────────────────────────────────────────
# Data file helpers
# ──────────────────────────────────────────────

def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"{path}:{n}: invalid JSON — aborting so nothing is lost.")
    return records


def save_records(path: Path, records: list[dict]) -> None:
    """Atomic rewrite: write a temp file, then rename over the original."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _stem(rec: dict, index: int) -> str:
    pid = str(rec["id"]).removeprefix("lazada_")
    return f"lazada_{pid}_{index}"


def _rel_path(base: Path, image_dir: Path, name: str) -> str:
    return Path(os.path.relpath(image_dir / name, base)).as_posix()


def reconcile(records: list[dict], base: Path, image_dir: Path) -> int:
    """Set local_path of every image from the files really on disk (crash recovery,
    and converts old-style paths to the relative form); images without a valid file
    get local_path = null. Returns #changed."""
    on_disk = {p.stem: p.name for p in image_dir.iterdir()
               if p.is_file() and not p.name.endswith(".part")
               and p.stat().st_size >= MIN_IMAGE_BYTES}
    changed = 0
    for rec in records:
        for i, img in enumerate(rec.get("images") or [], 1):
            name = on_disk.get(_stem(rec, i))
            new = _rel_path(base, image_dir, name) if name else None
            if new != img.get("local_path"):
                img["local_path"] = new
                changed += 1
    return changed


def build_jobs(records: list[dict], limit: int) -> list[dict]:
    """One job per (product, URL) that still needs downloading. A URL shared by
    several indices of one product becomes one job with several stems."""
    jobs: list[dict] = []
    scheduled: set[str] = set()
    for r_idx, rec in enumerate(records):
        if limit and r_idx >= limit:
            break
        by_url: dict[str, dict] = {}
        for i, img in enumerate(rec.get("images") or [], 1):
            url = (img.get("url") or "").strip()
            if not url or img.get("local_path"):
                continue
            stem = _stem(rec, i)
            if stem in scheduled:          # same product id listed twice in the JSONL
                continue
            scheduled.add(stem)
            job = by_url.setdefault(url, {"url": url, "stems": [], "refs": []})
            job["stems"].append(stem)
            job["refs"].append((r_idx, i - 1))     # record index, image index
        jobs.extend(by_url.values())
    return jobs


def write_failed_log(failures: list[tuple[str, str, str]]) -> None:
    Path(FAILED_LOG).parent.mkdir(parents=True, exist_ok=True)
    with Path(FAILED_LOG).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "url", "reason"])
        w.writerows(failures)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    data_path = Path(args.data)
    base = data_path.parent
    image_dir = Path(args.image_dir) if args.image_dir else base / IMAGE_SUBDIR
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path}")
    image_dir.mkdir(parents=True, exist_ok=True)

    backup = data_path.with_name(data_path.name + ".bak")
    if not backup.exists():
        shutil.copyfile(data_path, backup)
        log.info("Backup of the original data saved to %s", backup)

    records = load_records(data_path)
    total_images = sum(len(r.get("images") or []) for r in records)
    log.info("Loaded %d records, %d images.", len(records), total_images)

    fixed = reconcile(records, base, image_dir)
    if fixed:
        log.info("Reconciled local_path with files on disk for %d images.", fixed)

    jobs = build_jobs(records, args.limit)
    n_imgs = sum(len(j["stems"]) for j in jobs)
    log.info("%d images to download in %d requests (identical URLs of one product "
             "are fetched once).", n_imgs, len(jobs))

    done_imgs = 0
    failures: list[tuple[str, str, str]] = []
    dirty = False
    t0 = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(jobs), args.save_every):
                chunk = jobs[start:start + args.save_every]
                futures = {pool.submit(run_job, j, image_dir): j for j in chunk}
                try:
                    for fut in as_completed(futures):
                        job, res = futures[fut], fut.result()
                        if "error" in res:
                            for stem in job["stems"]:
                                failures.append((stem, job["url"], res["error"]))
                            continue
                        for stem, (r_idx, i_idx) in zip(job["stems"], job["refs"]):
                            records[r_idx]["images"][i_idx]["local_path"] = \
                                _rel_path(base, image_dir, res["files"][stem])
                        done_imgs += len(job["stems"])
                        dirty = True
                except KeyboardInterrupt:
                    for f in futures:
                        f.cancel()
                    raise
                save_records(data_path, records)
                dirty = False
                rate = done_imgs / max(1e-6, time.time() - t0)
                log.info("Progress: %d/%d images saved, %d failed (%.1f img/s).",
                         done_imgs, n_imgs, len(failures), rate)
    except KeyboardInterrupt:
        log.warning("Interrupted — saving progress. Re-run the same command to continue.")
    finally:
        if dirty:
            save_records(data_path, records)
        write_failed_log(failures)

    # Final reconcile: duplicate product ids share files, so fill their local_path too.
    if reconcile(records, base, image_dir):
        save_records(data_path, records)

    still_null = sum(1 for r in records for im in (r.get("images") or [])
                     if not im.get("local_path"))
    log.info("Done. Downloaded %d images, %d failed, %d images still without "
             "local_path.", done_imgs, len(failures), still_null)
    if failures:
        log.warning("Failures listed in %s — re-run to retry them.", FAILED_LOG)


def cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", default=DATA_FILE,
                        help=f"JSONL data file, updated in place (default: {DATA_FILE})")
    parser.add_argument("--image-dir", default=None,
                        help=f"Folder for downloaded images (default: <data folder>/{IMAGE_SUBDIR})")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Parallel downloads (default: {DEFAULT_WORKERS})")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N products (0 = all) — for testing")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY,
                        help=f"Save the JSONL after this many downloads (default: {SAVE_EVERY})")
    run(parser.parse_args())


if __name__ == "__main__":
    cli()