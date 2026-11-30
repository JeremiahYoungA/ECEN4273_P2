"""Download candidate lightsaber images from Bing Image Search.

Run this on your own computer. Images go to ``datasets/lightsaber/raw/`` as
loose files, so ``custom_dataset.py`` treats every downloaded image as its
own source. Reposts of the same picture are skipped here with the same
perceptual hash the dataset builder uses; anything that slips through is
merged into one group by ``custom_dataset.py build``.

``--negatives`` downloads hard negatives (glow sticks, flashlights, light
tubes...). Those are saved as ``neg-web-*``; ``custom_dataset.py build``
treats any ``neg-*`` source with no label file as a background image, so you
do not have to label them.

Where every image came from is recorded in
``datasets/lightsaber/web_sources.json`` (commit that file; it documents and
reproduces the dataset). Re-running continues where the last run stopped.

Typical use::

    python scrape_images.py                  # default lightsaber queries
    python scrape_images.py --negatives      # hard negatives
    python scrape_images.py --query "lightsaber convention" --per-query 40

Then look through ``datasets/lightsaber/raw`` in File Explorer (large icons),
delete anything that is not a usable photo (cartoons, logos, collages, text),
and run ``python custom_dataset.py extract``.
"""

import argparse
import html
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from custom_dataset import IMAGE_EXTS, dhash, fit_size, hamming, slug
from prepare_dataset import DATASETS

QUERIES = [
    "lightsaber",
    "lightsaber cosplay",
    "person holding lightsaber",
    "lightsaber duel",
    "lightsaber fight photo",
    "lightsaber toy kids",
    "lightsaber replica",
    "lightsaber at night photo",
    "lightsaber convention",
    "blue lightsaber",
    "green lightsaber",
    "red lightsaber sith",
    "purple lightsaber",
    "lightsaber combat sport",
]
# Things a detector confuses with lightsabers; saved as background images.
NEGATIVE_QUERIES = [
    "glow stick",
    "fluorescent tube light",
    "led light bar",
    "flashlight beam",
    "light painting photography",
    "neon light tube",
    "baseball bat person",
    "fencing sword",
    "pool noodle",
    "golf club swing",
]
SEARCH_URL = (
    "https://www.bing.com/images/async?q={query}&first={first}&count={count}"
    "&adlt=strict&mmasync=1"
)
PAGE_SIZE = 35
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
# Bing puts each result's metadata in an HTML-escaped JSON attribute m="{...}".
METADATA = re.compile(r'\bm="(\{.*?\})"')
MIN_SIDE = 224
MAX_BYTES = 15 * 2**20
# Timeouts, DNS, HTTP 4xx/5xx and dropped connections; bad files raise ValueError.
DOWNLOAD_ERRORS = (OSError, HTTPException, ValueError)


def fetch(url, timeout=15, limit=MAX_BYTES):
    """Return the body of ``url``; raise ``ValueError`` if it is too large."""
    request = Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Cookie": "SRCHHPGUSR=ADLT=STRICT",  # SafeSearch strict
    })
    with urlopen(request, timeout=timeout) as response:
        body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError("file too large")
    return body


def parse_results(page):
    """Yield ``{"url", "page", "title"}`` for each image in a Bing results page."""
    for match in METADATA.finditer(page):
        try:
            data = json.loads(html.unescape(match.group(1)))
        except ValueError:
            continue
        url = data.get("murl", "")
        if url.startswith(("http://", "https://")):
            yield {"url": url, "page": data.get("purl"), "title": data.get("t")}


def search(query, limit, fetcher=fetch, pause=1.0):
    """Return up to ``limit`` unique image results for ``query``."""
    results, seen = [], set()
    first = 1
    for _ in range(limit // PAGE_SIZE + 5):
        url = SEARCH_URL.format(query=quote_plus(query), first=first, count=PAGE_SIZE)
        page = fetcher(url).decode("utf-8", errors="replace")
        new = [r for r in parse_results(page) if r["url"] not in seen]
        if not new:
            break
        for result in new:
            seen.add(result["url"])
            results.append(result)
        if len(results) >= limit:
            break
        first += PAGE_SIZE
        time.sleep(pause)
    return results[:limit]


def decode_image(data, min_side=MIN_SIDE):
    """Decode downloaded bytes into an upright RGB image, or raise ``ValueError``."""
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.seek(0)  # first frame of GIFs / animated WebP
            image = ImageOps.exif_transpose(opened)
            if image.mode == "P" and "transparency" in image.info:
                image = image.convert("RGBA")  # avoids a Pillow warning
            image = image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"not an image ({error})") from None
    if min(image.size) < min_side:
        raise ValueError(f"too small {image.size}")
    return image


def existing_hashes(raw_dir):
    """dHashes of every image already in ``raw_dir`` (any depth)."""
    hashes = []
    for path in raw_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS:
            try:
                with Image.open(path) as image:
                    hashes.append(dhash(ImageOps.exif_transpose(image)))
            except OSError:
                pass
    return hashes


def scrape(queries, per_query, raw_dir, record_path, prefix="web", workers=8,
           hash_threshold=4, max_size=1280, fetcher=fetch, pause=1.0):
    """Download images for each query into ``raw_dir``. Returns a summary dict."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    record = {"images": {}, "rejected": []}
    if record_path.is_file():
        record = json.loads(record_path.read_text())
    done = {item["url"] for item in record["images"].values()} | set(record["rejected"])
    hashes = existing_hashes(raw_dir)
    summary = {"saved": 0, "duplicate": 0, "failed": 0}
    search_errors = []

    def download(result):
        try:
            return result, decode_image(fetcher(result["url"])), None
        except DOWNLOAD_ERRORS as error:
            return result, None, error

    for query in queries:
        try:
            results = [r for r in search(query, per_query, fetcher, pause) if r["url"] not in done]
        except DOWNLOAD_ERRORS as error:
            print(f"  search failed for {query!r}: {error}")
            search_errors.append(error)
            continue
        base = f"{prefix}-{slug(query)}"
        number = sum(name.startswith(base + "-") for name in record["images"])
        saved = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result, image, error in pool.map(download, results):
                done.add(result["url"])
                if image is None:
                    record["rejected"].append(result["url"])
                    summary["failed"] += 1
                    continue
                image_hash = dhash(image)
                if any(hamming(image_hash, other) <= hash_threshold for other in hashes):
                    record["rejected"].append(result["url"])
                    summary["duplicate"] += 1
                    continue
                hashes.append(image_hash)
                number += 1
                name = f"{base}-{number:04d}.jpg"
                fit_size(image, max_size).save(raw_dir / name, quality=92)
                record["images"][name] = {"query": query, **result}
                saved += 1
        summary["saved"] += saved
        print(f"  {query!r}: {saved} new images ({len(results)} candidates)")
        # Save after every query so an interrupted run can resume.
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    if search_errors and len(search_errors) == len(queries):
        raise ConnectionError(f"could not reach Bing ({search_errors[0]})")
    return summary


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--query", action="append",
                        help="search term (repeatable); default: built-in lightsaber list")
    parser.add_argument("--negatives", action="store_true",
                        help="download hard negatives (glow sticks, light tubes, ...)")
    parser.add_argument("--per-query", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hash-threshold", type=int, default=4,
                        help="skip images within this many dHash bits of one you have")
    parser.add_argument("--max-size", type=int, default=1280, help="longest side kept")
    parser.add_argument("--raw", type=Path, default=DATASETS / "lightsaber" / "raw")
    args = parser.parse_args(argv)

    queries = args.query or (NEGATIVE_QUERIES if args.negatives else QUERIES)
    prefix = "neg-web" if args.negatives else "web"
    record_path = args.raw.parent / "web_sources.json"
    print(f"Downloading up to {args.per_query} images for {len(queries)} queries into {args.raw}")
    try:
        summary = scrape(queries, args.per_query, args.raw, record_path, prefix,
                         args.workers, args.hash_threshold, args.max_size)
    except ConnectionError as error:
        print(f"ERROR: {error}. Check your internet connection.", file=sys.stderr)
        return 1
    print(f"Saved {summary['saved']}, skipped {summary['duplicate']} duplicates, "
          f"{summary['failed']} failed downloads")
    if summary["saved"] == 0 and summary["failed"] == 0:
        print("No results at all; Bing may have changed its page format or blocked "
              "the request. Try again later or add images by hand.")
        return 1
    print("Next: delete unusable images from the raw folder, then run "
          "`python custom_dataset.py extract`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
