"""Offline tests for scrape_images.py and hard-negative handling.

The network is replaced with a fake ``fetcher`` that serves a Bing-style
results page and in-memory images, so these tests never touch the internet.
"""

import html
import io
import json

import numpy as np
from PIL import Image

import custom_dataset as cd
import scrape_images as si


def jpeg_bytes(seed, size=(400, 300)):
    """Encoded JPEG of a random image; different seeds look unrelated."""
    small = np.random.default_rng(seed).integers(0, 255, (12, 16, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(small).resize(size, Image.Resampling.BILINEAR).save(buffer, "JPEG")
    return buffer.getvalue()


def bing_page(urls):
    """Minimal page in the format Bing's async image endpoint returns."""
    items = []
    for url in urls:
        meta = json.dumps({"murl": url, "purl": url + ".html", "t": "title"})
        items.append(f'<a class="iusc" m="{html.escape(meta)}" href="#">x</a>')
    return "<div>" + "".join(items) + "</div>"


class FakeWeb:
    """Serves one results page per query, then empty pages; images by URL."""

    def __init__(self, files):
        self.files = files
        self.searches = 0

    def __call__(self, url):
        if "bing.com/images/async" in url:
            self.searches += 1
            first = int(url.split("first=")[1].split("&")[0])
            return bing_page(self.files if first == 1 else []).encode()
        if self.files[url] is None:
            raise OSError("HTTP Error 404")
        return self.files[url]


def test_parse_results_reads_bing_metadata():
    page = bing_page(["https://a.example/1.jpg", "https://b.example/2.png"])
    page += '<a m="{not json}"></a><a m="{&quot;murl&quot;:&quot;ftp://x&quot;}"></a>'
    results = list(si.parse_results(page))
    assert [r["url"] for r in results] == ["https://a.example/1.jpg", "https://b.example/2.png"]
    assert results[0]["page"] == "https://a.example/1.jpg.html"


def test_decode_image_rejects_small_and_broken():
    assert si.decode_image(jpeg_bytes(1)).size == (400, 300)
    for data in (jpeg_bytes(1, (100, 80)), b"<html>not an image</html>"):
        try:
            si.decode_image(data)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_scrape_saves_dedupes_and_resumes(tmp_path):
    raw = tmp_path / "raw"
    record_path = tmp_path / "web_sources.json"
    files = {
        "https://a.example/1.jpg": jpeg_bytes(1),
        "https://b.example/repost.jpg": jpeg_bytes(1, (380, 285)),  # same picture
        "https://c.example/2.jpg": jpeg_bytes(2),
        "https://d.example/gone.jpg": None,                         # 404
        "https://e.example/tiny.jpg": jpeg_bytes(3, (64, 48)),
    }
    web = FakeWeb(files)
    summary = si.scrape(["red lightsaber"], 10, raw, record_path, fetcher=web, pause=0)

    assert summary == {"saved": 2, "duplicate": 1, "failed": 2}
    names = sorted(p.name for p in raw.iterdir())
    assert names == ["web-red-lightsaber-0001.jpg", "web-red-lightsaber-0002.jpg"]
    record = json.loads(record_path.read_text())
    assert record["images"]["web-red-lightsaber-0001.jpg"]["url"] == "https://a.example/1.jpg"

    # A second run downloads nothing it has already tried.
    files["https://f.example/new.jpg"] = jpeg_bytes(4)
    summary = si.scrape(["red lightsaber"], 10, raw, record_path, fetcher=web, pause=0)
    assert summary == {"saved": 1, "duplicate": 0, "failed": 0}
    assert (raw / "web-red-lightsaber-0003.jpg").is_file()


def test_scraped_images_are_separate_sources_and_negatives_need_no_labels(tmp_path):
    datasets = tmp_path / "datasets"
    workspace = datasets / "lightsaber"
    raw = workspace / "raw"
    web = FakeWeb({f"https://x.example/{i}.jpg": jpeg_bytes(10 + i) for i in range(6)})
    si.scrape(["lightsaber"], 10, raw, workspace / "web_sources.json", fetcher=web, pause=0)
    web = FakeWeb({f"https://y.example/{i}.jpg": jpeg_bytes(50 + i) for i in range(3)})
    si.scrape(["glow stick"], 10, raw, workspace / "web_sources.json",
              prefix="neg-web", fetcher=web, pause=0)

    cd.extract(raw, workspace, "lightsaber")
    labels = workspace / "staging" / "labels"
    for image in (workspace / "staging" / "images").glob("lightsaber__web-*"):
        (labels / f"{image.stem}.txt").write_text("0 0.5 0.5 0.05 0.6\n")

    report = cd.build(workspace, datasets / "custom", "lightsaber", dry_run=True)
    assert report["total_images"] == 9
    assert report["total_groups"] == 9  # every web image is its own source
    assert sum(s["negative_images"] for s in report["splits"].values()) == 3
    assert report["skipped_unlabelled_images"] == 0


def test_scrape_reports_when_bing_is_unreachable(tmp_path):
    def offline(url):
        raise OSError("no network")

    try:
        si.scrape(["lightsaber"], 5, tmp_path / "raw", tmp_path / "w.json",
                  fetcher=offline, pause=0)
    except ConnectionError as error:
        assert "could not reach Bing" in str(error)
    else:
        raise AssertionError("expected ConnectionError")
