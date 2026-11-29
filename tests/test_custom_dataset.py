"""Unit and integration tests for custom_dataset.py (lightsaber dataset).

Run from the repository root with ``python -m pytest -q tests``. Nothing here
needs a GPU, Ultralytics, or network access; the video test is skipped when
OpenCV is not installed.
"""

import json
from collections import defaultdict

import numpy as np
import pytest
from PIL import Image

import custom_dataset as cd
from prepare_dataset import NAMES

LIGHTSABER = NAMES.index("lightsaber")
PERSON = NAMES.index("person")


def noise_image(seed, size=(320, 240)):
    """A random image; different seeds give unrelated dHashes."""
    rng = np.random.default_rng(seed)
    # Low-resolution noise scaled up so the hash sees real structure.
    small = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BILINEAR)


# --------------------------------------------------------------------------
# Unit tests: helpers
# --------------------------------------------------------------------------


def test_slug_never_contains_separator():
    assert cd.slug("Kylo_Ren  shoot #2") == "kylo-ren-shoot-2"
    assert "_" not in cd.slug("__a__b__")
    assert cd.slug("!!!") == "x"


def test_normalize_name():
    assert cd.normalize_name(" Sith Lightsaber ") == "sith_lightsaber"
    assert cd.normalize_name("light-saber") == "light_saber"


def test_fit_size_only_downscales():
    assert cd.fit_size(Image.new("RGB", (1280, 720)), 640).size == (640, 360)
    assert cd.fit_size(Image.new("RGB", (200, 100)), 640).size == (200, 100)


def test_dhash_detects_near_duplicates(tmp_path):
    original = noise_image(1)
    path = tmp_path / "copy.jpg"
    original.resize((160, 120)).save(path, quality=60)  # resized + re-encoded
    with Image.open(path) as copy:
        assert cd.hamming(cd.dhash(original), cd.dhash(copy)) <= 5
    assert cd.hamming(cd.dhash(original), cd.dhash(noise_image(2))) > 10


def test_near_duplicate_pairs():
    hashes = [0b0000, 0b0001, 0xFFFF_FFFF_FFFF_FFFF, 0b0011]
    assert cd.near_duplicate_pairs(hashes, 1) == [(0, 1), (1, 3)]
    assert cd.near_duplicate_pairs([5], 3) == []


def test_group_images_merges_sources_and_duplicates():
    sources = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    hashes = {"a1": 0, "a2": 2**40 - 1, "b1": 1, "c1": 2**64 - 1}
    groups, merges = cd.group_images(sources, hashes, threshold=2)
    assert groups["a1"] == groups["a2"] == groups["b1"]  # b1 near-duplicates a1
    assert groups["c1"] != groups["a1"]
    assert merges == [["A", "B"]]
    # Disabling hashing keeps only source grouping.
    groups, merges = cd.group_images(sources, hashes, threshold=-1)
    assert groups["b1"] != groups["a1"] and merges == []


def test_assign_splits_ratios_locks_and_determinism():
    sizes = {f"g{i:02d}": 10 for i in range(20)}
    first = cd.assign_splits(sizes, seed=1)
    assert first == cd.assign_splits(sizes, seed=1)
    counts = defaultdict(int)
    for group, split in first.items():
        counts[split] += sizes[group]
    assert counts == {"train": 140, "val": 30, "test": 30}

    locked = {"g00": "test", "g01": "test"}
    second = cd.assign_splits(sizes, locked, seed=99)
    assert second["g00"] == second["g01"] == "test"


# --------------------------------------------------------------------------
# Unit tests: labels
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stem", [
    "lightsaber__shoot1__img",
    "lightsaber__shoot1__img_jpg.rf.3f9a1c2b7d",   # Roboflow export
    "a1b2c3d4-lightsaber__shoot1__img",             # Label Studio export
])
def test_label_key_strips_tool_renames(stem):
    assert cd.label_key(stem, "lightsaber") == "lightsaber__shoot1__img"


def test_label_key_without_prefix():
    assert cd.label_key("a1b2c3d4-photo", "lightsaber") == "photo"


def test_build_class_map_by_name_with_aliases():
    mapping = cd.build_class_map(
        ["Sith Lightsaber", "person", "saber", "hand"], "lightsaber",
        cd.DEFAULT_ALIASES, drops=["hand"],
    )
    assert mapping == {0: LIGHTSABER, 1: PERSON, 2: LIGHTSABER, 3: None}


def test_build_class_map_rejects_unknown_names():
    with pytest.raises(cd.DatasetError, match="blaster"):
        cd.build_class_map(["lightsaber", "blaster"], "lightsaber")


def test_build_class_map_without_names_assumes_single_class():
    assert cd.build_class_map(None, "lightsaber") == {0: LIGHTSABER}


def test_parse_label_file_boxes_polygons_and_clipping(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "\n"
        "0 0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n"   # polygon -> bbox
        "0 0.995 0.5 0.03 0.2\n"               # slightly off-image -> clipped
        "1 0.5 0.5 0.1 0.1\n"                  # dropped class
    )
    boxes, warnings = cd.parse_label_file(path, {0: LIGHTSABER, 1: None})
    assert warnings == []
    assert len(boxes) == 3
    assert boxes[0] == pytest.approx((LIGHTSABER, 0.5, 0.5, 0.2, 0.4))
    assert boxes[1] == pytest.approx((LIGHTSABER, 0.2, 0.3, 0.2, 0.4))
    _, cx, _, w, _ = boxes[2]
    assert cx + w / 2 == pytest.approx(1.0)


@pytest.mark.parametrize("line, message", [
    ("0 320 240 50 80", "pixel coordinates"),
    ("7 0.5 0.5 0.1 0.1", "class ID 7"),
    ("0 0.5 0.5", "expected"),
    ("lightsaber 0.5 0.5 0.1 0.1", "not a YOLO"),
])
def test_parse_label_file_errors(tmp_path, line, message):
    path = tmp_path / "bad.txt"
    path.write_text(line + "\n")
    with pytest.raises(cd.DatasetError, match=message):
        cd.parse_label_file(path, {0: LIGHTSABER})


def test_read_class_names_formats_and_conflicts(tmp_path):
    (tmp_path / "data.yaml").write_text("names:\n  0: lightsaber\n  1: person\n")
    assert cd.read_class_names(tmp_path) == ["lightsaber", "person"]
    (tmp_path / "classes.txt").write_text("lightsaber\nperson\n")
    assert cd.read_class_names(tmp_path) == ["lightsaber", "person"]
    (tmp_path / "classes.txt").write_text("person\nlightsaber\n")
    with pytest.raises(cd.DatasetError, match="disagree"):
        cd.read_class_names(tmp_path)


# --------------------------------------------------------------------------
# Integration tests: extract -> annotate -> build
# --------------------------------------------------------------------------


def make_raw(raw, sources=12, per_source=3, offset=0):
    """Create ``sources`` sub-folders of distinct images."""
    for s in range(sources):
        folder = raw / f"shoot {s + offset}"
        folder.mkdir(parents=True)
        for i in range(per_source):
            noise_image(1000 * (s + offset) + i, (800, 600)).save(folder / f"IMG_{i}.png")


def annotate(workspace, roboflow_style=True):
    """Write a lightsaber + person label for every staged image."""
    labels = workspace / "staging" / "labels" / "train"
    labels.mkdir(parents=True, exist_ok=True)
    (workspace / "staging" / "labels" / "data.yaml").write_text(
        "names: [person, sith_lightsaber]\n")
    for image in (workspace / "staging" / "images").iterdir():
        stem = f"{image.stem}_jpg.rf.abc123" if roboflow_style else image.stem
        target = labels / f"{stem}.txt"
        if not target.exists():
            target.write_text("1 0.5 0.5 0.05 0.6\n0 0.5 0.6 0.3 0.8\n")


def splits_by_source(datasets):
    """Map each original source group to the set of splits its images ended up in."""
    sources = json.loads((datasets / "lightsaber" / "sources.json").read_text())
    found = defaultdict(set)
    for split in cd.SPLITS:
        for image in (datasets / "custom" / "images" / split).glob("lightsaber__*"):
            found[sources[image.with_suffix(".jpg").name]["group"]].add(split)
    return found


def test_end_to_end_no_leakage(tmp_path):
    datasets = tmp_path / "datasets"
    workspace = datasets / "lightsaber"
    raw = workspace / "raw"
    make_raw(raw)
    # Same picture saved in two different source folders -> must be merged.
    noise_image(1000 * 3, (800, 600)).save(raw / "shoot 7" / "reposted.jpg", quality=70)
    # A loose top-level file is its own source.
    noise_image(424242, (800, 600)).save(raw / "loose.jpg")
    # A dalek teammate's file in the shared folder must survive.
    (datasets / "custom" / "images" / "train").mkdir(parents=True)
    keep = datasets / "custom" / "images" / "train" / "dalek__x__y.jpg"
    keep.write_bytes(b"not mine")

    summary = cd.extract(raw, workspace, "lightsaber")
    assert summary["images"] == 12 * 3 + 2
    staged = sorted((workspace / "staging" / "images").iterdir())
    assert all(p.name.startswith("lightsaber__") and p.suffix == ".jpg" for p in staged)
    assert max(Image.open(p).size[0] for p in staged) == 640

    annotate(workspace)
    report = cd.build(workspace, datasets / "custom", "lightsaber")

    assert report["total_images"] == 38
    assert ["shoot-3", "shoot-7"] in report["near_duplicate_merges"]
    for group, splits in splits_by_source(datasets).items():
        assert len(splits) == 1, f"{group} leaked into {splits}"
    assert splits_by_source(datasets)["shoot-3"] == splits_by_source(datasets)["shoot-7"]
    assert all(report["splits"][s]["images"] > 0 for s in cd.SPLITS)
    assert keep.read_bytes() == b"not mine"

    # Labels were remapped by name: sith_lightsaber -> 4, person -> 0.
    label = next((datasets / "custom" / "labels" / "train").glob("lightsaber__*.txt"))
    assert [line.split()[0] for line in label.read_text().splitlines()] == [
        str(LIGHTSABER), str(PERSON)]

    # Adding new sources later must not move any existing image.
    before = json.loads((workspace / "splits.json").read_text())
    make_raw(raw, sources=4, offset=100)
    cd.extract(raw, workspace, "lightsaber")
    annotate(workspace)
    cd.build(workspace, datasets / "custom", "lightsaber")
    after = json.loads((workspace / "splits.json").read_text())
    assert len(after) == len(before) + 12
    assert all(after[name] == split for name, split in before.items())


def test_extract_is_idempotent(tmp_path):
    workspace = tmp_path / "lightsaber"
    make_raw(workspace / "raw", sources=2, per_source=2)
    assert cd.extract(workspace / "raw", workspace, "lightsaber")["newly staged"] == 4
    again = cd.extract(workspace / "raw", workspace, "lightsaber")
    assert again["already staged"] == 4 and "newly staged" not in again


def test_unlabelled_images_are_skipped_or_negative(tmp_path):
    datasets = tmp_path / "datasets"
    workspace = datasets / "lightsaber"
    make_raw(workspace / "raw", sources=6, per_source=1)
    cd.extract(workspace / "raw", workspace, "lightsaber")
    labels = workspace / "staging" / "labels"
    staged = sorted((workspace / "staging" / "images").iterdir())
    (labels / f"{staged[0].stem}.txt").write_text("0 0.5 0.5 0.1 0.5\n")
    (labels / f"{staged[1].stem}.txt").write_text("")  # annotated, no saber

    report = cd.build(workspace, datasets / "custom", "lightsaber", dry_run=True)
    assert report["total_images"] == 2
    assert report["skipped_unlabelled_images"] == 4
    assert sum(s["negative_images"] for s in report["splits"].values()) == 1
    assert not (datasets / "custom").exists()  # dry run writes nothing

    report = cd.build(workspace, datasets / "custom", "lightsaber",
                      missing_as_negative=True, dry_run=True)
    assert report["total_images"] == 6


def test_duplicate_label_exports_are_rejected(tmp_path):
    workspace = tmp_path / "lightsaber"
    make_raw(workspace / "raw", sources=1, per_source=1)
    cd.extract(workspace / "raw", workspace, "lightsaber")
    stem = next((workspace / "staging" / "images").iterdir()).stem
    labels = workspace / "staging" / "labels"
    (labels / f"{stem}_jpg.rf.aaa.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (labels / f"{stem}_jpg.rf.bbb.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(cd.DatasetError, match="more than one label"):
        cd.build(workspace, tmp_path / "custom", "lightsaber")


def test_cli_reports_errors(tmp_path, capsys):
    assert cd.main(["--datasets", str(tmp_path), "build"]) == 1
    assert "run `extract` first" in capsys.readouterr().err


def test_video_frames_share_one_group(tmp_path):
    cv2 = pytest.importorskip("cv2")
    raw = tmp_path / "lightsaber" / "raw"
    raw.mkdir(parents=True)
    path = raw / "duel.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    if not writer.isOpened():
        pytest.skip("OpenCV has no mp4 encoder")
    for frame in range(50):  # 5 s, a bar that moves every frame
        image = np.zeros((240, 320, 3), np.uint8)
        x = 10 + frame * 6
        cv2.rectangle(image, (x, 40), (x + 8, 200), (255, 255, 255), -1)
        writer.write(image)
    writer.release()

    summary = cd.extract(raw, tmp_path / "lightsaber", "lightsaber", every=1.0)
    sources = json.loads((tmp_path / "lightsaber" / "sources.json").read_text())
    assert summary["video frames"] == 5
    assert {record["group"] for record in sources.values()} == {"duel"}
    assert sorted(record["frame"] for record in sources.values()) == [0, 10, 20, 30, 40]
