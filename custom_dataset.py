"""Build the custom lightsaber dataset (YOLO format) for ECEN 4273 Project 2.

The project rules say images from the same source image, video sequence, or
near-duplicate images may never be split across train/val/test. This script
enforces that by grouping images by *source* and by perceptual hash before it
splits, and by locking every image to its split once it has been assigned.

Workflow
--------
1. Put raw media in ``datasets/lightsaber/raw/``. Each sub-folder is one
   source (one video shoot, one photo session, one web page...). Everything
   inside a sub-folder always lands in the same split. Loose files at the top
   level are each their own source. Sources whose name starts with ``neg-``
   are hard negatives (glow sticks, flashlights...): they need no labels.
   ``scrape_images.py`` can fill this folder from Bing Image Search.

2. ``python custom_dataset.py extract`` resizes images and samples video
   frames into ``datasets/lightsaber/staging/images/`` and records where each
   staged image came from in ``datasets/lightsaber/sources.json``.

3. Annotate the staged images in any tool (Roboflow, CVAT, Label Studio,
   LabelImg...) and export **YOLO format** into
   ``datasets/lightsaber/staging/labels/`` (sub-folders are fine).

4. ``python custom_dataset.py build`` validates the labels, maps class names
   to the project IDs from ``prepare_dataset.NAMES``, merges near-duplicates,
   splits the groups 70/15/15 (the same ratios as the COCO subset) and writes
   ``datasets/custom/{images,labels}/{train,val,test}/lightsaber__*``.

5. ``python prepare_dataset.py`` picks up ``datasets/custom`` unchanged.

The same script works for the Dalek class with ``--target dalek``.
"""

import argparse
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from prepare_dataset import DATASETS, NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
SPLITS = ("train", "val", "test")
# Same ratios as prepare_coco() so the custom data matches the COCO subset.
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 76
HELPER_CLASSES = ("person", "cat", "dog")
# Names commonly used in annotation tools that should become "lightsaber".
# Labelling red sabers as "sith_lightsaber" now keeps the Sith-class A-option
# open later without re-annotating; until then they train as "lightsaber".
DEFAULT_ALIASES = {
    "light_saber": "lightsaber",
    "lightsabers": "lightsaber",
    "saber": "lightsaber",
    "sith_lightsaber": "lightsaber",
    "sith_saber": "lightsaber",
    "jedi_lightsaber": "lightsaber",
}
# Files an annotation export may contain that are not per-image labels.
NON_LABEL_FILES = {"classes.txt", "train.txt", "val.txt", "valid.txt", "test.txt"}
ROBOFLOW_SUFFIX = re.compile(r"_(jpe?g|png|bmp|webp|tiff?)\.rf\.[0-9a-z]+$", re.IGNORECASE)
LABEL_STUDIO_PREFIX = re.compile(r"^[0-9a-f]{8}-")


class DatasetError(Exception):
    """Raised for problems the user must fix before the dataset can be built."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def slug(text):
    """Return a filesystem-safe slug that never contains an underscore.

    Underscores are reserved for the ``__`` separator in staged file names,
    so ``target__group__image`` can always be split back apart.
    """
    value = re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-").lower()
    return value or "x"


def normalize_name(name):
    """Normalize a class name: lower case, spaces and dashes become ``_``."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def fit_size(image, max_size):
    """Downscale ``image`` so its longest side is at most ``max_size``."""
    if max_size and max(image.size) > max_size:
        scale = max_size / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def dhash(image, size=8):
    """Return a 64-bit difference hash of a PIL image.

    Near-duplicate images (re-encodes, resizes, adjacent video frames) have
    hashes that differ in only a few bits.
    """
    gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(sum(1 << index for index, bit in enumerate(bits) if bit))


def hamming(a, b):
    """Number of differing bits between two integer hashes."""
    return (a ^ b).bit_count()


def near_duplicate_pairs(hashes, threshold):
    """Return index pairs ``(i, j)`` whose hashes differ by <= ``threshold`` bits."""
    if len(hashes) < 2:
        return []
    values = np.array(hashes, dtype=np.uint64)
    pairs = []
    for i in range(len(values) - 1):
        diff = values[i + 1:] ^ values[i]
        bits = np.unpackbits(diff.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        pairs.extend((i, int(j) + i + 1) for j in np.nonzero(bits <= threshold)[0])
    return pairs


class DisjointSet:
    """Union-find used to merge images into leakage-safe groups."""

    def __init__(self):
        self.parent = {}

    def find(self, item):
        """Return the representative of ``item``'s set."""
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        """Merge the sets containing ``a`` and ``b``."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            # Keep the smaller name as root so results are deterministic.
            if root_b < root_a:
                root_a, root_b = root_b, root_a
            self.parent[root_b] = root_a


def group_images(source_groups, hashes, threshold):
    """Merge images that share a source or are near-duplicates.

    ``source_groups`` maps image name -> source group, ``hashes`` maps image
    name -> dHash. Returns ``(groups, merges)``: image name -> final group
    label, and a list of source-group sets that near-duplicates joined.
    """
    names = sorted(source_groups)
    sets = DisjointSet()
    for name in names:
        sets.union(f"src:{source_groups[name]}", name)
    if threshold >= 0:
        ordered = [hashes[name] for name in names]
        for i, j in near_duplicate_pairs(ordered, threshold):
            sets.union(names[i], names[j])

    members = defaultdict(list)
    for name in names:
        members[sets.find(name)].append(name)

    groups, merges = {}, []
    for items in members.values():
        sources = sorted({source_groups[name] for name in items})
        label = sources[0]
        if len(sources) > 1:
            merges.append(sources)
        for name in items:
            groups[name] = label
    return groups, sorted(merges)


def assign_splits(group_sizes, locked=None, seed=SEED, ratios=RATIOS):
    """Assign whole groups to splits so image counts approach ``ratios``.

    ``locked`` maps group -> split for groups that already have a split
    (from ``splits.json``); those never move. Remaining groups are placed
    largest first into whichever split is furthest below its target.
    """
    locked = dict(locked or {})
    total = sum(group_sizes.values())
    counts = Counter()
    for group, split in locked.items():
        counts[split] += group_sizes.get(group, 0)

    free = sorted(group for group in group_sizes if group not in locked)
    random.Random(seed).shuffle(free)
    free.sort(key=lambda group: group_sizes[group], reverse=True)  # stable

    assignment = dict(locked)
    for group in free:
        split = max(SPLITS, key=lambda s: (ratios[s] * total - counts[s], -SPLITS.index(s)))
        assignment[group] = split
        counts[split] += group_sizes[group]
    return {group: assignment[group] for group in group_sizes}


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------


def label_key(stem, target):
    """Match key for an image or label file name.

    Annotation tools rename files on export: Roboflow appends
    ``_jpg.rf.<hash>`` and Label Studio prepends ``<hash>-``. Strip both so
    labels can be matched back to staged images.
    """
    stem = ROBOFLOW_SUFFIX.sub("", stem)
    prefix = f"{target}__"
    index = stem.find(prefix)
    if index >= 0:
        return stem[index:]
    return LABEL_STUDIO_PREFIX.sub("", stem)


def index_labels(labels_dir, target):
    """Return ``(labels, duplicates)``: match key -> label path, and repeated keys."""
    labels, duplicates = {}, []
    if not labels_dir.is_dir():
        return labels, duplicates
    for path in sorted(labels_dir.rglob("*.txt")):
        if path.name.lower() in NON_LABEL_FILES:
            continue
        key = label_key(path.stem, target)
        if key in labels:
            duplicates.append(key)
            continue
        labels[key] = path
    return labels, duplicates


def _names_from_file(path):
    """Read class names from classes.txt, obj.names, data.yaml or notes.json."""
    if path.suffix in {".yaml", ".yml"}:
        names = (yaml.safe_load(path.read_text()) or {}).get("names")
        if isinstance(names, dict):
            return [names[key] for key in sorted(names, key=int)]
        return list(names) if names else None
    if path.suffix == ".json":
        categories = json.loads(path.read_text()).get("categories", [])
        return [c["name"] for c in sorted(categories, key=lambda c: c["id"])] or None
    return [line.strip() for line in path.read_text().splitlines() if line.strip()] or None


def read_class_names(*folders):
    """Find the class-name list an annotation export shipped with.

    Returns ``None`` if no names file exists. Raises ``DatasetError`` if two
    names files disagree.
    """
    found = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for pattern in ("classes.txt", "obj.names", "data.yaml", "notes.json"):
            for path in sorted(folder.rglob(pattern)):
                names = _names_from_file(path)
                if names:
                    found[path] = names
    distinct = {tuple(names) for names in found.values()}
    if len(distinct) > 1:
        listing = "\n".join(f"  {path}: {names}" for path, names in found.items())
        raise DatasetError(f"Class-name files disagree:\n{listing}")
    return list(distinct.pop()) if distinct else None


def build_class_map(source_names, target, aliases=None, drops=()):
    """Map annotation-tool class IDs to project class IDs by name.

    Returns ``{source_id: project_id or None}``; ``None`` means drop the box.
    With no names file, a single-class export is assumed (ID 0 = target).
    """
    project = {normalize_name(name): index for index, name in enumerate(NAMES)}
    if normalize_name(target) not in project:
        raise DatasetError(f"Unknown target {target!r}; expected one of {NAMES}")
    if source_names is None:
        return {0: project[normalize_name(target)]}

    aliases = {normalize_name(k): normalize_name(v) for k, v in (aliases or {}).items()}
    drops = {normalize_name(name) for name in drops}
    mapping, unknown = {}, []
    for source_id, name in enumerate(source_names):
        key = normalize_name(name)
        if key in drops:
            mapping[source_id] = None
            continue
        key = aliases.get(key, key)
        if key in project:
            mapping[source_id] = project[key]
        else:
            unknown.append(name)
    if unknown:
        raise DatasetError(
            f"Label classes {unknown} do not match project classes {NAMES}. "
            "Use --alias NAME=lightsaber to rename or --drop NAME to ignore."
        )
    return mapping


def parse_label_file(path, class_map):
    """Parse one YOLO label file into ``[(class_id, cx, cy, w, h), ...]``.

    Accepts boxes (5 values) and polygons (class + x/y pairs, as Roboflow
    segmentation exports); polygons become their bounding box. Boxes are
    clipped to the image. Returns ``(boxes, warnings)``.
    """
    boxes, warnings = [], []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        where = f"{path}:{number}"
        try:
            source_id = int(float(fields[0]))
            values = [float(value) for value in fields[1:]]
        except ValueError:
            raise DatasetError(f"{where}: not a YOLO label line: {line!r}") from None

        if len(values) == 4:
            cx, cy, w, h = values
            left, top, right, bottom = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[0::2], values[1::2]
            left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        else:
            raise DatasetError(f"{where}: expected 'class cx cy w h', got {line!r}")

        if source_id not in class_map:
            raise DatasetError(f"{where}: class ID {source_id} is not in the class names")
        class_id = class_map[source_id]
        if class_id is None:
            continue
        if min(left, top) < -0.02 or max(right, bottom) > 1.02:
            raise DatasetError(
                f"{where}: coordinates outside 0-1; export normalized YOLO labels, "
                "not pixel coordinates"
            )
        left, top = max(0.0, left), max(0.0, top)
        right, bottom = min(1.0, right), min(1.0, bottom)
        if right <= left or bottom <= top:
            warnings.append(f"{where}: dropped zero-area box")
            continue
        boxes.append(
            (class_id, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        )
    return boxes, warnings


def format_boxes(boxes):
    """Format boxes like prepare_dataset.py does for COCO labels."""
    return "".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in boxes)


# --------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------


def _source_group(rel):
    """Sub-folder name for files in a sub-folder, else the file's own stem."""
    return slug(rel.parts[0] if len(rel.parts) > 1 else rel.stem)


def _inner_stem(rel):
    """File path inside its source group, as a slug."""
    parts = rel.with_suffix("").parts
    return slug("-".join(parts[1:] if len(parts) > 1 else parts))


def _video_frames(path, every, max_frames, dedupe_threshold):
    """Yield ``(frame_index, PIL image)`` sampled from a video file."""
    import cv2  # Imported here so tests and `build` do not need OpenCV.

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise DatasetError(f"Cannot open video {path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps * every))
        if max_frames and frame_count > 0:
            step = max(step, math.ceil(frame_count / max_frames))

        kept, last_hash, index = 0, None, -1
        while not max_frames or kept < max_frames:
            index += 1
            if not capture.grab():
                break
            if index % step:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_hash = dhash(image)
            # Skip frames where nothing moved (static camera, paused video).
            if last_hash is not None and hamming(frame_hash, last_hash) <= dedupe_threshold:
                continue
            last_hash = frame_hash
            kept += 1
            yield index, image
    finally:
        capture.release()


def extract(raw_dir, workspace, target, every=1.0, max_frames=40, max_size=640,
            dedupe_threshold=3):
    """Stage raw images and sampled video frames for annotation.

    Re-running is safe: staged files that already exist are left untouched,
    so annotations made on them stay valid. Returns a summary dict.
    """
    if not raw_dir.is_dir():
        raise DatasetError(f"Raw folder {raw_dir} does not exist")
    images_dir = workspace / "staging" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (workspace / "staging" / "labels").mkdir(parents=True, exist_ok=True)
    sources_path = workspace / "sources.json"
    sources = json.loads(sources_path.read_text()) if sources_path.is_file() else {}

    summary = Counter()
    used = set()

    def stage(base, image, record):
        name = f"{base}.jpg"
        counter = 1
        while name in used:
            counter += 1
            name = f"{base}-{counter}.jpg"
        used.add(name)
        output = images_dir / name
        if output.exists():
            summary["already staged"] += 1
        else:
            fit_size(image, max_size).save(output, quality=92)
            summary["newly staged"] += 1
        sources[name] = record

    files = sorted(
        path for path in raw_dir.rglob("*")
        if path.is_file() and not any(p.startswith(".") for p in path.relative_to(raw_dir).parts)
    )
    for path in files:
        rel = path.relative_to(raw_dir)
        group, inner = _source_group(rel), _inner_stem(rel)
        suffix = path.suffix.lower()
        base = f"{target}__{group}__{inner}"
        if suffix in IMAGE_EXTS:
            try:
                with Image.open(path) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
            except OSError as error:
                print(f"WARNING: skipping unreadable image {rel}: {error}")
                summary["unreadable"] += 1
                continue
            stage(base, image, {"group": group, "source": rel.as_posix(), "frame": None})
            summary["images"] += 1
        elif suffix in VIDEO_EXTS:
            frames = 0
            for index, image in _video_frames(path, every, max_frames, dedupe_threshold):
                stage(f"{base}-f{index:06d}", image,
                      {"group": group, "source": rel.as_posix(), "frame": index})
                frames += 1
            print(f"  {rel}: {frames} frames")
            summary["video frames"] += frames
            summary["videos"] += 1
        else:
            summary["ignored files"] += 1

    sources_path.write_text(json.dumps(dict(sorted(sources.items())), indent=2) + "\n")
    summary["source groups"] = len({record["group"] for record in sources.values()})
    return dict(summary)


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def autolabeler(images, cache_dir, model_path, conf):
    """Pseudo-label person/cat/dog with a COCO-pretrained YOLO model.

    Lightsaber photos almost always contain people. If those people are not
    labelled, the model is taught that they are background, which hurts the
    person class. Results are cached in ``staging/autolabels`` so the
    pretrained model only runs once per image.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending = [path for path in images if not (cache_dir / f"{path.stem}.txt").exists()]
    if pending:
        from ultralytics import YOLO  # Heavy import, only when requested.

        model = YOLO(model_path)
        wanted = {
            model_id: NAMES.index(name)
            for model_id, name in model.names.items() if name in HELPER_CLASSES
        }
        print(f"Auto-labelling {len(pending)} images with {model_path}...")
        for start in range(0, len(pending), 16):
            batch = pending[start:start + 16]
            results = model.predict([str(p) for p in batch], conf=conf,
                                    classes=list(wanted), verbose=False)
            for path, result in zip(batch, results):
                boxes = [
                    (wanted[int(c)], *map(float, xywh))
                    for c, xywh in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())
                ]
                (cache_dir / f"{path.stem}.txt").write_text(format_boxes(boxes))

    identity = {i: i for i in range(len(NAMES))}
    return {path.name: parse_label_file(cache_dir / f"{path.stem}.txt", identity)[0]
            for path in images}


def build(workspace, output_root, target, aliases=None, drops=(), label_names=None,
          hash_threshold=5, seed=SEED, reshuffle=False, missing_as_negative=False,
          autolabel=False, autolabel_model="yolo26n.pt", autolabel_conf=0.5,
          dry_run=False):
    """Validate annotations, split leakage-safely and write ``datasets/custom``.

    Returns the report dict that is also written to ``<workspace>/report.json``.
    """
    images_dir = workspace / "staging" / "images"
    labels_dir = workspace / "staging" / "labels"
    if not images_dir.is_dir():
        raise DatasetError(f"{images_dir} does not exist; run `extract` first")
    sources_path = workspace / "sources.json"
    sources = json.loads(sources_path.read_text()) if sources_path.is_file() else {}
    lock_path = workspace / "splits.json"
    lock = {} if reshuffle or not lock_path.is_file() else json.loads(lock_path.read_text())
    prefix = f"{target}__"

    # 1. Class names -> project IDs.
    names = label_names or read_class_names(labels_dir, workspace / "staging")
    if names is None:
        print(f"WARNING: no classes.txt/data.yaml found; assuming class 0 = {target}")
    class_map = build_class_map(names, target, {**DEFAULT_ALIASES, **(aliases or {})}, drops)

    # 2. Match images to labels.
    labels, duplicates = index_labels(labels_dir, target)
    if duplicates:
        raise DatasetError(
            f"{len(duplicates)} images have more than one label file (e.g. "
            f"{duplicates[0]}). Export without augmentation / duplicates."
        )
    warnings, boxes, hashes, source_groups, skipped = [], {}, {}, {}, []
    unknown_source = 0
    output_names = {}
    for path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        label = labels.get(label_key(path.stem, target))
        record = sources.get(path.name)
        group = record["group"] if record else f"unsourced-{slug(path.stem)}"
        # Sources named neg-* are hard negatives: no label file means "no objects".
        if label is None and not (missing_as_negative or group.startswith("neg-")):
            skipped.append(path.name)
            continue
        try:
            with Image.open(path) as image:
                hashes[path.name] = dhash(ImageOps.exif_transpose(image))
        except OSError as error:
            warnings.append(f"{path.name}: unreadable image ({error})")
            continue
        if label is None:
            boxes[path.name] = []
        else:
            boxes[path.name], file_warnings = parse_label_file(label, class_map)
            warnings.extend(file_warnings)
        if record is None:
            unknown_source += 1
        source_groups[path.name] = group
        output = path.stem if path.stem.startswith(prefix) else f"{prefix}misc__{slug(path.stem)}"
        if output in output_names.values():
            raise DatasetError(f"Two staged images map to output name {output}")
        output_names[path.name] = output

    if not boxes:
        raise DatasetError(
            f"No annotated images found. Put YOLO label files in {labels_dir} "
            "(one .txt per image, same name as the image)."
        )

    # 3. Optional person/cat/dog pseudo-labels for images a human did not label them on.
    auto_boxes = 0
    if autolabel:
        helper_ids = {NAMES.index(name) for name in HELPER_CLASSES}
        need = [images_dir / name for name, items in boxes.items()
                if not any(c in helper_ids for c, *_ in items)]
        for name, extra in autolabeler(need, workspace / "staging" / "autolabels",
                                      autolabel_model, autolabel_conf).items():
            boxes[name] = boxes[name] + extra
            auto_boxes += len(extra)

    # 4. Leakage-safe groups and splits.
    groups, merges = group_images(source_groups, hashes, hash_threshold)
    members = defaultdict(list)
    for name, group in groups.items():
        members[group].append(name)
    locked = {}
    for group, items in members.items():
        previous = {lock[output_names[n]] for n in items if output_names[n] in lock}
        if len(previous) > 1:
            raise DatasetError(
                f"Group {group} now contains images already locked to {sorted(previous)} "
                "(a new near-duplicate links them). Remove the new image or use "
                "--reshuffle (only before you have looked at test results)."
            )
        if previous:
            locked[group] = previous.pop()
    split_of_group = assign_splits({g: len(v) for g, v in members.items()}, locked, seed)
    split_of = {name: split_of_group[groups[name]] for name in boxes}

    # 5. Report.
    target_id = NAMES.index(target)
    report = {"target": target, "settings": {
        "hash_threshold": hash_threshold, "seed": seed, "ratios": RATIOS,
        "autolabel": autolabel, "class_names": names}, "splits": {}}
    for split in SPLITS:
        names_in = [n for n in boxes if split_of[n] == split]
        per_class = Counter(NAMES[c] for n in names_in for c, *_ in boxes[n])
        report["splits"][split] = {
            "images": len(names_in),
            "groups": len({groups[n] for n in names_in}),
            "images_with_target": sum(any(c == target_id for c, *_ in boxes[n]) for n in names_in),
            "negative_images": sum(not boxes[n] for n in names_in),
            "boxes": {name: per_class.get(name, 0) for name in NAMES},
        }
    total = len(boxes)
    largest = max(len(v) for v in members.values())
    report.update({
        "total_images": total,
        "total_groups": len(members),
        "largest_group": largest,
        "near_duplicate_merges": merges,
        "auto_labelled_boxes": auto_boxes,
        "skipped_unlabelled_images": len(skipped),
        "images_without_source_record": unknown_source,
        "warnings": warnings,
    })

    checks = []
    for split in SPLITS:
        share = report["splits"][split]["images"] / total
        if abs(share - RATIOS[split]) > 0.05:
            checks.append(f"{split} has {share:.0%} of images (target {RATIOS[split]:.0%}); "
                          "add more independent sources")
        if report["splits"][split]["images_with_target"] == 0:
            checks.append(f"{split} has no {target} boxes")
    if largest > 0.15 * total:
        checks.append(f"largest group has {largest}/{total} images; one source dominates")
    if not autolabel and sum(s["boxes"]["person"] for s in report["splits"].values()) == 0:
        checks.append("no person boxes in custom images; people in these photos will be "
                      "learned as background. Label them or use --autolabel")
    report["checks"] = checks

    _print_report(report, skipped)
    if dry_run:
        print("Dry run: nothing written.")
        return report

    # 6. Write datasets/custom, replacing only this target's files.
    for split in SPLITS:
        for kind in ("images", "labels"):
            folder = output_root / kind / split
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob(f"{prefix}*"):
                old.unlink()
    for name, items in boxes.items():
        split, stem = split_of[name], output_names[name]
        source = images_dir / name
        shutil.copy2(source, output_root / "images" / split / f"{stem}{source.suffix.lower()}")
        (output_root / "labels" / split / f"{stem}.txt").write_text(format_boxes(items))

    new_lock = {output_names[n]: split_of[n] for n in boxes}
    if not reshuffle:
        # Keep locks for images that are temporarily missing so they cannot drift.
        new_lock = {**lock, **new_lock}
    lock_path.write_text(json.dumps(dict(sorted(new_lock.items())), indent=2) + "\n")
    (workspace / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {total} images to {output_root}; report: {workspace / 'report.json'}")
    return report


def _print_report(report, skipped):
    """Print a compact per-split summary."""
    print(f"\n{report['target']} dataset: {report['total_images']} images in "
          f"{report['total_groups']} leakage-safe groups")
    header = f"{'split':<6}{'images':>8}{'groups':>8}{'w/ target':>11}{'negative':>10}  boxes"
    print(header)
    for split, stats in report["splits"].items():
        counts = ", ".join(f"{k}={v}" for k, v in stats["boxes"].items() if v)
        print(f"{split:<6}{stats['images']:>8}{stats['groups']:>8}"
              f"{stats['images_with_target']:>11}{stats['negative_images']:>10}  {counts}")
    if report["near_duplicate_merges"]:
        print(f"Near-duplicates joined {len(report['near_duplicate_merges'])} sets of sources, e.g. "
              f"{report['near_duplicate_merges'][0]}")
    if skipped:
        print(f"Skipped {len(skipped)} staged images with no label file (not annotated yet), "
              f"e.g. {skipped[0]}")
    for warning in report["warnings"][:10]:
        print(f"WARNING: {warning}")
    for check in report["checks"]:
        print(f"CHECK: {check}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _pair(text):
    """Parse ``OLD=NEW`` for --alias."""
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=PROJECT_CLASS")
    old, new = text.split("=", 1)
    return old, new


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", default="lightsaber", choices=["lightsaber", "dalek"])
    parser.add_argument("--datasets", type=Path, default=DATASETS,
                        help="datasets folder (default: repo datasets/)")
    commands = parser.add_subparsers(dest="command", required=True)

    ex = commands.add_parser("extract", help="stage raw images/videos for annotation")
    ex.add_argument("--raw", type=Path, help="raw folder (default: datasets/<target>/raw)")
    ex.add_argument("--every", type=float, default=1.0, help="seconds between video frames")
    ex.add_argument("--max-frames-per-video", type=int, default=40)
    ex.add_argument("--max-size", type=int, default=640, help="longest side in pixels")
    ex.add_argument("--dedupe-threshold", type=int, default=3,
                    help="skip video frames within this many dHash bits of the last kept one")

    bd = commands.add_parser("build", help="validate labels, split, write datasets/custom")
    bd.add_argument("--alias", type=_pair, action="append", default=[],
                    help="map an annotation class name to a project class, e.g. saber=lightsaber")
    bd.add_argument("--drop", action="append", default=[], help="annotation class to ignore")
    bd.add_argument("--label-names", help="comma-separated class names if the export has none")
    bd.add_argument("--hash-threshold", type=int, default=5,
                    help="dHash bits for near-duplicates (-1 disables)")
    bd.add_argument("--seed", type=int, default=SEED)
    bd.add_argument("--reshuffle", action="store_true",
                    help="ignore splits.json and re-split everything")
    bd.add_argument("--missing-as-negative", action="store_true",
                    help="treat every image with no label file as a background image "
                         "(neg-* sources always are)")
    bd.add_argument("--autolabel", action="store_true",
                    help="pseudo-label person/cat/dog with a pretrained COCO model")
    bd.add_argument("--autolabel-model", default="yolo26n.pt")
    bd.add_argument("--autolabel-conf", type=float, default=0.5)
    bd.add_argument("--dry-run", action="store_true", help="report only, write nothing")

    args = parser.parse_args(argv)
    workspace = args.datasets / args.target
    try:
        if args.command == "extract":
            summary = extract(args.raw or workspace / "raw", workspace, args.target,
                              args.every, args.max_frames_per_video, args.max_size,
                              args.dedupe_threshold)
            print("Staged:", ", ".join(f"{k}={v}" for k, v in summary.items()))
            print(f"Annotate {workspace / 'staging' / 'images'} and export YOLO labels to "
                  f"{workspace / 'staging' / 'labels'}")
        else:
            build(workspace, args.datasets / "custom", args.target,
                  aliases=dict(args.alias), drops=args.drop,
                  label_names=args.label_names.split(",") if args.label_names else None,
                  hash_threshold=args.hash_threshold, seed=args.seed,
                  reshuffle=args.reshuffle, missing_as_negative=args.missing_as_negative,
                  autolabel=args.autolabel, autolabel_model=args.autolabel_model,
                  autolabel_conf=args.autolabel_conf, dry_run=args.dry_run)
    except DatasetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
