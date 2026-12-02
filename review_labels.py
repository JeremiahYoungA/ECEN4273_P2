"""Find likely lightsaber labelling mistakes using a trained model.

Runs the team's trained model over the lightsaber images in
``datasets/custom`` and compares its lightsaber boxes with the labels. Images
where they disagree most are listed first in an HTML report, with the labels
drawn in green and the model's boxes in red, so a person can quickly decide
whether the *label* is wrong (fix it in Roboflow) or the *model* is wrong
(leave it; that is what more training data is for).

What gets flagged:

* **box mismatch**  - the model found the saber but the boxes overlap with
  IoU < 0.5. Usually an inconsistent label (glow included or not, hilt cut
  off, loose box). These cost AP@50 directly.
* **missed**        - a labelled saber the model did not find at all. Check
  that it really is a lit lightsaber; otherwise it is just a hard example.
* **unlabelled?**   - a confident model box with no label. Often a saber
  you forgot to box. On ``neg-web`` images it can mean the "negative"
  contains a lightsaber and should be deleted.
* **tiny box / whole-image box** - label sanity checks that need no model.

The test split is excluded by default: fixing only the test labels the model
disagrees with would make the reported test score look better than it is.
Review test labels blind (without the model), if at all.

Usage::

    python review_labels.py --model best.pt
    start datasets\\lightsaber\\review\\report.html      (Windows)
"""

import argparse
import csv
import html
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from custom_dataset import parse_label_file
from prepare_dataset import DATASETS, NAMES

TARGET = NAMES.index("lightsaber")
PREFIX = "lightsaber__"
IOU_OK = 0.5     # AP@50 counts a detection as correct at this IoU
IOU_NEAR = 0.1   # below this a prediction is about a different object
STRONG = 0.5     # confidence at which an unlabelled prediction is suspicious


def xywhn_to_xyxy(box):
    """Convert normalized ``(cx, cy, w, h)`` to ``(x1, y1, x2, y2)``."""
    cx, cy, w, h = box
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def iou(a, b):
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(labels, preds, iou_near=IOU_NEAR):
    """Greedily pair label boxes with predicted boxes by IoU.

    ``labels`` is a list of xyxy boxes, ``preds`` a list of ``(xyxy, conf)``.
    Returns ``(pairs, missed, extra)``: ``[(label_i, pred_i, iou)]`` and the
    indices of unpaired labels and predictions.
    """
    candidates = sorted(
        ((iou(lab, pred[0]), li, pi) for li, lab in enumerate(labels)
         for pi, pred in enumerate(preds)),
        reverse=True,
    )
    used_l, used_p, pairs = set(), set(), []
    for overlap, li, pi in candidates:
        if overlap < iou_near:
            break
        if li in used_l or pi in used_p:
            continue
        used_l.add(li)
        used_p.add(pi)
        pairs.append((li, pi, overlap))
    missed = [i for i in range(len(labels)) if i not in used_l]
    extra = [i for i in range(len(preds)) if i not in used_p]
    return pairs, missed, extra


def assess(labels, preds, negative=False):
    """Return ``(score, issues)`` for one image; higher score = look first.

    ``labels`` are normalized xywh lightsaber boxes, ``preds`` are
    ``(xyxy, conf)`` lightsaber predictions.
    """
    label_boxes = [xywhn_to_xyxy(box) for box in labels]
    pairs, missed, extra = match(label_boxes, preds)
    issues = []
    for _, _, overlap in pairs:
        if overlap < IOU_OK:
            issues.append(("box mismatch", f"IoU {overlap:.2f}", 1.0 - overlap))
    for _ in missed:
        issues.append(("missed", "no model box", 1.0))
    for pi in extra:
        conf = preds[pi][1]
        if conf >= STRONG:
            kind = "saber in negative?" if negative else "unlabelled?"
            issues.append((kind, f"conf {conf:.2f}", conf + (0.5 if negative else 0.0)))
    for _, _, w, h in labels:
        if w * h < 0.002:
            issues.append(("tiny box", f"{w:.3f}x{h:.3f}", 0.5))
        if w > 0.97 and h > 0.97:
            issues.append(("whole-image box", "", 0.3))
    return sum(weight for *_, weight in issues), issues


def draw(image_path, labels, preds, output, max_side=640):
    """Save a copy of the image with labels (green) and predictions (red)."""
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    scale = min(1.0, max_side / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    width, height = image.size
    pen = ImageDraw.Draw(image)
    for box in labels:
        x1, y1, x2, y2 = xywhn_to_xyxy(box)
        pen.rectangle([x1 * width, y1 * height, x2 * width, y2 * height],
                      outline=(0, 230, 0), width=3)
    for (x1, y1, x2, y2), conf in preds:
        pen.rectangle([x1 * width, y1 * height, x2 * width, y2 * height],
                      outline=(255, 40, 40), width=2)
        pen.text((x1 * width + 3, y1 * height + 2), f"{conf:.2f}", fill=(255, 40, 40))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=85)


def collect(custom_dir, splits):
    """Yield ``(split, image_path, lightsaber_label_boxes)`` for review."""
    identity = {i: i for i in range(len(NAMES))}
    for split in splits:
        for image in sorted((custom_dir / "images" / split).glob(f"{PREFIX}*")):
            label = custom_dir / "labels" / split / f"{image.stem}.txt"
            boxes = parse_label_file(label, identity)[0] if label.is_file() else []
            yield split, image, [tuple(b[1:]) for b in boxes if b[0] == TARGET]


def predict(model_path, paths, imgsz):
    """Run the model; return ``{path: [(xyxy_normalized, conf), ...]}``."""
    from ultralytics import YOLO  # heavy import, only when the script runs

    model = YOLO(model_path)
    target = [i for i, name in model.names.items() if name == "lightsaber"]
    if not target:
        raise SystemExit(f"{model_path} has no 'lightsaber' class: {model.names}")
    found = {}
    for start in range(0, len(paths), 32):
        batch = paths[start:start + 32]
        results = model.predict([str(p) for p in batch], imgsz=imgsz, conf=IOU_NEAR,
                                classes=target, verbose=False)
        for path, result in zip(batch, results):
            found[path] = [
                (tuple(box), conf) for box, conf in
                zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())
            ]
        print(f"  {min(start + 32, len(paths))}/{len(paths)} images")
    return found


def write_report(rows, out_dir, checked):
    """Write ``report.html`` and ``issues.csv`` into ``out_dir``."""
    counts = {}
    for row in rows:
        for kind, *_ in row["issues"]:
            counts[kind] = counts.get(kind, 0) + 1
    summary = ", ".join(f"{kind}: {n}" for kind, n in sorted(counts.items())) or "none"

    with (out_dir / "issues.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "image", "score", "issues"])
        for row in rows:
            writer.writerow([row["split"], row["name"], f"{row['score']:.2f}",
                             "; ".join(f"{k} ({d})" if d else k for k, d, _ in row["issues"])])

    cards = []
    for row in rows:
        items = "".join(
            f"<li><b>{html.escape(kind)}</b> {html.escape(detail)}</li>"
            for kind, detail, _ in row["issues"]
        )
        search = row["name"].split("__")[1] if "__" in row["name"] else row["name"]
        cards.append(
            f'<div class="card"><img src="images/{html.escape(row["name"])}" loading="lazy">'
            f'<div class="meta"><code>{html.escape(search)}</code> <span>{row["split"]}</span>'
            f"<ul>{items}</ul></div></div>"
        )
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Lightsaber label review</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #111; color: #eee; }}
h1 {{ font-size: 20px; margin: 0 0 4px; }} p {{ color: #bbb; max-width: 900px; }}
.legend b.g {{ color: #3e3; }} .legend b.r {{ color: #f55; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }}
.card {{ background: #1d1d1d; border-radius: 8px; overflow: hidden; }}
.card img {{ width: 100%; display: block; }}
.meta {{ padding: 8px 12px; font-size: 14px; }} .meta span {{ color: #999; float: right; }}
.meta ul {{ margin: 6px 0 0; padding-left: 18px; }} code {{ color: #9cf; }}
</style></head><body>
<h1>Lightsaber label review: {len(rows)} of {checked} images flagged</h1>
<p class="legend"><b class="g">Green</b> = your label, <b class="r">red</b> = model (confidence).
Flags: {html.escape(summary)}.</p>
<p>For each card decide: is the <b>label</b> wrong (fix it in Roboflow; search the blue name)
or is the <b>model</b> wrong (leave it)? Rule: one tight box per <i>lit</i> saber, hilt end to
blade tip, bright blade only (not the soft glow). Delete <code>neg-web</code> images that contain a saber.</p>
<div class="grid">{''.join(cards)}</div></body></html>
"""
    (out_dir / "report.html").write_text(page, encoding="utf-8")


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="trained weights, e.g. best.pt")
    parser.add_argument("--imgsz", type=int, default=320, help="same size the model was trained at")
    parser.add_argument("--splits", default="train,val", help="comma-separated splits to review")
    parser.add_argument("--allow-test", action="store_true",
                        help="permit reviewing the test split with the model (biases test scores)")
    parser.add_argument("--top", type=int, default=150, help="max images in the report")
    parser.add_argument("--custom", type=Path, default=DATASETS / "custom")
    parser.add_argument("--out", type=Path, default=DATASETS / "lightsaber" / "review")
    args = parser.parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in splits and not args.allow_test:
        print("ERROR: reviewing test labels with the model biases the test score. "
              "Leave test out, or pass --allow-test if you really mean it.", file=sys.stderr)
        return 1
    items = list(collect(args.custom, splits))
    if not items:
        print(f"ERROR: no {PREFIX}* images in {args.custom}; run custom_dataset.py build",
              file=sys.stderr)
        return 1

    print(f"Running {args.model} on {len(items)} images (imgsz={args.imgsz})...")
    predictions = predict(args.model, [path for _, path, _ in items], args.imgsz)

    rows = []
    for split, path, labels in items:
        score, issues = assess(labels, predictions[path], negative="__neg-" in path.name)
        if issues:
            rows.append({"split": split, "path": path, "name": path.name, "labels": labels,
                         "score": score, "issues": issues})
    rows.sort(key=lambda row: row["score"], reverse=True)
    rows = rows[:args.top]

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for old in (args.out / "images").glob("*"):
        old.unlink()
    for row in rows:
        draw(row["path"], row["labels"], predictions[row["path"]], args.out / "images" / row["name"])
    write_report(rows, args.out, len(items))
    print(f"Flagged {len(rows)} images. Open {args.out / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
