import argparse
import json
import random
from pathlib import Path

import yaml
from ultralytics import YOLO


def prepare_coco_subset(model, split, samples, output):
    targets = {0: "person", 1: "cat", 2: "dog"}

    for class_id, name in targets.items():
        if model.names.get(class_id) != name:
            raise ValueError("Expected model IDs: 0=person, 1=cat, 2=dog")

    root = Path("datasets/coco").resolve()
    source_manifest = root / f"{split}.txt"

    # The original manifest contains paths from the training machine.
    images = [
        root / "images" / split / Path(line.strip()).name
        for line in source_manifest.read_text().splitlines()
        if line.strip()
    ]

    if not 1 <= samples <= len(images):
        raise ValueError(f"samples must be between 1 and {len(images)}")

    selected = sorted(random.Random(42).sample(sorted(images), samples))
    counts = dict.fromkeys(targets.values(), 0)

    for image in selected:
        label = root / "labels" / split / f"{image.stem}.txt"
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image or label for {image}")

        for line in label.read_text().splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[targets[class_id]] += 1

    manifest = output / "validation-images.txt"
    manifest.write_text("".join(f"{image}\n" for image in selected))

    configuration = output / "data.yaml"
    configuration.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": str(manifest),
                "val": str(manifest),
                "names": model.names,
            }
        )
    )

    print(f"Validating {len(selected)} COCO {split} images")
    print(f"Ground-truth objects: {counts}")
    if split == "train":
        print("These scores are from training images.")

    return configuration, list(targets), {
        "dataset": "Prepared COCO2017 subset",
        "images": len(selected),
        "seed": 42,
        "ground_truth_counts": counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--data", type=Path, help="Dataset YAML to evaluate")
    parser.add_argument("--samples", type=int, help="COCO sample count (default: 200)")
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.data is not None and args.samples is not None:
        parser.error("--samples applies to COCO sampling. --data uses the full split.")

    model = YOLO(args.model)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.data is not None:
        split = args.split or "test"
        configuration = args.data.resolve(strict=True)
        evaluation_split = split
        classes = None
        metadata = {"dataset": str(configuration)}
        print(f"Evaluating the full {split} split from {configuration}")
    else:
        split = args.split or "train"
        samples = 200 if args.samples is None else args.samples
        configuration, classes, metadata = prepare_coco_subset(
            model, split, samples, output
        )

        # The sampled COCO images are listed under val in the generated YAML.
        evaluation_split = "val"

    metrics = model.val(
        data=str(configuration),
        split=evaluation_split,
        classes=classes,
        device="cpu",
        batch=1,
        workers=0,
        imgsz=320,
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    per_class = {}
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, ap50, ap = metrics.box.class_result(index)
        per_class[model.names[int(class_id)]] = {
            "precision": float(precision),
            "recall": float(recall),
            "AP50": float(ap50),
            "AP50_95": float(ap),
        }

    summary = {
        **metadata,
        "split": split,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class": per_class,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"{split} mAP@0.5: {metrics.box.map50:.4f}")


if __name__ == "__main__":
    main()