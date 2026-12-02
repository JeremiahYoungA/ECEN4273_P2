"""Draw YOLO detections on each frame of a video and save an annotated MP4."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source MP4")
    parser.add_argument("output", type=Path, help="Annotated MP4 to save")
    parser.add_argument("--model", default="best.pt")
    parser.add_argument("--device", help="Inference device, such as 0 or cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if args.output.suffix.lower() != ".mp4":
        parser.error("Output must have an .mp4 extension")

    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)

    target_names = {"person", "cat", "dog", "dalek", "lightsaber"}
    target_classes = {
        class_id: name.lower()
        for class_id, name in model.names.items()
        if name.lower() in target_names
    }
    if not target_classes:
        raise RuntimeError("Model has none of the requested classes")
    target_ids = list(target_classes)
    missing = target_names - set(target_classes.values())
    if missing:
        print("Classes absent from the model:", ", ".join(sorted(missing)))

    cap = cv2.VideoCapture(str(args.input))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {args.input}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Cannot determine frame rate: {args.input}")

        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read the first frame: {args.input}")
        height, width = frame.shape[:2]

        # Publish the output only after inference and encoding finish.
        with TemporaryDirectory(dir=args.output.parent) as temp_dir:
            temp_output = Path(temp_dir) / "annotated.mp4"
            writer = cv2.VideoWriter(
                str(temp_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            try:
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {args.output}")

                frame_count = 0
                while ok:
                    result = model.predict(
                        frame,
                        device=device,
                        classes=target_ids,
                        conf=args.conf,
                        imgsz=args.imgsz,
                        verbose=False,
                    )[0]
                    writer.write(result.plot())
                    frame_count += 1
                    ok, frame = cap.read()
            finally:
                writer.release()

            temp_output.replace(args.output)
    finally:
        cap.release()

    print(f"Saved {frame_count} frames to {args.output} ({width}x{height} at {fps:g} fps)")


if __name__ == "__main__":
    main()
