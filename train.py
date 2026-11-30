import os
from pathlib import Path
from ultralytics import YOLO

workspace = Path(os.environ.get("WORKSPACE", os.getcwd()))
build_number = os.environ.get("BUILD_NUMBER", "local")

try:
    epochs = int(os.environ.get("EPOCHS", "100"))
except ValueError:
    raise SystemExit("EPOCHS must be a positive integer.")

if epochs < 1:
    raise SystemExit("EPOCHS must be a positive integer.")

model = YOLO("architectures/yolo26n-embedded.yaml").load("yolo26n.pt")

model.train(
    data="datasets/project.yaml",
    epochs=epochs,
    imgsz=320,
    batch=16,
    device=0,
    workers=4,
    cache="ram",
    amp=True,
    project=str(workspace / "runs" / "ci"),
    name=f"build-{build_number}",
    exist_ok=True,
    close_mosaic=20
)