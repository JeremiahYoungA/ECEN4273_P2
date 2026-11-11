
from ultralytics import YOLO


def main():
    # Load the pretrained YOLO26 Small model
    model = YOLO("yolo26s.pt")

    
    model.train(
        data="datasets/project.yaml",
        epochs=1,
        imgsz=320,
        batch=2,
        device=0,
        workers=0,
        cache=False,
        amp=True,
        project="runs/yolo_small",
        name="initial_test"
    )


if __name__ == "__main__":
    main()
