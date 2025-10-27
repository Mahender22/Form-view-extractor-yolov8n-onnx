from ultralytics import YOLO
import torch

def main():
    device = 0 if torch.cuda.is_available() else "cpu"   # your log shows CUDA:0 OK
    model = YOLO("yolov8n.pt")                           # swap to yolov8s.pt later

    model.train(
        data="dataset/dataset.yaml",
        imgsz=1024,
        epochs=25,
        batch=8,
        lr0=0.003,
        patience=25,
        device=device,
        workers=4,        # <= important on Windows; try 4 or even 0 if needed
        cache=True
    )

    best = YOLO("runs/detect/train5/weights/best.pt")
    best.val(data="dataset/dataset.yaml", imgsz=1024)
    best.predict(source="dataset/images/test", imgsz=1024, conf=0.25, save=True)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
