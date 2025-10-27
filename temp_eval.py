from ultralytics import YOLO

def main():
    best_path = r"runs\detect\train5\weights\best.pt"  # <-- use the run you just finished
    model = YOLO(best_path)
    model.val(data="dataset/dataset.yaml", imgsz=1024)
    model.predict(source="dataset/images/test", imgsz=1024, conf=0.25, save=True)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
