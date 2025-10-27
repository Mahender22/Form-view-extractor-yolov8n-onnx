# 04_infer_pixels_to_inches.py
import json
from pathlib import Path
import cv2
from ultralytics import YOLO

IMGSZ = 1024
SIM_PATH = Path("best-sim.onnx")  # produced by 03_export_and_check.py
META_PATH = Path("dataset/meta.json")


def px_to_in(x_px, y_px, w_px, h_px, W_px, H_px, W_in, H_in):
    sx, sy = W_in / W_px, H_in / H_px
    return x_px * sx, y_px * sy, w_px * sx, h_px * sy


def main():
    if not SIM_PATH.exists():
        raise FileNotFoundError(f"Missing {SIM_PATH}. Run 03_export_and_check.py first.")
    if not META_PATH.exists():
        raise FileNotFoundError(f"Missing {META_PATH}. Did you run 01_prepare_dataset.py?")

    print(f"[load] ONNX: {SIM_PATH}")
    yolo = YOLO(str(SIM_PATH))

    meta = json.loads(META_PATH.read_text())
    # sample a few pages for a quick check; set to len(meta) to run all
    sample_n = min(5, len(meta))

    for rec in meta[:sample_n]:
        img_path = rec["img_path"]
        img = cv2.imread(img_path)
        if img is None:
            print(f"[warn] Could not read image: {img_path}")
            continue

        H, W = img.shape[:2]
        out = yolo.predict(source=img, imgsz=IMGSZ, conf=0.25, verbose=False)[0]

        # single class expected: 0 -> FormViewRectangle
        boxes = out.boxes
        if boxes is None or boxes.xywh is None:
            print(f"[info] No detections for {img_path}")
            continue

        for b, cls in zip(boxes.xywh.cpu().numpy(), boxes.cls.cpu().numpy()):
            if int(cls) != 0:
                continue
            cx, cy, bw, bh = b
            x1, y1 = cx - bw / 2, cy - bh / 2
            xi, yi, wi, hi = px_to_in(x1, y1, bw, bh, W, H, rec["pdf_width_in"], rec["pdf_height_in"])
            print(
                f"{img_path}  FORM VIEW (inches): "
                f"X={xi:.3f}  Y={yi:.3f}  W={wi:.3f}  H={hi:.3f}"
            )


if __name__ == "__main__":
    # Windows-safe guard
    import multiprocessing as mp
    mp.freeze_support()
    main()
