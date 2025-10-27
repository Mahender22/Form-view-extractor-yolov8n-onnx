from pathlib import Path
import json
import numpy as np
from ultralytics import YOLO

IMGSZ = 1024
CONF  = 0.25
IOU_T = 0.50

def iou_xywh(a, b):
    # a,b: [cx, cy, w, h] in pixels
    ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2
    ax2, ay2 = a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2
    bx2, by2 = b[0]+b[2]/2, b[1]+b[3]/2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2-ix1), max(0.0, iy2-iy1)
    inter = iw*ih
    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)
    return inter / (area_a + area_b - inter + 1e-9)

def main():
    # Use ONNX for eval; swap path to .pt if you prefer
    model = YOLO("best-sim.onnx")
    root = Path("dataset")
    test_imgs = sorted((root / "images" / "test").glob("*.png"))
    test_labels = root / "labels" / "test"

    total, hits = 0, 0
    ious = []

    for img_path in test_imgs:
        lab_path = test_labels / (img_path.stem + ".txt")
        if not lab_path.exists():
            # unlabeled page -> skip for this recall-on-labeled-pages metric
            continue

        # load gt boxes in normalized cx cy w h
        gts = []
        for line in lab_path.read_text().strip().splitlines():
            parts = line.split()
            if not parts: continue
            if parts[0] != '0':  # enforce single-class
                continue
            gts.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        if not gts:
            continue

        # run prediction
        res = model.predict(source=str(img_path), imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        if res.boxes is None or res.boxes.xywh is None:
            total += 1
            continue

        # convert preds to normalized cx cy w h (Ultralytics gives pixels; divide by image size)
        H, W = res.orig_img.shape[:2]
        preds = (res.boxes.xywh.cpu().numpy() / np.array([W, H, W, H])).tolist()

        # for this page, succeed if any pred matches any gt at IoU >= IOU_T
        page_hit = False
        for gt in gts:
            best = 0.0
            for pr in preds:
                best = max(best, iou_xywh(
                    np.array([gt[0]*W, gt[1]*H, gt[2]*W, gt[3]*H]),
                    np.array([pr[0]*W, pr[1]*H, pr[2]*W, pr[3]*H])
                ))
            if best >= IOU_T:
                page_hit = True
                ious.append(best)
                break

        total += 1
        hits += int(page_hit)

    if total == 0:
        print("No labeled test pages found.")
        return

    recall = hits / total
    print(f"Labeled test pages: {total}")
    print(f"Pages with a correct detection (IoU≥{IOU_T:.2f}): {hits}")
    print(f"Recall@{IOU_T:.2f}: {recall:.3f}")
    if ious:
        print(f"IoU median={np.median(ious):.3f}, mean={np.mean(ious):.3f}, min={np.min(ious):.3f}")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
