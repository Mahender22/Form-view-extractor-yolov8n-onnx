from pathlib import Path
import json
import numpy as np
from ultralytics import YOLO
import datetime
import platform
import shutil

# Optional deps for richer run info; handled gracefully if missing
try:
    import yaml  # PyYAML
except Exception:  # pragma: no cover
    yaml = None

# -----------------------------
# CONFIG
# -----------------------------
IMGSZ = 1024
CONF  = 0.25
IOU_T = 0.50

DATA_ROOT = Path("dataset")
IMAGES = DATA_ROOT / "images"
LABELS = DATA_ROOT / "labels"

# Your current artifacts
ONNX_PATH_DEFAULT = Path("best-sim.onnx")
PT_DEFAULT        = Path(r"runs\detect\train5\weights\best.pt")  # used for richer model summary if present
REPORT_PATH       = Path("report.md")


def iou_xywh(a, b):
    # a,b in pixels [cx, cy, w, h]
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


def count_split(split: str):
    imgs = sorted((IMAGES / split).glob("*.png"))
    # count label files that actually contain class 0 lines
    lbl_dir = LABELS / split
    labeled = 0
    for img in imgs:
        lab = lbl_dir / f"{img.stem}.txt"
        if lab.exists():
            lines = [ln.strip() for ln in lab.read_text().strip().splitlines() if ln.strip()]
            # "single-class only": keep class 0 lines
            if any((ln.split()[0] == "0") for ln in lines):
                labeled += 1
    return len(imgs), labeled


def find_latest_best_pt():
    if PT_DEFAULT.exists():
        return PT_DEFAULT
    detect_dir = Path("runs") / "detect"
    cands = []
    if detect_dir.exists():
        for d in detect_dir.glob("train*"):
            p = d / "weights" / "best.pt"
            if p.exists():
                cands.append(p)
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def get_run_root_from_pt(pt_path: Path | None) -> Path | None:
    """
    Given runs/.../weights/best.pt, return the run root folder runs/... (one level above weights).
    """
    if not pt_path or not pt_path.exists():
        return None
    # .../detect/trainX/weights/best.pt  -> run_root = .../detect/trainX
    if pt_path.parent.name == "weights":
        return pt_path.parent.parent
    return pt_path.parent


def read_run_args_yaml(run_root: Path | None) -> dict:
    """
    Reads Ultralytics run args from args.yaml (if present).
    Returns dict with at least 'model' (e.g., yolov8n.pt) when available.
    """
    if not run_root:
        return {}
    args_yaml = run_root / "args.yaml"
    if not args_yaml.exists() or yaml is None:
        return {}
    try:
        with open(args_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def model_summary_info(pt_path: Path | None, onnx_path: Path):
    """
    Returns a dict with:
      - model_source: 'pt' or 'onnx'
      - model_name: 'yolov8n' etc. if available
      - num_layers, num_parameters
      - classes (names)
      - training_model_arg: base checkpoint used for training (from args.yaml if available)
      - run_name: the run folder name (e.g., train5), if resolved from PT path
    """
    info = {
        "model_source": None,
        "model_name": None,
        "num_layers": None,
        "num_parameters": None,
        "classes": None,
        "training_model_arg": None,  # e.g., yolov8n.pt
        "run_name": None,
    }

    run_root = get_run_root_from_pt(pt_path)
    if run_root is not None:
        info["run_name"] = run_root.name
        # Read args.yaml for training metadata
        args = read_run_args_yaml(run_root)
        if "model" in args:
            info["training_model_arg"] = args.get("model")

    # Prefer .pt (richer introspection)
    if pt_path and pt_path.exists():
        try:
            m = YOLO(str(pt_path))
            info["model_source"] = "pt"
            # Layer & parameter counts
            mdl = m.model
            try:
                import torch
                num_params = sum(p.numel() for p in mdl.parameters())
            except Exception:
                num_params = None
            try:
                num_layers = sum(1 for _ in mdl.modules())
            except Exception:
                num_layers = None
            info["num_parameters"] = num_params
            info["num_layers"] = num_layers
            # Names / classes
            names = getattr(mdl, "names", None)
            if names is None and hasattr(m, "names"):
                names = m.names
            info["classes"] = list(names.values()) if isinstance(names, dict) else names
            # Model name if accessible
            try:
                cfg = getattr(mdl, "yaml", None) or getattr(mdl, "args", None)
                if cfg and isinstance(cfg, dict):
                    info["model_name"] = cfg.get("model", None)
            except Exception:
                pass
            return info
        except Exception:
            pass

    # Fallback to ONNX
    m = YOLO(str(onnx_path))
    info["model_source"] = "onnx"
    names = getattr(m, "names", None)
    info["classes"] = list(names.values()) if isinstance(names, dict) else names
    return info


def evaluate_on_labeled_test(onnx_path: Path):
    """Page-level evaluation on labeled test pages (TP/FP/FN, Recall/Precision/F1, IoU stats)."""
    model = YOLO(str(onnx_path))
    test_imgs = sorted((IMAGES / "test").glob("*.png"))
    test_labels = LABELS / "test"

    TP = 0
    FP = 0
    FN = 0
    total_labeled_pages = 0
    ious = []

    for img_path in test_imgs:
        lab_path = test_labels / (img_path.stem + ".txt")
        if not lab_path.exists():
            continue

        # load GT (normalized cx,cy,w,h) for class 0 only
        gts = []
        lines = [ln.strip() for ln in lab_path.read_text().strip().splitlines() if ln.strip()]
        for ln in lines:
            parts = ln.split()
            if parts and parts[0] == "0":
                gts.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        if not gts:
            continue

        total_labeled_pages += 1

        # run prediction
        res = model.predict(source=str(img_path), imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        preds_xywh = []
        if res.boxes is not None and res.boxes.xywh is not None:
            H, W = res.orig_img.shape[:2]
            preds_xywh = (res.boxes.xywh.cpu().numpy()).tolist()  # pixels

        # For single-object pages, declare TP if ANY pred matches ANY GT at IoU>=IOU_T
        hit = False
        best_iou = 0.0
        if preds_xywh:
            H, W = res.orig_img.shape[:2]
            gt_pix = [[g[0]*W, g[1]*H, g[2]*W, g[3]*H] for g in gts]
            for g in gt_pix:
                for pr in preds_xywh:
                    best_iou = max(best_iou, iou_xywh(np.array(g), np.array(pr)))
            if best_iou >= IOU_T:
                hit = True

        if hit:
            TP += 1
            ious.append(best_iou)
            # extra predictions on a page counted as FP
            FP += max(0, len(preds_xywh) - 1)
        else:
            FN += 1
            FP += len(preds_xywh)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou_stats = {
        "median": float(np.median(ious)) if ious else None,
        "mean": float(np.mean(ious)) if ious else None,
        "min": float(np.min(ious)) if ious else None,
        "count": len(ious),
    }
    return {
        "total_labeled_pages": total_labeled_pages,
        "TP": TP, "FP": FP, "FN": FN,
        "precision": precision, "recall": recall, "f1": f1,
        "iou": iou_stats
    }


def ulty_val_metrics(model_path: Path):
    """
    Run Ultralytics .val on the test split to get mAP etc.
    Works with both .pt and .onnx.
    """
    m = YOLO(str(model_path))
    r = m.val(data=str(DATA_ROOT / "dataset.yaml"), split="test", imgsz=IMGSZ, conf=CONF, iou=IOU_T, verbose=False)
    metrics = {}
    try:
        box = getattr(r, "box", None)
        if box is not None:
            metrics["map50"] = float(getattr(box, "map50", np.nan))
            metrics["map50_95"] = float(getattr(box, "map", np.nan))
        metrics["precision"] = float(getattr(r, "precision", np.nan)) if hasattr(r, "precision") else None
        metrics["recall"] = float(getattr(r, "recall", np.nan)) if hasattr(r, "recall") else None
    except Exception:
        pass
    return metrics


def write_report_md(ctx: dict, path: Path):
    md = []
    md.append(f"# Form View Detection — Evaluation Report")
    md.append("")
    md.append(f"_Generated_: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    md.append(f"_Host_: {platform.system()} {platform.release()} — Python {platform.python_version()}  ")
    md.append(f"_Inference size_: **{IMGSZ}** — _conf_: **{CONF}** — _IoU threshold_: **{IOU_T}**")
    md.append("")

    # Dataset counts
    md.append("## Dataset Summary")
    md.append(f"- Train images: **{ctx['train_imgs']}** (labeled: {ctx['train_labeled']})")
    md.append(f"- Val images: **{ctx['val_imgs']}** (labeled: {ctx['val_labeled']})")
    md.append(f"- Test images: **{ctx['test_imgs']}** (labeled: {ctx['test_labeled']})")
    md.append("")

    # Model summary
    ms = ctx["model_summary"]
    md.append("## Model Summary")
    md.append(f"- Source: **{ms.get('model_source') or 'unknown'}**")
    if ms.get("training_model_arg"):
        md.append(f"- Base checkpoint used for training: **{ms['training_model_arg']}**")
    if ms.get("model_name"):
        md.append(f"- Model (from cfg): **{ms['model_name']}**")
    if ms.get("num_layers") is not None:
        md.append(f"- Layers: **{ms['num_layers']}**")
    if ms.get("num_parameters") is not None:
        mp = ms['num_parameters'] / 1e6
        md.append(f"- Parameters: **{ms['num_parameters']:,}** (~{mp:.2f}M)")
    if ms.get("classes") is not None:
        md.append(f"- Classes: **{ms['classes']}**")
    if ms.get("run_name"):
        md.append(f"- Training run: **{ms['run_name']}**")
    md.append(f"- Weights used for export/eval: **{ctx['weights_path']}**")
    md.append("")

    # Page-level metrics
    pm = ctx["page_metrics"]
    md.append("## Page-level Evaluation (labeled test pages)")
    md.append(f"- Labeled test pages: **{pm['total_labeled_pages']}**")
    md.append(f"- True Positives (TP): **{pm['TP']}**")
    md.append(f"- False Positives (FP): **{pm['FP']}** (extra detections or detections on misses)")
    md.append(f"- False Negatives (FN): **{pm['FN']}** (missed Form View)")
    md.append(f"- **Precision**: **{pm['precision']:.3f}**")
    md.append(f"- **Recall**: **{pm['recall']:.3f}**")
    md.append(f"- **F1**: **{pm['f1']:.3f}**")
    iou = pm["iou"]
    if iou["count"] > 0:
        md.append(f"- IoU (matched boxes) — median: **{iou['median']:.3f}**, mean: **{iou['mean']:.3f}**, min: **{iou['min']:.3f}**")
    else:
        md.append(f"- IoU: _no matches recorded_")
    md.append("")

    # Ultralytics val metrics (dataset-level)
    uv = ctx["ulty_val"]
    md.append("## Ultralytics Validation Metrics (test split)")
    if uv:
        if uv.get("map50") is not None:
            md.append(f"- mAP@0.50: **{uv['map50']:.3f}**")
        if uv.get("map50_95") is not None:
            md.append(f"- mAP@0.50:0.95: **{uv['map50_95']:.3f}**")
        if uv.get("precision") is not None:
            md.append(f"- Dataset Precision: **{uv['precision']:.3f}**")
        if uv.get("recall") is not None:
            md.append(f"- Dataset Recall: **{uv['recall']:.3f}**")
    else:
        md.append("_(Ultralytics metrics unavailable for this model path.)_")
    md.append("")

    path.write_text("\n".join(md), encoding="utf-8")


def main():
    onnx_path = ONNX_PATH_DEFAULT
    if not onnx_path.exists():
        # try to copy from the run folder if user forgot to copy
        auto = Path(r"runs\detect\train5\weights\best.onnx")
        if auto.exists():
            shutil.copyfile(auto, onnx_path)
        else:
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path} "
                f"(and fallback {auto} missing). Run 03_export_and_check.py first."
            )

    # Dataset counts
    train_imgs, train_labeled = count_split("train")
    val_imgs,   val_labeled   = count_split("val")
    test_imgs,  test_labeled  = count_split("test")

    # Model summary (prefer .pt if available) + training model arg (e.g., yolov8n.pt)
    pt_path = find_latest_best_pt()
    ms = model_summary_info(pt_path, onnx_path)

    # Page-level evaluation with ONNX (like your script)
    page_metrics = evaluate_on_labeled_test(onnx_path)

    # Ultralytics val metrics on test split (we’ll use the ONNX model path for consistency)
    ulty_metrics = ulty_val_metrics(onnx_path)

    ctx = {
        "train_imgs": train_imgs, "train_labeled": train_labeled,
        "val_imgs": val_imgs, "val_labeled": val_labeled,
        "test_imgs": test_imgs, "test_labeled": test_labeled,
        "model_summary": ms,
        "page_metrics": page_metrics,
        "ulty_val": ulty_metrics,
        "weights_path": str(onnx_path)
    }

    # Console short summary
    print("=== DATASET ===")
    print(f"Train images: {train_imgs} (labeled: {train_labeled})")
    print(f"Val images:   {val_imgs} (labeled: {val_labeled})")
    print(f"Test images:  {test_imgs} (labeled: {test_labeled})")

    print("\n=== MODEL ===")
    print(f"Source: {ms.get('model_source')}")
    if ms.get("training_model_arg"): print(f"Base checkpoint: {ms['training_model_arg']}")
    if ms.get("model_name"): print(f"Model (cfg):  {ms['model_name']}")
    if ms.get("num_layers") is not None: print(f"Layers: {ms['num_layers']}")
    if ms.get("num_parameters") is not None:
        print(f"Params: {ms['num_parameters']:,} (~{ms['num_parameters']/1e6:.2f}M)")
    if ms.get("classes") is not None: print(f"Classes: {ms['classes']}")
    if ms.get("run_name"): print(f"Run: {ms['run_name']}")
    print(f"Weights (eval): {onnx_path}")

    print("\n=== PAGE-LEVEL EVAL (labeled test pages) ===")
    pm = page_metrics
    print(f"Labeled pages: {pm['total_labeled_pages']}")
    print(f"TP: {pm['TP']}  FP: {pm['FP']}  FN: {pm['FN']}")
    print(f"Precision: {pm['precision']:.3f}  Recall: {pm['recall']:.3f}  F1: {pm['f1']:.3f}")
    iou = pm["iou"]
    if iou["count"] > 0:
        print(f"IoU median={iou['median']:.3f}, mean={iou['mean']:.3f}, min={iou['min']:.3f}")

    print("\n=== ULTRALYTICS VAL (test split) ===")
    uv = ulty_metrics
    if uv:
        if uv.get("map50") is not None: print(f"mAP@0.50:      {uv['map50']:.3f}")
        if uv.get("map50_95") is not None: print(f"mAP@0.50:0.95: {uv['map50_95']:.3f}")
        if uv.get("precision") is not None: print(f"Dataset Precision: {uv['precision']:.3f}")
        if uv.get("recall") is not None: print(f"Dataset Recall:    {uv['recall']:.3f}")
    else:
        print("(Ultralytics metrics not available)")

    # Write Markdown report
    write_report_md(ctx, REPORT_PATH)
    print(f"\nReport written to: {REPORT_PATH.resolve()}")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
