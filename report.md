# Form View Detection — Evaluation Report

_Generated_: 2025-10-26 22:37:27  
_Host_: Windows 10 — Python 3.10.1  
_Inference size_: **1024** — _conf_: **0.25** — _IoU threshold_: **0.5**

## Dataset Summary
- Train images: **4695** (labeled: 1655)
- Val images: **578** (labeled: 206)
- Test images: **579** (labeled: 208)

## Model Summary
- Source: **pt**
- Base checkpoint used for training: **yolov8n.pt**
- Layers: **249**
- Parameters: **2,690,403** (~2.69M)
- Classes: **['FormViewRectangle']**
- Training run: **train5**
- Weights used for export/eval: **best-sim.onnx**

## Page-level Evaluation (labeled test pages)
- Labeled test pages: **208**
- True Positives (TP): **182**
- False Positives (FP): **24** (extra detections or detections on misses)
- False Negatives (FN): **26** (missed Form View)
- **Precision**: **0.883**
- **Recall**: **0.875**
- **F1**: **0.879**
- IoU (matched boxes) — median: **0.876**, mean: **0.841**, min: **0.520**

## Ultralytics Validation Metrics (test split)
- mAP@0.50: **0.922**
- mAP@0.50:0.95: **0.696**
