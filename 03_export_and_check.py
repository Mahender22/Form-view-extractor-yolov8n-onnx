# 03_export_and_check.py
from pathlib import Path
import shutil
import onnx
from ultralytics import YOLO

IMGSZ = 1024

# Your trained weights (and a fallback finder if you change names later)
DEFAULT_BEST = Path(r"runs\detect\train5\weights\best.pt")

# Output artifacts in repo root
ONNX_OUT = Path("best.onnx")
ONNX_SIM = Path("best-sim.onnx")


def find_best_weights() -> Path:
    if DEFAULT_BEST.exists():
        return DEFAULT_BEST
    detect_dir = Path("runs") / "detect"
    cands = []
    if detect_dir.exists():
        for d in detect_dir.glob("train*"):
            p = d / "weights" / "best.pt"
            if p.exists():
                cands.append(p)
    if not cands:
        raise FileNotFoundError("No best.pt found under runs/detect/**/weights")
    return max(cands, key=lambda p: p.stat().st_mtime)


def export_to_onnx(pt_path: Path, onnx_path: Path, imgsz: int) -> Path:
    print(f"[export] Loading weights: {pt_path}")
    m = YOLO(str(pt_path))
    # IMPORTANT: this returns the actual path Ultralytics wrote
    produced_path = Path(
        m.export(
            format="onnx",
            imgsz=imgsz,
            opset=17,
            simplify=False,   # we’ll run onnx-simplifier next
            dynamic=True,
            half=False
        )
    )
    print(f"[export] Ultralytics wrote: {produced_path}")

    # Copy to a stable artifact name in repo root (best.onnx)
    if produced_path.resolve() != onnx_path.resolve():
        shutil.copyfile(produced_path, onnx_path)
        print(f"[export] Copied to: {onnx_path}")
        return onnx_path
    else:
        print(f"[export] Using ONNX at: {onnx_path}")
        return onnx_path


def simplify_onnx(in_path: Path, out_path: Path):
    try:
        from onnxsim import simplify
    except Exception as e:
        raise RuntimeError("Install onnx-simplifier: pip install onnxsim") from e

    print(f"[simplify] Loading: {in_path}")
    model = onnx.load(in_path)
    sim_model, ok = simplify(model)
    if not ok:
        raise RuntimeError("onnx-simplify failed")
    onnx.save(sim_model, out_path)
    print(f"[simplify] Saved: {out_path}")


def smoke_test(onnx_path: Path, imgsz: int):
    print(f"[test] ONNX predict on test set…")
    YOLO(str(onnx_path)).predict(source="dataset/images/test", imgsz=imgsz, conf=0.25, save=True)
    print("[test] ONNX sanity-run ok.")


def main():
    pt_path = find_best_weights()
    exported = export_to_onnx(pt_path, ONNX_OUT, IMGSZ)
    simplify_onnx(exported, ONNX_SIM)
    smoke_test(ONNX_SIM, IMGSZ)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
