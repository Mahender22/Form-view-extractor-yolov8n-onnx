import json, random, shutil
from pathlib import Path
import fitz  # PyMuPDF

# ------------ CONFIG ------------
SRC_PDFS   = Path(r"ShopTicketData/pdfs")     # all your PDFs
SRC_LABELS = Path(r"ShopTicketData/labels")   # all your YOLO .txt labels
OUT        = Path("dataset")                  # output dataset root
DPI        = 300                              # keep constant end-to-end
CLASS_NAME = "FormViewRectangle"              # single-class requirement
RNG_SEED   = 42
SPLIT      = (0.8, 0.1, 0.1)                  # train/val/test
# ----------------------------------

random.seed(RNG_SEED)

# Create folders
for split in ["train", "val", "test"]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

pdfs = sorted(SRC_PDFS.glob("*.pdf"))
if not pdfs:
    raise SystemExit(f"No PDFs found under {SRC_PDFS}")

# Pair PDFs with labels by stem
pairs = []
for pdf in pdfs:
    label = SRC_LABELS / (pdf.stem + ".txt")
    if label.exists():
        pairs.append((pdf, label))
    else:
        print(f"[skip] No label for {pdf.name}")

if not pairs:
    raise SystemExit("No (pdf,label) pairs found. Make sure stems match.")

# Shuffle and split
random.shuffle(pairs)
n = len(pairs)
n_train = int(n * SPLIT[0])
n_val   = int(n * SPLIT[1])
n_test  = n - n_train - n_val
splits = {"train": pairs[:n_train],
          "val":   pairs[n_train:n_train+n_val],
          "test":  pairs[n_train+n_val:]}

meta_records = []

def export_pdf_pages(pdf_path: Path, split: str, label_path: Path):
    doc = fitz.open(pdf_path)
    if doc.page_count != 1:
        print(f"[warn] {pdf_path.name} has {doc.page_count} pages. "
              f"Label {label_path.name} will be paired with page 0 only.")

    for p in range(doc.page_count):
        page = doc.load_page(p)
        pix  = page.get_pixmap(dpi=DPI, alpha=False)
        out_png = OUT / "images" / split / f"{pdf_path.stem}_p{p}.png"
        pix.save(str(out_png))

        # PDF size (points → inches)
        pw_pts, ph_pts = page.rect.width, page.rect.height
        meta_records.append({
            "img_path": str(out_png).replace("\\","/"),
            "pdf_stem": pdf_path.stem,
            "page_index": p,
            "img_width_px": pix.width, "img_height_px": pix.height,
            "pdf_width_in": pw_pts / 72.0, "pdf_height_in": ph_pts / 72.0,
            "dpi": DPI
        })

        # Label handling:
        # For single-page PDFs, copy label to page 0.
        # For multi-page, we still copy to page 0; page>0 gets no label unless you add them later.
        if p == 0 and label_path.exists():
            dst = OUT / "labels" / split / f"{pdf_path.stem}_p{p}.txt"
            # enforce single-class: only keep class 0 lines; drop anything else
            lines = Path(label_path).read_text().strip().splitlines()
            kept = []
            for ln in lines:
                parts = ln.strip().split()
                if not parts: continue
                if parts[0] != "0":
                    # convert any other class to 0 or drop; here we DROP to obey "only form view"
                    # If you prefer to coerce to class 0, replace check with: parts[0] = "0"
                    continue
                kept.append(" ".join(parts))
            if kept:
                dst.write_text("\n".join(kept) + "\n")
            else:
                # If nothing kept, write empty (yolo expects missing file as no labels)
                # Do nothing: leaving no label file is fine
                pass

for split, items in splits.items():
    for pdf_path, label_path in items:
        export_pdf_pages(pdf_path, split, label_path)

# dataset.yaml (single-class)
(OUT / "dataset.yaml").write_text(
f"""path: {OUT.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: {CLASS_NAME}
"""
)

(OUT / "meta.json").write_text(json.dumps(meta_records, indent=2))
print(f"Prepared {len(meta_records)} images at {DPI} DPI.")
print(f"Splits: train={n_train}, val={n_val}, test={n_test}")
