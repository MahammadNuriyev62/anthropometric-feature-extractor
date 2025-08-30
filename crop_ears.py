#!/usr/bin/env python3
"""
Crop ears from images using your landmark annotations (single-file script).

How it works
------------
- Reads your annotations JSON produced by the annotator
  (format: { "image.jpg": { "label": {"x":..,"y":..}, ... }, ... }).
- For each image, it finds the bounding box of ALL annotated points,
  expands it by a configurable padding, crops the ORIGINAL image,
  and remaps every label's (x,y) into the new crop coordinates.
- Writes:
    - Cropped images (PNG by default) to --out-dir
    - Remapped annotations JSON  ->  <out-dir>/annotations_cropped.json
    - Matching CSV               ->  <out-dir>/annotations_cropped.csv

Install deps (same as annotator):
    pip install opencv-python pillow pillow-heif

Usage
-----
    python crop_ears.py --images /path/to/images \
                        --ann /path/to/annotations.json \
                        --out-dir /path/to/crops \
                        --pad-pct 0.12 --pad-px 12 \
                        --labels "helix apex,helix,antihelix,cymba concha,crus helix,tragus,cavum concha,ear canal entrance,intertragal notch,ear lobe"

Notes
-----
- Padding = (pad_pct * max(bbox_w, bbox_h)) + pad_px on each side.
- If --labels is omitted, a sensible default list/order is used for the CSV.
- Coordinates in the output JSON remain integers in the cropped image frame.
- Images are read with HEIC support; crops are saved as PNG for compatibility.
"""

import os
import sys
import json
import csv
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import cv2

# --- HEIC support (via pillow-heif) ---
try:
    from PIL import Image
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
        _HEIC_OK = True
    except Exception:
        _HEIC_OK = False
except Exception:
    Image = None
    _HEIC_OK = False


def read_image_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".heic", ".heif"):
        if not _HEIC_OK or Image is None:
            raise RuntimeError(
                "HEIC support requires 'pillow' and 'pillow-heif'. "
                "Install with: pip install pillow pillow-heif\n"
                f"Problem file: {path}"
            )
        pil_img = Image.open(path).convert("RGB")
        arr = np.array(pil_img)  # RGB
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return bgr
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def list_images(root: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}
    files = []
    for name in sorted(os.listdir(root)):
        if os.path.splitext(name)[1].lower() in exts:
            files.append(os.path.join(root, name))
    return files


def parse_labels(arg: Optional[str]) -> List[str]:
    default = [
        "helix apex",
        "helix",
        "antihelix",
        "cymba concha",
        "crus helix",
        "tragus",
        "cavum concha",
        "ear canal entrance",
        "intertragal notch",
        "ear lobe",
    ]
    if not arg:
        return default
    p = arg.strip()
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            labels = [ln.strip() for ln in f if ln.strip()]
            return labels or default
    labels = [x.strip() for x in p.split(",")]
    return [x for x in labels if x] or default


def load_annotations(json_path: str) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Return {image_basename: {label: {'x':int,'y':int}, ...}, ...}"""
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Annotations JSON not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            base = os.path.basename(k)
            if isinstance(v, dict):
                cleaned = {}
                # support both {label:{x,y}} and legacy {"points":[...]}
                if "points" in v and isinstance(v["points"], list):
                    for i, pt in enumerate(v["points"], start=1):
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            cleaned[str(i)] = {"x": int(pt["x"]), "y": int(pt["y"])}
                else:
                    for lbl, pt in v.items():
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            cleaned[str(lbl)] = {"x": int(pt["x"]), "y": int(pt["y"])}
                out[base] = cleaned
    return out


def save_annotations(json_path: str,
                     annotations: Dict[str, Dict[str, Dict[str, int]]],
                     labels: List[str]) -> None:
    # JSON
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2, sort_keys=True)

    # CSV
    csv_path = os.path.splitext(json_path)[0] + ".csv"
    rows = []
    for fname, lab2pt in annotations.items():
        for idx, label in enumerate(labels, start=1):
            pt = lab2pt.get(label)
            rows.append({
                "image": fname,
                "index": idx,
                "label": label,
                "x": pt["x"] if pt else "",
                "y": pt["y"] if pt else "",
            })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "index", "label", "x", "y"])
        writer.writeheader()
        writer.writerows(rows)


def compute_bbox(points: List[Tuple[int, int]]) -> Tuple[int, int, int, int]:
    """Return (xmin, ymin, xmax, ymax) inclusive over integer points."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def crop_with_padding(img: np.ndarray,
                      bbox: Tuple[int, int, int, int],
                      pad_pct: float,
                      pad_px: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop img around bbox=(xmin,ymin,xmax,ymax) inclusive.
    Padding per side = pad_pct*max(w,h) + pad_px.
    Returns (crop, (x0,y0,x1,y1)) where x1/y1 are exclusive bounds in original image.
    """
    H, W = img.shape[:2]
    x0, y0, x1, y1 = bbox
    # make inclusive -> sizes
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    pad = int(round(pad_pct * max(bw, bh))) + int(pad_px)

    x0c = max(0, x0 - pad)
    y0c = max(0, y0 - pad)
    x1c = min(W, x1 + pad + 1)  # exclusive
    y1c = min(H, y1 + pad + 1)  # exclusive

    # ensure at least 1x1
    if x1c <= x0c:
        x1c = min(W, x0c + 1)
    if y1c <= y0c:
        y1c = min(H, y0c + 1)

    crop = img[y0c:y1c, x0c:x1c].copy()
    return crop, (x0c, y0c, x1c, y1c)


def main():
    ap = argparse.ArgumentParser(description="Crop ears from images using landmark annotations, with remapped labels.")
    ap.add_argument("--images", type=str, required=True, help="Directory containing original images.")
    ap.add_argument("--ann", type=str, default=None, help="Path to annotations.json (default: <images>/annotations.json).")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory where cropped images + new annotations will be saved.")
    ap.add_argument("--pad-pct", type=float, default=0.15, help="Padding as a fraction of bbox max dimension (per side).")
    ap.add_argument("--pad-px", type=int, default=0, help="Extra padding in pixels (per side).")
    ap.add_argument("--labels", type=str, default=None, help="Labels list (CSV or file); used for CSV ordering.")
    ap.add_argument("--ext", type=str, default=".png", help="Extension for saved crops (e.g., .png, .jpg).")
    args = ap.parse_args()

    img_dir = args.images
    if not os.path.isdir(img_dir):
        print(f"Not a directory: {img_dir}", file=sys.stderr)
        sys.exit(1)

    ann_path = args.ann if args.ann else os.path.join(img_dir, "annotations.json")
    labels = parse_labels(args.labels)

    try:
        ann = load_annotations(ann_path)
    except Exception as e:
        print(f"[ERROR] Couldn't read annotations: {e}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    out_json_path = os.path.join(args.out_dir, "annotations_cropped.json")

    image_paths = {os.path.basename(p): os.path.join(img_dir, p) for p in os.listdir(img_dir)}
    # Map basename -> full path only for valid image files
    valid_images = {}
    for p in list_images(img_dir):
        valid_images[os.path.basename(p)] = p

    out_ann: Dict[str, Dict[str, Dict[str, int]]] = {}
    processed = 0
    skipped = 0

    for base_name, lab2pt in ann.items():
        path = valid_images.get(base_name)
        if path is None:
            print(f"[WARN] Image listed in annotations not found in --images: {base_name}")
            skipped += 1
            continue

        # Collect all present points
        pts = []
        for lbl, pt in lab2pt.items():
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                pts.append((int(pt["x"]), int(pt["y"])))
        if not pts:
            print(f"[SKIP] No points for {base_name}")
            skipped += 1
            continue

        img = read_image_any(path)
        bbox = compute_bbox(pts)
        crop, (x0c, y0c, x1c, y1c) = crop_with_padding(img, bbox, args.pad_pct, args.pad_px)

        # Remap label points
        remapped: Dict[str, Dict[str, int]] = {}
        for lbl, pt in lab2pt.items():
            if "x" in pt and "y" in pt:
                remapped[lbl] = {"x": int(pt["x"] - x0c), "y": int(pt["y"] - y0c)}

        # Save crop
        stem = os.path.splitext(base_name)[0]
        out_img_name = f"{stem}_crop{args.ext if args.ext.startswith('.') else '.' + args.ext}"
        out_img_path = os.path.join(args.out_dir, out_img_name)
        ok = cv2.imwrite(out_img_path, crop)
        if not ok:
            print(f"[ERROR] Could not write image: {out_img_path}", file=sys.stderr)
            skipped += 1
            continue

        # Record remapped annotations with NEW filename as key
        out_ann[out_img_name] = remapped
        processed += 1
        print(f"[OK] {base_name} -> {out_img_name}  crop=({x0c},{y0c})-({x1c},{y1c}) size={crop.shape[1]}x{crop.shape[0]}")

    # Save outputs
    save_annotations(out_json_path, out_ann, labels)
    print(f"\nDone. Processed: {processed}, Skipped: {skipped}")
    print(f"• Cropped images: {args.out_dir}")
    print(f"• New annotations JSON: {out_json_path}")
    print(f"• New annotations CSV : {os.path.splitext(out_json_path)[0] + '.csv'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
