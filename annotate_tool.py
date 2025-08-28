#!/usr/bin/env python3
"""
Ear Landmark Annotator — single-file, fast, fullscreen.
(Rotation + optional reference panel + LABELLED points with fixed order)

What’s new (labels):
- Define an ordered list of landmark labels (default below or via --labels).
- The current "target label" is shown in the header (auto-advances after you click).
- Each saved point is tagged with its label; order is consistent across images.
- A compact checklist overlay shows which labels are done ✓ and which are pending ○.
- JSON now saves a dict of {label: {x,y}} per image; CSV includes label order.

Install:
    pip install opencv-python pillow pillow-heif

Usage:
    python annotate_ears.py --images /path/to/images \
                            --ref /path/to/reference.png \
                            --labels "helix,helix,antihelix,cymba concha,crus helix,tragus,cavum concha,ear canal entrance,intertragal notch,ear lobe"

You can also pass a text file to --labels (one label per line).

Keys:
    Left click      Add point for CURRENT label (auto-advance)
    Right click     Remove nearest labelled point (selects that label)
    . / ,           Next / previous label
    g               Jump to first missing label
    x               Clear point for current label
    z               Undo last change (add/remove)  ⟲
    c               Clear ALL labels for this image
    n / ENTER       Next image
    p / BACKSPACE   Previous image
    ] / [ / 0       Rotate CW / CCW / Reset (per image, in-session)
    r               Toggle reference panel (if provided)
    s               Save now (autosaves too)
    h               Toggle help overlay
    q / ESC         Quit
"""

import os
import sys
import json
import csv
import argparse
from typing import List, Dict, Tuple, Optional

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


# ------------------------------ IO helpers ------------------------------

def read_image_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".heic", ".heif"]:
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
    else:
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
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
    ]
    if not arg:
        return default
    p = arg.strip()
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            labels = [ln.strip() for ln in f.readlines()]
            labels = [x for x in labels if x]
            return labels or default
    # comma-separated
    labels = [x.strip() for x in p.split(",")]
    labels = [x for x in labels if x]
    return labels or default


def load_annotations(json_path: str) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Return {image_basename: {label: {'x':int,'y':int}, ...}, ...}"""
    if not os.path.isfile(json_path):
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}

    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            base = os.path.basename(k)
            if isinstance(v, dict):
                # new-style (label dict) e.g. {"helix":{"x":..,"y":..}, ...}
                # or legacy {"points":[{"x":..,"y":..}, ...]}
                if "points" in v and isinstance(v["points"], list):
                    # cannot infer labels; keep as unlabeled with indices
                    temp = {}
                    for i, pt in enumerate(v["points"], start=1):
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            temp[str(i)] = {"x": int(pt["x"]), "y": int(pt["y"])}
                    out[base] = temp
                else:
                    # assume label -> point dict
                    cleaned = {}
                    for lbl, pt in v.items():
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            cleaned[str(lbl)] = {"x": int(pt["x"]), "y": int(pt["y"])}
                    out[base] = cleaned
            elif isinstance(v, list):
                # raw list of points -> index labels "1","2",...
                temp = {}
                for i, pt in enumerate(v, start=1):
                    if isinstance(pt, dict) and "x" in pt and "y" in pt:
                        temp[str(i)] = {"x": int(pt["x"]), "y": int(pt["y"])}
                out[base] = temp
    return out


def save_annotations(json_path: str,
                     annotations: Dict[str, Dict[str, Dict[str, int]]],
                     labels: List[str]) -> None:
    # Save JSON (image -> {label: {x,y}})
    out_dir = os.path.dirname(json_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2, sort_keys=True)

    # Save CSV (consistent order)
    csv_path = os.path.splitext(json_path)[0] + ".csv"
    rows = []
    for fname, lab2pt in annotations.items():
        for idx, label in enumerate(labels, start=1):
            pt = lab2pt.get(label)
            if pt:
                rows.append({"image": fname, "index": idx, "label": label, "x": pt["x"], "y": pt["y"]})
            else:
                rows.append({"image": fname, "index": idx, "label": label, "x": "", "y": ""})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "index", "label", "x", "y"])
        writer.writeheader()
        writer.writerows(rows)


# --------------------------- geometry helpers ---------------------------

def scaled_view(image: np.ndarray, long_edge: int) -> Tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    m = max(h, w)
    if m <= long_edge:
        return image.copy(), 1.0
    scale = long_edge / float(m)
    disp = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return disp, scale


def rotate_image(img: np.ndarray, deg: int) -> np.ndarray:
    d = deg % 360
    if d == 0:
        return img
    if d == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), -d, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)


def pt_forward_rotate(x: int, y: int, w: int, h: int, deg: int) -> Tuple[int, int]:
    d = deg % 360
    if d == 0:
        return x, y
    elif d == 90:
        return h - 1 - y, x
    elif d == 180:
        return w - 1 - x, h - 1 - y
    elif d == 270:
        return y, w - 1 - x
    return x, y


def pt_inverse_rotate(xr: int, yr: int, w: int, h: int, deg: int) -> Tuple[int, int]:
    d = deg % 360
    if d == 0:
        return xr, yr
    elif d == 90:
        return yr, h - 1 - xr
    elif d == 180:
        return w - 1 - xr, h - 1 - yr
    elif d == 270:
        return w - 1 - yr, xr
    return xr, yr


# ------------------------------ drawing ------------------------------

def draw_label_checklist(img: np.ndarray, labels: List[str], done: Dict[str, bool], current_idx: int) -> None:
    """Draw a small checklist box in the bottom-left corner of MAIN image."""
    margin = 10
    line_h = 22
    padding = 10
    max_w = 0
    lines = []
    for i, lbl in enumerate(labels, start=1):
        mark = "✓" if done.get(lbl, False) else "○"
        prefix = "→ " if (i - 1) == current_idx else "   "
        text = f"{prefix}{i:02d}. {mark} {lbl}"
        lines.append(text)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        max_w = max(max_w, tw)

    box_w = max_w + padding * 2
    box_h = line_h * len(lines) + padding * 2
    x0 = margin
    y0 = img.shape[0] - box_h - margin

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), thickness=-1)
    # slight transparency
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    for i, text in enumerate(lines):
        y = y0 + padding + line_h * (i + 1) - 6
        cv2.putText(img, text, (x0 + padding, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, lineType=cv2.LINE_AA)


def draw_overlay(
    base: np.ndarray,
    label_points_disp: List[Tuple[str, Tuple[int, int]]],
    filename: str,
    idx: int,
    total: int,
    show_help: bool,
    point_radius: int,
    rotation_deg: int,
    current_label: str,
) -> np.ndarray:
    img = base.copy()

    # Draw points + indices (index = label order)
    for i, (lbl, (x, y)) in enumerate(label_points_disp, start=1):
        if x is None:
            continue
        cv2.circle(img, (x, y), point_radius, (0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        # index number
        cv2.putText(img, str(i), (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, str(i), (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        # short label hint (first letter)
        short = lbl[:1].upper()
        cv2.putText(img, short, (x - 14, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, short, (x - 14, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Header bar
    pad = 6
    header = (
        f"[{idx+1}/{total}] {filename}  |  rot: {rotation_deg % 360}°  |  "
        f"NEXT: {current_label}"
        "  |  (h) help"
    )
    (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (0, 0), (tw + pad * 2, th + pad * 2), (0, 0, 0), thickness=-1)
    cv2.putText(img, header, (pad, th + pad),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    # Help overlay
    if show_help:
        lines = [
            "Left: add for CURRENT label   Right: remove nearest",
            ". / ,: next / previous label  g: first missing   x: clear current",
            "z: undo   c: clear all   s: save    r: toggle reference",
            "n/ENTER: next img   p/BACKSPACE: prev img   ]/[ /0: rotate",
            "q/ESC: quit",
        ]
        x0, y0 = 12, img.shape[0] - (len(lines) * 22 + 18)
        box_w = 0
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            box_w = max(box_w, tw)
        cv2.rectangle(img, (x0 - 10, y0 - 10), (x0 + box_w + 10, y0 + len(lines) * 22 + 10), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            y = y0 + 22 * (i + 1)
            cv2.putText(img, line, (x0, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    return img


def render_reference_panel(ref_img: np.ndarray, target_h: int, max_w: int) -> np.ndarray:
    h, w = ref_img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_h, max_w, 3), dtype=np.uint8)
    scale = min(target_h / float(h), max_w / float(w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(ref_img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    canvas_w = max(new_w, 1)
    canvas = np.zeros((target_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)
    canvas[0:new_h, 0:new_w] = resized

    return canvas


# ------------------------------ main ------------------------------

def main():
    ap = argparse.ArgumentParser(description="Fast ear landmark annotator (fullscreen + rotation + reference + labelled points).")
    ap.add_argument("--images", type=str, required=True, help="Directory of images (HEIC/JPG/PNG/...).")
    ap.add_argument("--out", type=str, default=None, help="Output annotations JSON path (default: <images>/annotations.json).")
    ap.add_argument("--window", type=int, default=1600, help="Long-edge size for main image.")
    ap.add_argument("--ref", type=str, default=None, help="Reference image shown on the right.")
    ap.add_argument("--ref-width", type=int, default=420, help="Max width of reference panel.")
    ap.add_argument("--labels", type=str, default=None, help="Comma-separated labels or path to a text file (one per line).")
    ap.add_argument("--point-radius", type=int, default=5, help="Marker radius on display.")
    ap.add_argument("--thresh", type=int, default=15, help="Right-click delete radius (display px).")
    args = ap.parse_args()

    img_dir = args.images
    if not os.path.isdir(img_dir):
        print(f"Not a directory: {img_dir}", file=sys.stderr)
        sys.exit(1)

    image_paths = list_images(img_dir)
    if not image_paths:
        print(f"No images found in: {img_dir}", file=sys.stderr)
        sys.exit(1)

    labels: List[str] = parse_labels(args.labels)
    out_json = args.out if args.out else os.path.join(img_dir, "annotations.json")

    # Load annotations (image -> label -> point)
    annotations: Dict[str, Dict[str, Dict[str, int]]] = load_annotations(out_json)

    # Session state
    idx = 0
    show_help = True
    point_radius = int(args.point_radius)
    delete_thresh = int(args.thresh)

    # Per-image rotation
    rotation_by_name: Dict[str, int] = {}

    # Reference image
    ref_img: Optional[np.ndarray] = None
    if args.ref:
        try:
            ref_img = read_image_any(args.ref)
        except Exception as e:
            print(f"[WARN] Failed to load reference image '{args.ref}': {e}", file=sys.stderr)
            ref_img = None
    show_ref = ref_img is not None
    ref_gap = 8

    # Image buffers
    current_img_orig = None
    current_img_rot = None
    current_disp = None
    scale = 1.0

    # Current label index
    cur_label_idx = 0

    # Undo history
    history: List[Dict] = []

    win = "Ear Landmark Annotator"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        pass

    def points_for(fname: str) -> Dict[str, Dict[str, int]]:
        base = os.path.basename(fname)
        if base not in annotations:
            annotations[base] = {}
        return annotations[base]

    def save_now():
        save_annotations(out_json, annotations, labels)

    def load_index(i: int):
        nonlocal current_img_orig, current_img_rot, current_disp, scale, cur_label_idx
        path = image_paths[i]
        base = os.path.basename(path)
        current_img_orig = read_image_any(path)
        rotation_by_name.setdefault(base, 0)
        current_img_rot = rotate_image(current_img_orig, rotation_by_name[base])
        current_disp, scale = scaled_view(current_img_rot, args.window)
        # Move to first missing label on this image
        lab2pt = points_for(path)
        for j, lbl in enumerate(labels):
            if lbl not in lab2pt:
                cur_label_idx = j
                break
        else:
            cur_label_idx = 0  # all present; start at first

    def update_rotation(delta_deg: int):
        nonlocal current_img_rot, current_disp, scale
        base = os.path.basename(image_paths[idx])
        rotation_by_name[base] = (rotation_by_name.get(base, 0) + delta_deg) % 360
        current_img_rot = rotate_image(current_img_orig, rotation_by_name[base])
        current_disp, scale = scaled_view(current_img_rot, args.window)

    def reset_rotation():
        nonlocal current_img_rot, current_disp, scale
        base = os.path.basename(image_paths[idx])
        rotation_by_name[base] = 0
        current_img_rot = rotate_image(current_img_orig, 0)
        current_disp, scale = scaled_view(current_img_rot, args.window)

    # Convert original<->display respecting rotation
    def to_display(pt: Dict[str, int]) -> Tuple[int, int]:
        base = os.path.basename(image_paths[idx])
        rot = rotation_by_name.get(base, 0)
        h, w = current_img_orig.shape[:2]
        xr, yr = pt_forward_rotate(pt["x"], pt["y"], w, h, rot)
        return int(xr * scale), int(yr * scale)

    def to_original(xd: int, yd: int) -> Tuple[int, int]:
        base = os.path.basename(image_paths[idx])
        rot = rotation_by_name.get(base, 0)
        h, w = current_img_orig.shape[:2]
        xr = int(round(xd / scale))
        yr = int(round(yd / scale))
        x, y = pt_inverse_rotate(xr, yr, w, h, rot)
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        return x, y

    def next_label_idx(start: int) -> int:
        return (start + 1) % len(labels)

    def prev_label_idx(start: int) -> int:
        return (start - 1) % len(labels)

    def first_missing_idx(lab2pt: Dict[str, Dict[str, int]]) -> int:
        for i, lbl in enumerate(labels):
            if lbl not in lab2pt:
                return i
        return 0

    # Mouse callback — ignore clicks in the reference panel
    def on_mouse(event, x, y, flags, param):
        nonlocal cur_label_idx
        base_name = os.path.basename(image_paths[idx])
        lab2pt = points_for(image_paths[idx])

        main_w = current_disp.shape[1]
        if show_ref and x >= main_w + ref_gap:
            return

        # Left click: set current label
        if event == cv2.EVENT_LBUTTONDOWN:
            ox, oy = to_original(x, y)
            lbl = labels[cur_label_idx]
            prev = lab2pt.get(lbl)
            lab2pt[lbl] = {"x": int(ox), "y": int(oy)}
            history.append({"op": "set", "img": base_name, "label": lbl, "prev": prev})
            save_now()
            # auto-advance to next missing
            cur_label_idx = first_missing_idx(lab2pt)

        # Right click: remove nearest (choose by nearest displayed point)
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Build list of (label, display_pt) for existing labels
            disp = []
            for i, lbl in enumerate(labels):
                if lbl in lab2pt:
                    disp.append((lbl, to_display(lab2pt[lbl])))
            if not disp:
                return
            pts = np.array([p for _, p in disp], dtype=np.int32)
            d2 = (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2
            j = int(np.argmin(d2))
            dx = pts[j][0] - x
            dy = pts[j][1] - y
            if (dx * dx + dy * dy) ** 0.5 <= delete_thresh:
                lbl = disp[j][0]
                removed = lab2pt.pop(lbl)
                history.append({"op": "remove", "img": base_name, "label": lbl, "pt": removed})
                cur_label_idx = labels.index(lbl)  # select that label for quick re-add
                save_now()

    load_index(idx)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        base = os.path.basename(image_paths[idx])
        lab2pt = points_for(image_paths[idx])

        # Prepare points in label order for drawing
        label_points_disp: List[Tuple[str, Tuple[int, int]]] = []
        done_flags = {}
        for lbl in labels:
            if lbl in lab2pt:
                label_points_disp.append((lbl, to_display(lab2pt[lbl])))
                done_flags[lbl] = True
            else:
                label_points_disp.append((lbl, (None, None)))
                done_flags[lbl] = False

        frame_main = draw_overlay(
            current_disp,
            [(lbl, pt) for lbl, pt in label_points_disp if pt[0] is not None],
            base,
            idx,
            len(image_paths),
            show_help,
            point_radius,
            rotation_by_name.get(base, 0),
            labels[cur_label_idx],
        )
        # Checklist overlay (after draw_overlay so it sits on top)
        draw_label_checklist(frame_main, labels, done_flags, cur_label_idx)

        # Compose with reference panel
        if show_ref and ref_img is not None:
            ref_panel = render_reference_panel(ref_img, target_h=frame_main.shape[0], max_w=int(args.ref_width))
            gap = np.zeros((frame_main.shape[0], ref_gap, 3), dtype=np.uint8)
            gap[:] = (32, 32, 32)
            frame = np.hstack([frame_main, gap, ref_panel])
        else:
            frame = frame_main

        cv2.imshow(win, frame)

        key = cv2.waitKey(20) & 0xFF
        if key == 255:
            continue

        # Navigation
        if key in (ord('n'), 13):  # next / ENTER
            if idx < len(image_paths) - 1:
                idx += 1
                load_index(idx)
        elif key in (ord('p'), 8):  # prev / BACKSPACE
            if idx > 0:
                idx -= 1
                load_index(idx)

        # Rotation
        elif key == ord(']'):
            update_rotation(+90)
        elif key == ord('['):
            update_rotation(-90)
        elif key == ord('0'):
            reset_rotation()

        # Label navigation
        elif key == ord('.'):  # next label
            cur_label_idx = next_label_idx(cur_label_idx)
        elif key == ord(','):  # prev label
            cur_label_idx = prev_label_idx(cur_label_idx)
        elif key == ord('g'):  # first missing
            cur_label_idx = first_missing_idx(lab2pt)
        elif key == ord('x'):  # clear current label
            lbl = labels[cur_label_idx]
            if lbl in lab2pt:
                removed = lab2pt.pop(lbl)
                history.append({"op": "remove", "img": base, "label": lbl, "pt": removed})
                save_now()

        # Undo
        elif key == ord('z'):
            if history:
                act = history.pop()
                img_name = os.path.basename(image_paths[idx])
                # if undo refers to a different image, ignore silently
                if act.get("img") == img_name:
                    lbl = act["label"]
                    if act["op"] == "set":
                        prev = act.get("prev")
                        if prev is None:
                            lab2pt.pop(lbl, None)
                        else:
                            lab2pt[lbl] = prev
                        cur_label_idx = labels.index(lbl)
                    elif act["op"] == "remove":
                        lab2pt[lbl] = act["pt"]
                        cur_label_idx = labels.index(lbl)
                    save_now()

        # Clear all
        elif key == ord('c'):
            if lab2pt:
                annotations[base] = {}
                history.clear()
                save_now()

        # Save
        elif key == ord('s'):
            save_now()

        # Reference toggle
        elif key == ord('r'):
            if ref_img is not None:
                show_ref = not show_ref

        # UI
        elif key == ord('h'):
            show_help = not show_help

        # Quit
        elif key in (ord('q'), 27):
            break

    save_annotations(out_json, annotations, labels)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"\n[ERROR] {e}\n", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted. Bye!", file=sys.stderr)
        sys.exit(0)
