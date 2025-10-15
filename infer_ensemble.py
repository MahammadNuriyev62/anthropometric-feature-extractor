#!/usr/bin/env python3
"""
Inference with bagged ensemble for pinna measurements (Depth + Normals + FiLM intrinsics),
restricted to the TEST split to avoid any leakage.

Two ways to define the test split:
  1) Provide a file via --test-subjects-file (one subject ID per line or JSON list).
  2) Omit the file, and the script will RECONSTRUCT the 10/10/80 split using the same seed
     and logic as training (shuffle subjects, first 10% = val, next 10% = test).
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Any, Optional

import numpy as np
import numpy.typing as npt
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ultralytics import YOLO
from ultralytics.engine.results import Results

# --- project imports
from src.dataset import Dataset, InputImageSet
from src.heic_3d_image import Heic3DImage
from src.measure_head_model import DepthHeadModel
from src.measure_pinna_model import DepthPinnaNet  # must match training architecture
from src.globals import ANTHROPOMETRICS_MEAN

# ------------------------
# Constants
# ------------------------
EAR_CROP_HEIGHT = 64
EAR_CROP_WIDTH = 64
HEAD_CROP_HEIGHT = 64
HEAD_CROP_WIDTH = 64

# ------------------------
# Device
# ------------------------
if torch.backends.mps.is_available():
    print("MPS is available! Using GPU acceleration.")
    DEVICE = "mps"
elif torch.cuda.is_available():
    print("CUDA is available! Using GPU acceleration.")
    DEVICE = "cuda"
else:
    print("No GPU acceleration available, using CPU.")
    DEVICE = "cpu"

# ------------------------
# CLI
# ------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Ensemble inference on TEST set for anthropometrics"
    )

    parser.add_argument("--images-root", type=str, default="./data/images")
    parser.add_argument("--anthropometrics-path", type=str, default="./data/anthropometrics.csv")
    parser.add_argument("--front-images-path", type=str, default="./data/images/front_images.csv")
    parser.add_argument("--output-file", type=str, default="./maga_ensemble_infer_results.jsonl")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split reconstruction")

    # Restrict to test
    parser.add_argument("--test-subjects-file", type=str, default="",
                        help="Path to txt/json file with test subject IDs. If omitted, the split is reconstructed.")

    # Ensemble options
    parser.add_argument("--pinna-ensemble-summary", type=str, default="./new_ensemble_summary.pth")
    parser.add_argument("--pinna-ensemble-dir", type=str, default="ensemble_ckpts")
    parser.add_argument("--pinna-top-n", type=int, default=5)
    parser.add_argument("--pinna-single-fallback", type=str, default="./new_final_ear_model.pth")

    # Detectors + head model
    parser.add_argument("--ear-detector-path", type=str, default="./outputs/ear_detection_model.pt")
    parser.add_argument("--head-detector-path", type=str, default="./outputs/head_detection_model.pt")
    parser.add_argument("--head-model-path", type=str, default="./outputs/smolhead.pth")

    return parser.parse_args()

# ------------------------
# Helpers
# ------------------------
@torch.no_grad()
def compute_normals_from_depth(depth_1xhxw: Tensor, intrinsics_4: Tensor) -> Tensor:
    """
    depth_1xhxw: [1,H,W] float tensor (depth crop)
    intrinsics_4: [4] float tensor (fx, fy, cx, cy) for the *crop*
    returns: [3,H,W] unit normals (Nx, Ny, Nz)
    """
    assert depth_1xhxw.dim() == 3 and depth_1xhxw.size(0) == 1
    z = depth_1xhxw[0]  # [H,W]
    H, W = z.shape
    fx, fy, cx, cy = intrinsics_4.tolist()
    device = z.device
    dtype  = z.dtype

    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing='xy')
    uu = uu.t()
    vv = vv.t()

    X = (uu - cx) / fx * z
    Y = (vv - cy) / fy * z
    Z = z

    def central_diff_x(t: Tensor) -> Tensor:
        dx = torch.empty_like(t)
        dx[:, 1:-1] = 0.5 * (t[:, 2:] - t[:, :-2])
        dx[:, 0]    = t[:, 1] - t[:, 0]
        dx[:, -1]   = t[:, -1] - t[:, -2]
        return dx

    def central_diff_y(t: Tensor) -> Tensor:
        dy = torch.empty_like(t)
        dy[1:-1, :] = 0.5 * (t[2:, :] - t[:-2, :])
        dy[0,    :] = t[1,  :] - t[0,   :]
        dy[-1,   :] = t[-1, :] - t[-2,  :]
        return dy

    dXdx = central_diff_x(X); dYdx = central_diff_x(Y); dZdx = central_diff_x(Z)
    dXdy = central_diff_y(X); dYdy = central_diff_y(Y); dZdy = central_diff_y(Z)

    Nx = dYdx * dZdy - dZdx * dYdy
    Ny = dZdx * dXdy - dXdx * dZdy
    Nz = dXdx * dYdy - dYdx * dXdy

    n = torch.stack([Nx, Ny, Nz], dim=0)
    norm = torch.linalg.vector_norm(n, dim=0, keepdim=True).clamp_min(1e-8)
    n = n / norm
    n = torch.where(torch.isfinite(n), n, torch.zeros_like(n))
    return n

def load_state_dict_flex(path: str, device: str) -> dict:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    elif isinstance(ckpt, dict) and all(isinstance(k, str) for k in ckpt.keys()):
        return ckpt
    else:
        raise RuntimeError(f"Unexpected checkpoint format at {path}")

def load_subjects_from_file(path: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"test-subjects-file not found: {path}")
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, dict) and "subjects" in data:
            return list(map(str, data["subjects"]))
        elif isinstance(data, list):
            return list(map(str, data))
        else:
            raise ValueError("JSON must be a list of subject IDs or an object with key 'subjects'.")
    else:
        # plain text: one ID per line (ignore empties/comments)
        out = []
        for line in p.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
        return out

def reconstruct_split_subjects(dataset: Dataset, seed: int) -> Tuple[List[str], List[str], List[str]]:
    """
    Reconstruct 10% val / 10% test / 80% train by subject list, matching your training logic.
    """
    # Gather unique subjects in dataset order
    subjects_all: List[str] = []
    seen = set()
    for image_paths, _ in dataset:
        subject = image_paths[0].parent.name
        if subject not in seen:
            seen.add(subject)
            subjects_all.append(subject)

    n_persons = len(subjects_all)
    person_indices = np.arange(n_persons)

    rng = np.random.RandomState(seed)
    rng.shuffle(person_indices)

    val_size  = int(0.10 * n_persons)
    test_size = int(0.10 * n_persons)

    val_ids   = person_indices[:val_size]
    test_ids  = person_indices[val_size:val_size + test_size]
    train_ids = person_indices[val_size + test_size:]

    val_subjects   = [subjects_all[i] for i in val_ids]
    test_subjects  = [subjects_all[i] for i in test_ids]
    train_subjects = [subjects_all[i] for i in train_ids]

    print(f"[Split] #train={len(train_subjects)}  #val={len(val_subjects)}  #test={len(test_subjects)}")
    return train_subjects, val_subjects, test_subjects

# ------------------------
# Extractor with Ensemble
# ------------------------
class Extractor:
    """Anthropometrics extractor with bagged pinna ensemble (averaging)."""

    def __init__(
        self,
        seed: int = 42,
        ear_detector_path: str = "./outputs/ear_detection_model.pt",
        head_detector_path: str = "./outputs/head_detection_model.pt",
        pinna_ensemble_summary: str = "./new_ensemble_summary.pth",
        pinna_ensemble_dir: str = "ensemble_ckpts",
        pinna_top_n: int = 10,
        pinna_single_fallback: str = "./new_final_ear_model.pth",
        head_model_path: str = "./outputs/smolhead.pth",
    ) -> None:

        self.seed = seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        self.device = DEVICE

        # detectors
        self.ear_detector = YOLO(ear_detector_path).to(self.device)
        self.head_detector = YOLO(head_detector_path).to(self.device)
        self.ear_detector.eval()
        self.head_detector.eval()

        # head regressor (single)
        self.measure_head_model = DepthHeadModel().to(self.device)
        self.measure_head_model.load_state_dict(load_state_dict_flex(head_model_path, self.device))
        self.measure_head_model.eval()

        # pinna ensemble (bagging)
        self.pinna_models: List[nn.Module] = []
        ensemble_paths = self._resolve_ensemble_paths(
            pinna_ensemble_summary, pinna_ensemble_dir, top_n=pinna_top_n
        )

        if len(ensemble_paths) == 0:
            print(f"[INFO] No ensemble found; loading single model: {pinna_single_fallback}")
            m = DepthPinnaNet().to(self.device)
            m.load_state_dict(load_state_dict_flex(pinna_single_fallback, self.device))
            m.eval()
            self.pinna_models = [m]
        else:
            print("[INFO] Using pinna ensemble:")
            for p in ensemble_paths:
                print("  -", p)
                m = DepthPinnaNet().to(self.device)
                m.load_state_dict(load_state_dict_flex(p, self.device))
                m.eval()
                self.pinna_models.append(m)

    def _resolve_ensemble_paths(self, summary_path: str, ckpt_dir: str, top_n: int = 5) -> List[str]:
        paths: List[str] = []
        if os.path.isfile(summary_path):
            try:
                meta = torch.load(summary_path, map_location="cpu")
                ranked = list(meta.get("val_ranking", []))
                if ranked:
                    ranked.sort(key=lambda x: x[1])  # ascending val loss
                    paths = [p for p, _ in ranked[:top_n]]
                else:
                    paths = list(meta.get("ensemble_paths", []))[:top_n]
            except Exception as e:
                print(f"[WARN] Failed to read ensemble summary {summary_path}: {e}")

        if not paths and os.path.isdir(ckpt_dir):
            cands = [str(Path(ckpt_dir) / f) for f in os.listdir(ckpt_dir) if f.endswith(".pth")]
            cands.sort()
            paths = cands[:top_n]

        return paths

    # ---------- API ----------
    def extract(self, image_paths: Tuple[Path, ...]) -> npt.NDArray[np.float32]:
        left_image, front_image, right_image = self.extract_images(image_paths)

        right_measurements = self.detect_ear_measurements(right_image)
        left_measurements  = self.detect_ear_measurements(left_image)
        head_measurements  = self.detect_head_measurements(front_image)

        left_measurements_flat  = np.array(left_measurements).flatten()
        right_measurements_flat = np.array(right_measurements).flatten()
        head_measurements_flat  = np.array(head_measurements).flatten()

        result: npt.NDArray[np.float32] = np.concatenate(
            [head_measurements_flat, left_measurements_flat, right_measurements_flat], axis=0
        )
        return result

    @torch.no_grad()
    def detect_ear_measurements(self, image: Heic3DImage, conf_threshold: float = 0.5) -> npt.NDArray[np.float32]:
        image_bgr = image.rgb_original
        ear_results: List[Results] = self.ear_detector(image_bgr, seed=self.seed)

        if (
            ear_results is None
            or len(ear_results) == 0
            or ear_results[0].boxes is None
            or len(ear_results[0].boxes) == 0
        ):
            print("No ear detected, falling back to mean values.")
            return ANTHROPOMETRICS_MEAN[1:6]

        x1, y1, x2, y2 = ear_results[0].boxes[0].xyxy[0].int().tolist()

        depth_x1 = int(x1 * image._depth_width / image._rgb_width)
        depth_y1 = int(y1 * image._depth_height / image._rgb_height)
        depth_x2 = int(x2 * image._depth_width / image._rgb_width)
        depth_y2 = int(y2 * image._depth_height / image._rgb_height)

        depth_cropped = image.depth_original[depth_y1:depth_y2, depth_x1:depth_x2]
        depth_resized = cv2.resize(depth_cropped, (EAR_CROP_WIDTH, EAR_CROP_HEIGHT), interpolation=cv2.INTER_NEAREST)

        ci = image.get_camera_intrinsics_cropped(
            image.depth_original.shape,
            (depth_x1, depth_y1, depth_x2, depth_y2),
            depth_resized.shape,
        )

        depth_tensor_1 = torch.from_numpy(depth_resized).float().unsqueeze(0).unsqueeze(0).to(self.device)  # [1,1,H,W]
        intrinsics_tensor = torch.tensor([ci["fx"], ci["fy"], ci["cx"], ci["cy"]],
                                         dtype=torch.float32, device=self.device).unsqueeze(0)              # [1,4]

        normals = compute_normals_from_depth(depth_tensor_1[0], intrinsics_tensor[0])  # [3,H,W]
        depth4 = torch.cat([depth_tensor_1, normals.unsqueeze(0)], dim=1)  # [1,4,H,W]

        out_sum: Optional[Tensor] = None
        for m in self.pinna_models:
            o = m(depth4, intrinsics_tensor)  # [1,5]
            out_sum = o if out_sum is None else (out_sum + o)
        measurements = (out_sum / len(self.pinna_models)).squeeze(0).cpu().numpy().astype(np.float32)
        return measurements

    @torch.no_grad()
    def detect_head_measurements(self, image: Heic3DImage, conf_threshold: float = 0.5) -> npt.NDArray[np.float32]:
        image_bgr = image.rgb_original
        head_results: List[Results] = self.head_detector(image_bgr, seed=self.seed)

        if (
            head_results is None
            or len(head_results) == 0
            or head_results[0].boxes is None
            or len(head_results[0].boxes) == 0
        ):
            print("No head detected, falling back to mean values.")
            return ANTHROPOMETRICS_MEAN[0:1]

        x1, y1, x2, y2 = head_results[0].boxes[0].xyxy[0].int().tolist()

        depth_x1 = int(x1 * image._depth_width / image._rgb_width)
        depth_y1 = int(y1 * image._depth_height / image._rgb_height)
        depth_x2 = int(x2 * image._depth_width / image._rgb_width)
        depth_y2 = int(y2 * image._depth_height / image._rgb_height)

        depth_cropped = image.depth_original[depth_y1:depth_y2, depth_x1:depth_x2]
        depth_resized = cv2.resize(depth_cropped, (HEAD_CROP_WIDTH, HEAD_CROP_HEIGHT), interpolation=cv2.INTER_NEAREST)

        ci = image.get_camera_intrinsics_cropped(
            image.depth_original.shape,
            (depth_x1, depth_y1, depth_x2, depth_y2),
            depth_resized.shape,
        )

        depth_tensor = torch.from_numpy(depth_resized).float().unsqueeze(0).unsqueeze(0).to(self.device)  # [1,1,H,W]
        intrinsics_tensor = torch.tensor([ci["fx"], ci["fy"], ci["cx"], ci["cy"]],
                                         dtype=torch.float32, device=self.device).unsqueeze(0)              # [1,4]

        o: Tensor = self.measure_head_model(depth_tensor, intrinsics_tensor)  # adjust if your head model needs normals
        measurements = o.squeeze(0).cpu().numpy().astype(np.float32)
        return measurements

    def extract_images(self, image_paths: Tuple[Path, ...]) -> Tuple[Heic3DImage, Heic3DImage, Heic3DImage]:
        if len(image_paths) == 3:
            left_path, front_path, right_path = image_paths
        elif len(image_paths) == 36:
            left_path = image_paths[0]
            front_path = image_paths[17]
            right_path = image_paths[35]
        elif len(image_paths) == 72:
            left_path = image_paths[18]  # rear-most is 0
            front_path = image_paths[36]
            right_path = image_paths[54]
        else:
            raise ValueError("Invalid number of images provided. Expected 3, 36, or 72 images.")

        return (
            Heic3DImage(left_path),
            Heic3DImage(front_path),
            Heic3DImage(right_path, flip_horizontally=True),
        )

# ------------------------
# Main
# ------------------------
def main():
    args = parse_arguments()

    # Build dataset (we only need subjects + image paths)
    dataset = Dataset(
        images_root=args.images_root,
        anthropometrics_path=args.anthropometrics_path,
        front_images_path=args.front_images_path,
        image_set=InputImageSet.FULL,
    )

    # # Determine TEST subjects
    # if args.test_subjects_file.strip():
    #     test_subjects = set(load_subjects_from_file(args.test_subjects_file))
    #     print(f"[TEST] Loaded {len(test_subjects)} subjects from file.")
    # else:
    #     # Reconstruct the split using same seed and 10/10/80 rule as training
    #     train_subjects, val_subjects, test_subjects_list = reconstruct_split_subjects(dataset, seed=args.seed)
    #     test_subjects = set(test_subjects_list)
    #     print(f"[TEST] Reconstructed test set with {len(test_subjects)} subjects.")
    
    test_subjects = ['P0085', 'P0040', 'P0058', 'P0035', 'P0100', 'P0030', 'P0012', 'P0026', 'P0023', 'P0043']

    # Create extractor (ensemble)
    extractor = Extractor(
        seed=args.seed,
        ear_detector_path=args.ear_detector_path,
        head_detector_path=args.head_detector_path,
        pinna_ensemble_summary=args.pinna_ensemble_summary,
        pinna_ensemble_dir=args.pinna_ensemble_dir,
        pinna_top_n=args.pinna_top_n,
        pinna_single_fallback=args.pinna_single_fallback,
        head_model_path=args.head_model_path,
    )

    out_path = args.output_file
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Iterate ONLY over test subjects
    count = 0
    for image_paths, anthropometrics in dataset:
        subject = image_paths[0].parent.name
        if subject not in test_subjects:
            continue

        print("TEST subject:", subject)
        extracted = extractor.extract(image_paths)

        with open(out_path, "a") as f:
            result = {
                "subject": subject,
                "extracted": extracted.tolist(),
                "ground_truth": anthropometrics.tolist(),
            }
            f.write(json.dumps(result) + "\n")
        count += 1

    print(f"Results saved to {out_path}. Processed {count} test subjects.")

if __name__ == "__main__":
    main()
