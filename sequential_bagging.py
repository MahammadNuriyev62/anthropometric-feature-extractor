import os
import json
import hashlib
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import tqdm
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import random
from torchvision.transforms.functional import rotate

# === NEW (moved earlier so functions above can use it) ===
import torch.nn.functional as F

SEED = 5

print("USING SEED =", SEED)

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.use_deterministic_algorithms(True)  # raises if a non-deterministic op is used
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from src.dataset import Dataset, InputImageSet

dataset = Dataset(
    image_set=InputImageSet.FRONTAL,
    images_root='./data/images',
    anthropometrics_path='./data/anthropometrics.csv',
    front_images_path='./data/images/front_images.csv',
)

# Check device availability
if torch.backends.mps.is_available():
    print("MPS is available! Using GPU acceleration.")
    device = "mps"
elif torch.cuda.is_available():
    print("CUDA is available! Using GPU acceleration.")
    device = "cuda"
else:
    print("No GPU acceleration available, using CPU.")
    device = "cpu"

from ultralytics import YOLO

ear_detector = YOLO("./outputs/ear_detection_model.pt").to(device)

from src.heic_3d_image import Heic3DImage

from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import models

def compute_curvatures_from_depth(depth_1xhxw: torch.Tensor, intrinsics_4: torch.Tensor) -> torch.Tensor:
    """
    Computes mean and Gaussian curvature from depth.
    Returns [2, H, W] tensor (mean_curv, gauss_curv).
    """
    assert depth_1xhxw.dim() == 3 and depth_1xhxw.size(0) == 1
    z = depth_1xhxw[0]  # [H, W]
    fx, fy, cx, cy = intrinsics_4.tolist()
    device = z.device
    dtype = z.dtype
    H, W = z.shape

    # Manual Gaussian blur using conv2d
    kernel_size = 3
    sigma = 1.0
    pad = kernel_size // 2

    # Create 1D Gaussian kernel
    k = torch.arange(-pad, pad + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (k / sigma) ** 2)
    g = g / g.sum()

    # 2D kernel [1, 1, ks, ks]
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)

    # Pad with reflect mode
    z_padded = F.pad(z.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode='reflect')

    # Apply blur
    z_smooth = F.conv2d(z_padded, kernel_2d).squeeze(0).squeeze(0)  # [H, W]

    # Pixel grids (u,v)
    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing='xy')  # [W, H]
    uu = uu.t()  # [H, W]
    vv = vv.t()

    # Back-project to 3D
    X = (uu - cx) / fx * z_smooth
    Y = (vv - cy) / fy * z_smooth
    Z = z_smooth

    # Central differences with edge replication
    def central_diff_x(t: torch.Tensor) -> torch.Tensor:
        dx = torch.empty_like(t)
        dx[:, 1:-1] = 0.5 * (t[:, 2:] - t[:, :-2])
        dx[:, 0] = t[:, 1] - t[:, 0]
        dx[:, -1] = t[:, -1] - t[:, -2]
        return dx

    def central_diff_y(t: torch.Tensor) -> torch.Tensor:
        dy = torch.empty_like(t)
        dy[1:-1, :] = 0.5 * (t[2:, :] - t[:-2, :])
        dy[0, :] = t[1, :] - t[0, :]
        dy[-1, :] = t[-1, :] - t[-2, :]
        return dy

    # First partials (scaled to metric space)
    dXdx = central_diff_x(X)
    dYdy = central_diff_y(Y)
    Zu = central_diff_x(Z) / dXdx.clamp_min(1e-8)
    Zv = central_diff_y(Z) / dYdy.clamp_min(1e-8)

    # Second partials
    Zuu = central_diff_x(Zu)
    Zvv = central_diff_y(Zv)
    Zuv = 0.5 * (central_diff_y(Zu) + central_diff_x(Zv))  # Symmetric cross derivative

    # Denominator for curvatures
    denom = (1 + Zu**2 + Zv**2)
    denom_sq = denom ** 2
    denom_sqrt3 = denom ** 1.5

    # Gaussian curvature K
    gauss_curv = (Zuu * Zvv - Zuv**2) / denom_sq.clamp_min(1e-6)

    # Mean curvature H
    num_mean = (1 + Zv**2) * Zuu + (1 + Zu**2) * Zvv - 2 * Zu * Zv * Zuv
    mean_curv = num_mean / (2 * denom_sqrt3.clamp_min(1e-6))

    curv = torch.stack([mean_curv, gauss_curv], dim=0)
    
    # Normalize: clip outliers and tanh for [-1,1] range
    curv = torch.clamp(curv, min=-10, max=10)  # Arbitrary clip; adjust based on data
    curv = torch.tanh(curv)
    curv = torch.nan_to_num(curv, nan=0.0, posinf=0.0, neginf=0.0)
    
    return curv

def compute_normals_from_depth(depth_1xhxw: torch.Tensor,
                               intrinsics_4: torch.Tensor) -> torch.Tensor:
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

    # pixel grids (u,v)
    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing='xy')  # [W,H]
    uu = uu.t()  # [H,W]
    vv = vv.t()

    # back-project to 3D
    X = (uu - cx) / fx * z
    Y = (vv - cy) / fy * z
    Z = z

    # central differences with edge replication (manual, no F.pad)
    def central_diff_x(t: torch.Tensor) -> torch.Tensor:
        dx = torch.empty_like(t)
        dx[:, 1:-1] = 0.5 * (t[:, 2:] - t[:, :-2])
        dx[:, 0]    = t[:, 1] - t[:, 0]
        dx[:, -1]   = t[:, -1] - t[:, -2]
        return dx

    def central_diff_y(t: torch.Tensor) -> torch.Tensor:
        dy = torch.empty_like(t)
        dy[1:-1, :] = 0.5 * (t[2:, :] - t[:-2, :])
        dy[0,    :] = t[1,  :] - t[0,   :]
        dy[-1,   :] = t[-1, :] - t[-2,  :]
        return dy

    dXdx = central_diff_x(X); dYdx = central_diff_x(Y); dZdx = central_diff_x(Z)
    dXdy = central_diff_y(X); dYdy = central_diff_y(Y); dZdy = central_diff_y(Z)

    # normals = (dP/dx) x (dP/dy)
    Nx = dYdx * dZdy - dZdx * dYdy
    Ny = dZdx * dXdy - dXdx * dZdy
    Nz = dXdx * dYdy - dYdx * dXdy

    n = torch.stack([Nx, Ny, Nz], dim=0)  # [3,H,W]

    # normalize; guard zeros & non-finite
    norm = torch.linalg.vector_norm(n, dim=0, keepdim=True).clamp_min(1e-8)
    n = n / norm
    n = torch.where(torch.isfinite(n), n, torch.zeros_like(n))
    return n

class DepthAugmentationDataset(Dataset):
    """
    Dataset wrapper that applies random scaling and noise augmentation to depth images and labels.
    Scales both depth values and anthropometric measurements by the same factor K.
    Adds random noise to depth values for robustness.
    """
    def __init__(self, depth_images, camera_intrinsics, labels,
                 augment=False, depth_scale_range=(0.7, 1.3),
                 noise_std_range=(0.01, 0.05), seed=None):
        """
        Args:
            depth_images: Tensor of depth images [N, C, H, W]
            camera_intrinsics: Tensor of camera parameters [N, 4]
            labels: Tensor of anthropometric measurements [N, 5]
            augment: Whether to apply augmentation
            depth_scale_range: Tuple of (min_scale, max_scale) for random K
            noise_std_range: Tuple of (min_std, max_std) for random Gaussian noise
                            Values are relative to the depth range
            seed: Random seed for reproducibility
        """
        self.depth_images = depth_images
        self.camera_intrinsics = camera_intrinsics
        self.labels = labels
        self.augment = augment
        self.depth_scale_range = depth_scale_range
        self.noise_std_range = noise_std_range

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

    def __len__(self):
        return len(self.depth_images)

    def __getitem__(self, idx):
        depth = self.depth_images[idx].clone()
        intrinsics = self.camera_intrinsics[idx].clone()
        label = self.labels[idx].clone()

        if self.augment:
            rot_angle = torch.FloatTensor(1).uniform_(-10, 10).item()
            depth = rotate(depth, rot_angle)
    
            # Generate random scale factor K between depth_scale_range[0] and depth_scale_range[1]
            K = torch.FloatTensor(1).uniform_(self.depth_scale_range[0], self.depth_scale_range[1]).item()

            # Apply scaling to depth values
            depth = depth * K

            # Apply scaling to labels (anthropometric measurements)
            label = label * K

            # Add random Gaussian noise to depth values
            # Calculate noise std relative to the depth range
            depth_range = depth.max() - depth.min()
            noise_std = torch.FloatTensor(1).uniform_(
                self.noise_std_range[0],
                self.noise_std_range[1]
            ).item()

            # Generate and add noise
            noise = torch.randn_like(depth) * noise_std * depth_range
            depth = depth + noise

            # Optional: Clip depth values to avoid negative depths
            # depth = torch.clamp(depth, min=0)

            # Camera intrinsics unchanged; labels not affected by noise

        normals = compute_normals_from_depth(depth, intrinsics)
        # curvatures = compute_curvatures_from_depth(depth, intrinsics)
        depth6 = torch.cat([depth, normals], dim=0)
        return depth6, intrinsics, label

# scale x1, x2, y1, y2 to depth image size, crop depth image and plot
# scale coordinates
import cv2

labels = []
depth_images = []
camera_intrinsics = []
camera_intrinsics_original = []
subjects = []

DATA_PER_PERSON = 0

ANGLES = [0, 5, 10]
STEP_DEG = 5
LEFT_BASE_IDX = 0
RIGHT_BASE_IDX = 35
IMAGE_SIZE = 64

def idx_for(side: str, angle_deg: int) -> int:
    steps = int(round(angle_deg / STEP_DEG))
    if side == "left":
        return LEFT_BASE_IDX + steps
    elif side == "right":
        return RIGHT_BASE_IDX - steps
    else:
        raise ValueError("side must be 'left' or 'right'")

def iter_images_for_entry(image_paths, angles):
    """(kept) Yield (side, angle_deg, Heic3DImage, label_slice)."""
    for side in ("left", "right"):
        flip = (side == "right")
        label_slice = slice(1, 6) if side == "left" else slice(6, 11)
        for a in angles:
            i = idx_for(side, a)
            if 0 <= i < len(image_paths):
                yield side, a, Heic3DImage(image_paths[i], flip_horizontally=flip), label_slice

# ----------------------- NEW: path-only iterator (no decoding) -----------------------
def iter_image_paths_for_entry(image_paths, angles):
    """Yield (path, flip_horizontally, label_slice) without decoding HEIC."""
    for side in ("left", "right"):
        flip = (side == "right")
        label_slice = slice(1, 6) if side == "left" else slice(6, 11)
        for a in angles:
            i = idx_for(side, a)
            if 0 <= i < len(image_paths):
                yield image_paths[i], flip, label_slice
# -------------------------------------------------------------------------------------

# ----------------------- NEW: simple disk cache helpers ------------------------------
CACHE_ROOT = Path("./cache")
CACHE_BBOX = CACHE_ROOT / "bbox"
CACHE_DEPTH = CACHE_ROOT / "depth"
CACHE_BBOX.mkdir(parents=True, exist_ok=True)
CACHE_DEPTH.mkdir(parents=True, exist_ok=True)

def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def cache_key_from_path(path: str, flip: bool) -> str:
    # include file path, flip flag, and file mtime for invalidation on file change
    try:
        mtime = os.path.getmtime(path)
    except FileNotFoundError:
        mtime = 0
    key_str = f"{os.path.abspath(path)}|flip={int(flip)}|mtime={mtime}"
    return _sha1(key_str)

def get_ear_bbox(detector, rgb_loader_fn, key_bbox: str, seed: int = 0):
    """Load bbox from cache or run detector on RGB loaded lazily via rgb_loader_fn."""
    bbox_path = CACHE_BBOX / f"{key_bbox}.json"
    if bbox_path.exists():
        with open(bbox_path, "r") as f:
            d = json.load(f)
        return d["x1"], d["y1"], d["x2"], d["y2"]

    # cache miss → decode RGB and run detector once
    rgb = rgb_loader_fn()
    results = detector(rgb, seed=seed, verbose=False)
    x1, y1, x2, y2 = results[0].boxes[0].xyxy[0].int().tolist()
    with open(bbox_path, "w") as f:
        json.dump({"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}, f)
    return x1, y1, x2, y2

def get_or_build_depth_crop_and_intrinsics(path: str, flip: bool, bbox_xyxy, out_size: int):
    """
    Returns (depth_crop_np, [fx, fy, cx, cy]) using cache when available.
    Cache key includes path, flip, bbox and output size.
    """
    x1, y1, x2, y2 = map(int, bbox_xyxy)
    depth_key = _sha1(f"{cache_key_from_path(path, flip)}|bbox={x1},{y1},{x2},{y2}|size={out_size}")
    crop_file = CACHE_DEPTH / f"{depth_key}.npy"
    intr_file = CACHE_DEPTH / f"{depth_key}.json"

    if crop_file.exists() and intr_file.exists():
        crop = np.load(crop_file)
        with open(intr_file, "r") as f:
            intr = json.load(f)
        return crop, [float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])]

    # cache miss → decode once and save
    img = Heic3DImage(path, flip_horizontally=flip)

    # Map RGB box to depth coords
    depth_h, depth_w = img.depth_original.shape
    rgb_h, rgb_w, _ = img.rgb_original.shape
    x1d = int(x1 * depth_w / rgb_w); x2d = int(x2 * depth_w / rgb_w)
    y1d = int(y1 * depth_h / rgb_h); y2d = int(y2 * depth_h / rgb_h)

    depth_crop = img.depth_original[y1d:y2d, x1d:x2d]
    depth_crop = cv2.resize(depth_crop, (out_size, out_size), interpolation=cv2.INTER_AREA)

    ci = img.get_camera_intrinsics_cropped(
        img.depth_original.shape,
        [x1d, y1d, x2d, y2d],
        depth_crop.shape,
    )
    fx, fy, cx, cy = float(ci['fx']), float(ci['fy']), float(ci['cx']), float(ci['cy'])

    # save
    np.save(crop_file, depth_crop)
    with open(intr_file, "w") as f:
        json.dump({"fx": fx, "fy": fy, "cx": cx, "cy": cy}, f)

    return depth_crop, [fx, fy, cx, cy]
# -------------------------------------------------------------------------------------

depth_images, labels, camera_intrinsics, camera_intrinsics_original = [], [], [], []

# ----------------------- NEW: cached data build loop -----------------------
for image_paths, anthropometrics in tqdm.tqdm(dataset):
    # Build data list lazily (paths only)
    subject = image_paths[0].parent.name
    subjects.append(subject)
    items = [(path, flip, label_slice) for path, flip, label_slice in iter_image_paths_for_entry(image_paths, ANGLES)]
    DATA_PER_PERSON = len(items)

    for path, flip, label_slice in items:
        key_bbox = cache_key_from_path(path, flip)

        # 1) Get bbox (cache hit avoids RGB decode)
        x1, y1, x2, y2 = get_ear_bbox(
            ear_detector,
            lambda p=path, f=flip: Heic3DImage(p, flip_horizontally=f).rgb_original,
            key_bbox,
            seed=SEED
        )

        # 2) Get depth crop + intrinsics (cached → no HEIC decode; miss → decode once and save)
        depth_crop, intr = get_or_build_depth_crop_and_intrinsics(path, flip, (x1, y1, x2, y2), IMAGE_SIZE)

        depth_images.append(depth_crop)
        labels.append(anthropometrics[label_slice])
        camera_intrinsics.append(intr)

class DepthwiseSeparableConv(nn.Module):
    """Efficient depthwise separable convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation using camera intrinsics"""
    def __init__(self, num_channels, intrinsics_dim=4):
        super().__init__()
        self.gamma_fc = nn.Linear(intrinsics_dim, num_channels)
        self.beta_fc = nn.Linear(intrinsics_dim, num_channels)

    def forward(self, x, intrinsics):
        # x: (B, C, H, W)
        # intrinsics: (B, 4)
        gamma = self.gamma_fc(intrinsics).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_fc(intrinsics).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return gamma * x + beta

class DepthBlock(nn.Module):
    """Efficient residual block with FiLM conditioning"""
    def __init__(self, channels, intrinsics_dim=4, stride=1):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels, stride=stride)
        self.film1 = FiLMLayer(channels, intrinsics_dim)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.film2 = FiLMLayer(channels, intrinsics_dim)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels)
            )

    def forward(self, x, intrinsics):
        identity = x

        out = self.conv1(x)
        out = self.film1(out, intrinsics)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.film2(out, intrinsics)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

class DepthPinnaNet(nn.Module):
    def __init__(self, num_outputs=5):
        super().__init__()

        # Stem: 1 -> 32 channels
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=7, stride=2, padding=3, bias=False),  # S5: 4 channels (D+N)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # After stem: 128x64 -> 64x32

        # Efficient depth feature extraction with FiLM conditioning
        self.block1 = DepthBlock(32, stride=1)   # 64x32
        self.block2 = DepthBlock(32, stride=2)   # 32x16
        self.block3 = DepthBlock(32, stride=1)   # 32x16
        self.block4 = DepthBlock(32, stride=2)   # 16x8
        self.block5 = DepthBlock(32, stride=1)   # 16x8

        # Squeeze-and-Excitation for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 32, 1),
            nn.Sigmoid()
        )

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Intrinsics processing branch
        self.intrinsics_fc = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # Fusion and prediction head
        self.head = nn.Sequential(
            nn.Linear(32 + 16, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, num_outputs)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            # elif isinstance(m, nn.BatchNorm2d):
            #     nn.init.constant_(m.weight, 1)
            #     nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, depth_image, camera_intrinsics):
        # Normalize intrinsics to reasonable range (helps with training stability)
        intrinsics_norm = camera_intrinsics / torch.tensor([1000.0, 1000.0, 100.0, 100.0],
                                                            device=depth_image.device)

        # Depth feature extraction with FiLM conditioning
        x = self.stem(depth_image)
        x = self.block1(x, intrinsics_norm)
        x = self.block2(x, intrinsics_norm)
        x = self.block3(x, intrinsics_norm)
        x = self.block4(x, intrinsics_norm)
        x = self.block5(x, intrinsics_norm)

        # Channel attention
        se_weight = self.se(x)
        x = x * se_weight

        # Global pooling
        depth_features = self.global_pool(x).flatten(1)  # (B, 32)

        # Process intrinsics separately
        intrinsics_features = self.intrinsics_fc(intrinsics_norm)  # (B, 16)

        # Concatenate and predict
        combined = torch.cat([depth_features, intrinsics_features], dim=1)  # (B, 48)
        output = self.head(combined)

        return output

# Convert camera intrinsics to tensor (DO NOT normalize)
camera_intrinsics_array = np.array([[fx, fy, cx, cy] for fx, fy, cx, cy in camera_intrinsics], dtype=np.float32)
intrinsics_tensor = torch.tensor(camera_intrinsics_array, dtype=torch.float32)

# Convert lists to tensors
depth_tensor = torch.tensor(np.array(depth_images), dtype=torch.float32).unsqueeze(1)
labels_tensor = torch.tensor(np.array(labels), dtype=torch.float32)

print(f"Depth tensor shape: {depth_tensor.shape}")
print(f"Intrinsics tensor shape: {intrinsics_tensor.shape}")
print(f"Labels tensor shape: {labels_tensor.shape}")
print(f"Sample intrinsics: {intrinsics_tensor[0]}")

RANDOM_SPLIT = True  # False -> your original sequential split; True -> random but reproducible

# persons & sizes
n_persons = len(depth_images) // DATA_PER_PERSON
person_indices = np.arange(n_persons)

if RANDOM_SPLIT:
    rng = np.random.RandomState(SEED)  # reproducible shuffle
    rng.shuffle(person_indices)        # just changes the order; slicing stays the same

# exact 10/10/80 by count of persons (same as before)
val_size  = int(0.10 * n_persons)
test_size = int(0.10 * n_persons)

val_persons   = person_indices[:val_size]
test_persons  = person_indices[val_size:val_size + test_size]
train_persons = person_indices[val_size + test_size:]

val_persons_subjects   = [subjects[i] for i in val_persons]
test_persons_subjects  = [subjects[i] for i in test_persons]
train_persons_subjects = [subjects[i] for i in train_persons]

print(f"Training subjects: {train_persons_subjects}")
print(f"Validation subjects: {val_persons_subjects}")
print(f"Testing subjects: {test_persons_subjects}")

# expand from person ids -> sample indices (keeps all samples of a person together)
def expand_person_ids(person_ids, per_person=DATA_PER_PERSON):
    out = []
    for p in person_ids:
        start = p * per_person
        out.extend(range(start, start + per_person))
    return out

train_indices = expand_person_ids(train_persons)
val_indices   = expand_person_ids(val_persons)
test_indices  = expand_person_ids(test_persons)

# build tensors (unchanged)
X_depth_train, X_intr_train, y_train = depth_tensor[train_indices], intrinsics_tensor[train_indices], labels_tensor[train_indices]
X_depth_val,   X_intr_val,   y_val   = depth_tensor[val_indices],   intrinsics_tensor[val_indices],   labels_tensor[val_indices]
X_depth_test,  X_intr_test,  y_test  = depth_tensor[test_indices],  intrinsics_tensor[test_indices],  labels_tensor[test_indices]

# ----------------------------
# Dataloaders (train/test/val)
# ----------------------------
batch_size = 128

# TRAIN (for optimization) — keep augmentation + shuffle
train_dataset = DepthAugmentationDataset(
    X_depth_train, X_intr_train, y_train,
    augment=True, seed=SEED
)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# TEST / VAL (no augmentation, no shuffle) — as before
test_dataset = DepthAugmentationDataset(
    X_depth_test, X_intr_test, y_test,
    augment=False
)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

val_dataset = DepthAugmentationDataset(
    X_depth_val, X_intr_val, y_val,
    augment=False
)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# NEW: TRAIN EVAL (for fair evaluation) — no augmentation, no shuffle
train_eval_dataset = DepthAugmentationDataset(
    X_depth_train, X_intr_train, y_train,
    augment=False
)
train_eval_loader = DataLoader(train_eval_dataset, batch_size=batch_size, shuffle=False)

# Initialize model (DINOv3 backbone + intrinsics regression)
model = DepthPinnaNet(num_outputs=5).to(device)

# Loss and optimizer
import torch.optim as optim

class UncertaintySmoothL1(nn.Module):
    def __init__(self, num_outputs, beta=0.01):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_outputs))
        self.beta = beta
    def forward(self, pred, target):
        # per-feature SmoothL1 divided by exp(s_i), plus s_i regularizer
        diff = torch.abs(pred - target)
        l1 = torch.where(diff < self.beta, 0.5*diff*diff/self.beta, diff - 0.5*self.beta).to(device)
        # broadcast log_vars to batch
        weights = torch.exp(-self.log_vars).to(device)           # [F]
        loss = (l1 * weights).mean(dim=0).sum() + self.log_vars.sum()
        return loss

train_criterion = UncertaintySmoothL1(num_outputs=5, beta=0.01) # kept for reference (not used directly in ensemble head)
val_criterion = nn.SmoothL1Loss(beta=0.01)

# =========================
# === ENSEMBLE (BAGGING) ==
# =========================
print("Starting training with camera intrinsics and bagging...")

# Training config
ENSEMBLE_SEEDS = [1, 2, 3, 4, 5]   # pick 3–10 seeds
CKPT_DIR = "ensemble_ckpts"
SINGLE_BEST_CKPT = "new_final_ear_model.pth"  # still produced for backwards-compat
os.makedirs(CKPT_DIR, exist_ok=True)

# Baseline metrics (from your code)
baseline_rmse_per_feature = [0.00248, 0.00225, 0.00278, 0.00494, 0.00261]
baseline_overall_rmse = 0.00316

def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_one(seed: int, save_path: str, num_epochs: int = 300):
    """
    Train a single model with the given seed, save the best (by val loss) to save_path.
    """
    set_all_seeds(seed)

    model_local = DepthPinnaNet(num_outputs=5).to(device)
    optimizer = optim.Adam(model_local.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=30, factor=0.5)

    train_criterion_local = UncertaintySmoothL1(num_outputs=5, beta=0.01)
    val_criterion_local   = nn.SmoothL1Loss(beta=0.01)

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # ---- train
        model_local.train()
        train_loss = 0.0
        for depth_data, intrinsics_data, target in train_loader:
            depth_data = depth_data.to(device)
            intrinsics_data = intrinsics_data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model_local(depth_data, intrinsics_data)
            loss = train_criterion_local(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # ---- val
        model_local.eval()
        val_loss = 0.0
        with torch.no_grad():
            for depth_data, intrinsics_data, target in val_loader:
                depth_data = depth_data.to(device)
                intrinsics_data = intrinsics_data.to(device)
                target = target.to(device)
                output = model_local(depth_data, intrinsics_data)
                loss = val_criterion_local(output, target)
                val_loss += loss.item()

        avg_train_loss = train_loss / max(1, len(train_loader))
        avg_val_loss   = val_loss   / max(1, len(val_loader))
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {"state_dict": model_local.state_dict(),
                 "val_loss": float(best_val_loss),
                 "seed": seed},
                save_path
            )

        if (epoch + 1) % 10 == 0:
            print(f'[seed {seed}] Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.10f}, Val Loss: {avg_val_loss:.10f}, Best: {best_val_loss:.10f}')

    print(f"[seed {seed}] Training complete! Best validation loss: {best_val_loss:.10f}")
    return best_val_loss

def load_models(paths):
    models_list = []
    for p in paths:
        ckpt = torch.load(p, map_location=device)
        m = DepthPinnaNet(num_outputs=5).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models_list.append(m)
    return models_list

@torch.no_grad()
def predict_model(model_infer, loader):
    predictions, actuals = [], []
    for depth_data, intrinsics_data, target in loader:
        depth_data = depth_data.to(device)
        intrinsics_data = intrinsics_data.to(device)
        out = model_infer(depth_data, intrinsics_data).cpu()
        predictions.append(out)
        actuals.append(target)
    return torch.cat(predictions, dim=0).numpy(), torch.cat(actuals, dim=0).numpy()

@torch.no_grad()
def predict_ensemble(models_list, loader):
    predictions, actuals = [], []
    for depth_data, intrinsics_data, target in loader:
        depth_data = depth_data.to(device)
        intrinsics_data = intrinsics_data.to(device)
        out_sum = None
        for m in models_list:
            out = m(depth_data, intrinsics_data)
            out_sum = out if out_sum is None else out_sum + out
        out_avg = (out_sum / len(models_list)).cpu()
        predictions.append(out_avg)
        actuals.append(target)
    return torch.cat(predictions, dim=0).numpy(), torch.cat(actuals, dim=0).numpy()

def rmse_per_feature(yhat, y):
    return np.sqrt(np.mean((yhat - y) ** 2, axis=0))

def rmse_overall(yhat, y):
    return float(np.sqrt(np.mean((yhat - y) ** 2)))

def report_metrics(tag, yhat, y, baseline_rmse_per_feature=None, baseline_overall=None):
    rmse_feat = rmse_per_feature(yhat, y)
    overall   = rmse_overall(yhat, y)
    print(f"\n[{tag}] Overall RMSE: {overall:.10f}")
    if baseline_overall is not None:
        print(f"Baseline Overall RMSE: {baseline_overall:.10f} | Improvement: {(baseline_overall - overall)/baseline_overall*100:.2f}%")
    for i, r in enumerate(rmse_feat):
        if baseline_rmse_per_feature is not None:
            b = baseline_rmse_per_feature[i]
            imp = (b - r)/b*100
            print(f"  Feature {i+1}: {r:.10f} (baseline {b:.10f}, Δ%={imp:.2f})")
        else:
            print(f"  Feature {i+1}: {r:.10f}")
    return overall, rmse_feat

# ---------------------------------
# 1) Train multiple seeds (bagging)
# ---------------------------------
ckpt_paths = []
best_val_across = float("inf")
best_seed_path = None
num_epochs = 300  # keep your original epoch count

for seed in ENSEMBLE_SEEDS:
    path = os.path.join(CKPT_DIR, f"new_model_seed{seed}.pth")
    _ = train_one(seed, path, num_epochs=num_epochs)
    ckpt_paths.append(path)

    # track single best for convenience
    meta = torch.load(path, map_location="cpu")
    if meta["val_loss"] < best_val_across:
        best_val_across = meta["val_loss"]
        best_seed_path = path

# also export a single-model ckpt at the root (optional compatibility)
if best_seed_path is not None:
    best_meta = torch.load(best_seed_path, map_location="cpu")
    torch.save(best_meta["state_dict"], SINGLE_BEST_CKPT)

print(f"\nBest single model by val loss: {best_seed_path} (val={best_val_across:.6f})")

# ---------------------------------
# 2) Evaluate: single best vs ensemble
# ---------------------------------
# Load best single
best_single = DepthPinnaNet(num_outputs=5).to(device)
best_single.load_state_dict(torch.load(best_seed_path, map_location=device)["state_dict"])
best_single.eval()

# Load ensemble members (select top-N by val loss)
ckpt_meta = [(p, float(torch.load(p, map_location="cpu")["val_loss"])) for p in ckpt_paths]
ckpt_meta.sort(key=lambda x: x[1])       # ascending by val loss
top_paths = [p for p,_ in ckpt_meta[:5]] # take best 5 (tweak if needed)
print("Ensemble members:", top_paths)

ens_models = load_models(top_paths)

# Evaluate on test / validation / train(no-aug)
for loader, name in [
    (test_loader, "test"),
    (val_loader, "validation"),
    (train_eval_loader, "train(no-aug)")
]:
    # single
    yhat_single, y_true = predict_model(best_single, loader)
    report_metrics(f"Single ({name})", yhat_single, y_true,
                   baseline_rmse_per_feature, baseline_overall_rmse)

    # ensemble
    yhat_ens, y_true2 = predict_ensemble(ens_models, loader)

    # They should be the same dataset in the same order; check shape, not value equality.
    assert y_true.shape == y_true2.shape, "Loader mismatch in evaluation."
    report_metrics(f"Ensemble ({name})", yhat_ens, y_true,
                   baseline_rmse_per_feature, baseline_overall_rmse)

# ---------------------------------
# 3) Save artifacts
# ---------------------------------
torch.save({
    "ensemble_paths": top_paths,
    "best_single_path": best_seed_path,
    "baseline_overall_rmse": baseline_overall_rmse,
    "baseline_rmse_per_feature": baseline_rmse_per_feature,
    "val_ranking": ckpt_meta,
}, "new_ensemble_summary.pth")

print("\nAll done. Saved:")
print(" - Best single-state-dict ->", SINGLE_BEST_CKPT)
print(" - Ensemble members        ->", top_paths)
print(" - Summary                 -> new_ensemble_summary.pth")
