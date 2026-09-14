from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision.transforms.v2 import ColorJitter

from vlm_regression.data import SubjectRecord, TargetNormalizer

register_heif_opener()

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
DEPTH_MIN_METERS = 0.25
DEPTH_MAX_METERS = 3.0
DEPTH_LOG_CENTER = 0.0
DEPTH_LOG_SCALE = 0.5


def disparity_to_depth(
    disparity: torch.Tensor, disparity_min: float, disparity_max: float
) -> torch.Tensor:
    scaled = disparity.float() / 255.0
    scaled = scaled * (disparity_max - disparity_min) + disparity_min
    return scaled.clamp_min(1e-6).reciprocal()


def decode_rgbd(
    path: str | Path,
    cache_root: str | Path | None = None,
    resize_short_edge: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode aligned RGB and metric depth, optionally caching resized tensors."""
    path = Path(path)
    cache_path = None
    if cache_root is not None:
        cache_path = (
            Path(cache_root)
            / path.parent.name
            / f"{path.stem}_s{resize_short_edge}.pt"
        )
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            return cached["rgb"], cached["depth"].float()

    with Image.open(path) as image:
        rgb_image = image.transpose(Image.Transpose.ROTATE_90).convert("RGB")
        rgb = TF.pil_to_tensor(rgb_image)
        depth_image = image.info["depth_images"][0]
        metadata = depth_image.info["metadata"]
        disparity = np.flipud(np.asarray(depth_image).T).copy()

    depth = disparity_to_depth(
        torch.from_numpy(disparity), metadata["d_min"], metadata["d_max"]
    ).unsqueeze(0)
    rgb = TF.resize(
        rgb,
        resize_short_edge,
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    depth = TF.resize(
        depth,
        resize_short_edge,
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"rgb": rgb, "depth": depth.half()}, temporary_path)
        temporary_path.replace(cache_path)
    return rgb, depth


def _normalize_rgbd(rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = TF.convert_image_dtype(rgb, torch.float32)
    rgb = TF.normalize(rgb, RGB_MEAN, RGB_STD)
    depth = depth.clamp(DEPTH_MIN_METERS, DEPTH_MAX_METERS).log()
    depth_stats = torch.stack(
        (depth.mean(), depth.std(), depth.amin(), depth.amax())
    )
    depth = (depth - DEPTH_LOG_CENTER) / DEPTH_LOG_SCALE
    return torch.cat((rgb, depth), dim=0), depth_stats


class RGBDTransform:
    def __init__(self, image_size: int = 224, training: bool = False) -> None:
        self.image_size = image_size
        self.training = training
        self.color = ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03
        )

    def _geometry(
        self, rgb: torch.Tensor, depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_square = min(rgb.shape[-2:])
        if self.training:
            crop_size = random.randint(
                min(self.image_size, max_square), max_square
            )
            top = random.randint(0, rgb.shape[-2] - crop_size)
            left = random.randint(0, rgb.shape[-1] - crop_size)
            rgb = TF.resized_crop(
                rgb,
                top,
                left,
                crop_size,
                crop_size,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            depth = TF.resized_crop(
                depth,
                top,
                left,
                crop_size,
                crop_size,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
        else:
            crop_size = min(max_square, round(self.image_size * 1.07))
            rgb = TF.resize(
                TF.center_crop(rgb, [crop_size, crop_size]),
                [self.image_size, self.image_size],
                antialias=True,
            )
            depth = TF.resize(
                TF.center_crop(depth, [crop_size, crop_size]),
                [self.image_size, self.image_size],
                antialias=True,
            )
        return rgb, depth

    def _appearance(
        self, rgb: torch.Tensor, depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            rgb = self.color(rgb)
            if torch.rand(()) < 0.3:
                rgb = TF.gaussian_blur(rgb, kernel_size=[5, 5], sigma=[0.1, 1.5])
            noise_std = float(torch.empty(1).uniform_(0.0, 0.01))
            depth = depth + torch.randn_like(depth) * noise_std
            if torch.rand(()) < 0.3:
                depth = depth.masked_fill(torch.rand_like(depth) < 0.02, depth.median())
        return _normalize_rgbd(rgb, depth)

    def __call__(
        self, rgb: torch.Tensor, depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb, depth = self._geometry(rgb, depth)
        return self._appearance(rgb, depth)

    def ssl_views(
        self, rgb: torch.Tensor, depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        global_one = self._appearance(*self._geometry(rgb.clone(), depth.clone()))[0]
        global_two = self._appearance(*self._geometry(rgb.clone(), depth.clone()))[0]
        patch_rgb, patch_depth = self._geometry(rgb, depth)
        patch_one = self._appearance(patch_rgb.clone(), patch_depth.clone())[0]
        patch_two = self._appearance(patch_rgb, patch_depth)[0]
        return global_one, global_two, patch_one, patch_two


class RGBDSSLData(Dataset):
    def __init__(
        self,
        image_paths: Sequence[Path],
        cache_root: str | Path,
        image_size: int = 224,
    ) -> None:
        self.image_paths = list(image_paths)
        self.cache_root = Path(cache_root)
        self.transform = RGBDTransform(image_size=image_size, training=True)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rgb, depth = decode_rgbd(self.image_paths[index], self.cache_root)
        global_one, global_two, patch_one, patch_two = self.transform.ssl_views(
            rgb, depth
        )
        return {
            "global_one": global_one,
            "global_two": global_two,
            "patch_one": patch_one,
            "patch_two": patch_two,
        }


class ThreeViewRGBDDataset(Dataset):
    def __init__(
        self,
        records: Sequence[SubjectRecord],
        normalizer: TargetNormalizer,
        cache_root: str | Path,
        image_size: int = 224,
        training: bool = False,
        view_jitter_degrees: int = 0,
        use_depth: bool = True,
    ) -> None:
        self.records = list(records)
        self.normalizer = normalizer
        self.cache_root = Path(cache_root)
        self.transform = RGBDTransform(image_size=image_size, training=training)
        self.training = training
        self.view_jitter_degrees = view_jitter_degrees
        self.use_depth = use_depth

    def __len__(self) -> int:
        return len(self.records)

    def _jitter(self, num_views: int) -> int:
        if not self.training:
            return 0
        max_steps = round(self.view_jitter_degrees * num_views / 360)
        return 0 if max_steps == 0 else random.randint(-max_steps, max_steps)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        quarter_turn = round(len(record.images) / 4)
        base_indices = (
            record.front_index - quarter_turn,
            record.front_index,
            record.front_index + quarter_turn,
        )
        view_indices = [
            (base + self._jitter(len(record.images))) % len(record.images)
            for base in base_indices
        ]
        views = []
        depth_stats = []
        for view_position, image_index in enumerate(view_indices):
            rgb, depth = decode_rgbd(record.images[image_index], self.cache_root)
            rgbd, stats = self.transform(rgb, depth)
            if not self.use_depth:
                rgbd[3].zero_()
                stats.zero_()
            if view_position == 2:
                rgbd = torch.flip(rgbd, dims=(-1,))
            views.append(rgbd)
            depth_stats.append(stats)
        labels = self.normalizer.normalize(record.targets).astype(np.float32)
        return {
            "pixel_values": torch.stack(views),
            "depth_stats": torch.stack(depth_stats),
            "labels": torch.from_numpy(labels),
        }
