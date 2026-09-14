from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from torch.utils.data import Dataset
from torchvision.transforms import v2

register_heif_opener()

MEASUREMENT_NAMES = (
    "headwidth",
    "p1_left",
    "p2_left",
    "p3_left",
    "p4_left",
    "p5_left",
    "p1_right",
    "p2_right",
    "p3_right",
    "p4_right",
    "p5_right",
)

EXCLUDED_SUBJECTS = {
    "P0127",  # empty
    "P0182",  # invalid
    "P0224",  # cropped
    "P0270",
    "P0272",
    "P0317",  # incomplete
    "P0090",
    "P0141",
    "P0184",
    "P0225",
    "P0229",
    "P0232",
    "P0233",
    "P0235",
    "P0236",
    "P0237",
    "P0238",
    "P0239",
    "P0260",
    "P0263",
    "P0265",
    "P0275",
    "P0277",
    "P0284",
    "P0285",
    "P0291",
    "P0297",
    "P0301",
    "P0307",
    "P0312",
    "P0316",  # flipped captures
}


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    images: tuple[Path, ...]
    front_index: int
    targets: np.ndarray


@dataclass(frozen=True)
class TargetNormalizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, records: Sequence[SubjectRecord]) -> "TargetNormalizer":
        targets = np.stack([record.targets for record in records])
        std = targets.std(axis=0)
        return cls(targets.mean(axis=0), np.maximum(std, 1e-8))

    def normalize(self, targets: np.ndarray) -> np.ndarray:
        return (targets - self.mean) / self.std

    def denormalize(self, targets: np.ndarray) -> np.ndarray:
        return targets * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def load_subject_records(
    images_root: str | Path,
    anthropometrics_path: str | Path,
    front_images_path: str | Path,
    diagnostics: dict[str, int] | None = None,
    minimum_views: int = 10,
) -> list[SubjectRecord]:
    images_root = Path(images_root)
    with Path(anthropometrics_path).open(newline="", encoding="utf-8") as handle:
        rows = csv.reader(handle)
        next(rows)
        targets = {
            row[0].strip(): np.asarray(row[1:], dtype=np.float32) for row in rows
        }
    with Path(front_images_path).open(newline="", encoding="utf-8") as handle:
        front_names = {row[0].strip(): row[1].strip() for row in csv.reader(handle)}

    counts = {
        "labelled_subjects": len(targets),
        "loaded": 0,
        "excluded": 0,
        "missing_directory": 0,
        "missing_front_annotation": 0,
        "insufficient_views": 0,
        "missing_front_image": 0,
        "approximated_front_image": 0,
    }
    records = []
    for subject_id in sorted(targets):
        subject_dir = images_root / subject_id
        if subject_id in EXCLUDED_SUBJECTS:
            counts["excluded"] += 1
            continue
        if subject_id not in front_names:
            counts["missing_front_annotation"] += 1
            continue
        if not subject_dir.is_dir():
            counts["missing_directory"] += 1
            continue
        images = tuple(
            sorted(
                path.resolve()
                for path in subject_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".heic"
            )
        )
        if len(images) < minimum_views:
            counts["insufficient_views"] += 1
            continue
        front_filename = f"{front_names[subject_id]}.HEIC"
        try:
            front_index = next(
                index
                for index, path in enumerate(images)
                if path.name.lower() == front_filename.lower()
            )
        except StopIteration:
            expected_match = re.fullmatch(r"IMG_(\d+)\.HEIC", front_filename, re.I)
            numbered_images = [
                (index, re.fullmatch(r"IMG_(\d+)\.HEIC", path.name, re.I))
                for index, path in enumerate(images)
            ]
            if expected_match is None or not all(match for _, match in numbered_images):
                counts["missing_front_image"] += 1
                continue
            expected_number = int(expected_match.group(1))
            front_index = min(
                numbered_images,
                key=lambda item: abs(int(item[1].group(1)) - expected_number),
            )[0]
            counts["approximated_front_image"] += 1
        records.append(
            SubjectRecord(subject_id, images, front_index, targets[subject_id])
        )
        counts["loaded"] += 1
    if diagnostics is not None:
        diagnostics.update(counts)
    return records


def create_subject_splits(
    records: Sequence[SubjectRecord],
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[list[SubjectRecord], list[SubjectRecord], list[SubjectRecord]]:
    if len(records) < 3:
        raise ValueError(f"At least 3 complete subjects are required, found {len(records)}")
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Validation and test fractions must be between zero and one")
    if val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than one")

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    val_size = max(1, round(len(shuffled) * val_fraction))
    test_size = max(1, round(len(shuffled) * test_fraction))
    if val_size + test_size >= len(shuffled):
        val_size = test_size = 1
    train_size = len(shuffled) - val_size - test_size
    return (
        shuffled[:train_size],
        shuffled[train_size : train_size + val_size],
        shuffled[train_size + val_size :],
    )


def _photo_transform(enabled: bool) -> Callable[[Image.Image], Image.Image]:
    if not enabled:
        return lambda image: image
    return v2.Compose(
        [
            v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            v2.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05)),
        ]
    )


class ThreeViewDataset(Dataset):
    """Returns left-profile, frontal, and right-profile RGB views per subject."""

    angle_resolution_degrees = 5

    def __init__(
        self,
        records: Sequence[SubjectRecord],
        normalizer: TargetNormalizer,
        view_jitter_degrees: int = 0,
        photometric_augmentation: bool = False,
        image_size: int = 512,
    ) -> None:
        if view_jitter_degrees < 0:
            raise ValueError("view_jitter_degrees cannot be negative")
        if view_jitter_degrees % self.angle_resolution_degrees:
            raise ValueError("view_jitter_degrees must be a multiple of 5")
        self.records = list(records)
        self.normalizer = normalizer
        self.view_jitter_degrees = view_jitter_degrees
        self.transform = _photo_transform(photometric_augmentation)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def _jitter(self, num_views: int) -> int:
        max_jitter_steps = round(self.view_jitter_degrees * num_views / 360)
        if max_jitter_steps == 0:
            return 0
        return int(
            torch.randint(
                -max_jitter_steps, max_jitter_steps + 1, size=(1,)
            ).item()
        )

    def _load_rgb(self, path: Path) -> Image.Image:
        with Image.open(path) as image:
            image = image.transpose(Image.Transpose.ROTATE_90).convert("RGB")
            image.thumbnail((self.image_size, self.image_size), Image.Resampling.LANCZOS)
            return image

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        quarter_turn = round(len(record.images) / 4)
        base_indices = (
            record.front_index - quarter_turn,
            record.front_index,
            record.front_index + quarter_turn,
        )
        selected_indices = tuple(
            (base_index + self._jitter(len(record.images))) % len(record.images)
            for base_index in base_indices
        )
        images = [
            self.transform(self._load_rgb(record.images[image_index]))
            for image_index in selected_indices
        ]
        labels = self.normalizer.normalize(record.targets).astype(np.float32)
        return {
            "images": images,
            "labels": torch.from_numpy(labels),
            "subject_id": record.subject_id,
            "view_indices": selected_indices,
        }
