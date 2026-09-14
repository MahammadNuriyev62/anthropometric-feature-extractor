import tempfile
import unittest
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vlm_regression.data import (
    SubjectRecord,
    TargetNormalizer,
    ThreeViewDataset,
    create_subject_splits,
    load_subject_records,
)
from train_vlm_regression import challenge_metric


class DataTests(unittest.TestCase):
    def test_splits_are_disjoint_and_reproducible(self):
        records = [
            SubjectRecord(f"P{index:04d}", (), 0, np.full(11, index, np.float32))
            for index in range(20)
        ]
        first = create_subject_splits(records, seed=7)
        second = create_subject_splits(records, seed=7)
        self.assertEqual(
            [[record.subject_id for record in split] for split in first],
            [[record.subject_id for record in split] for split in second],
        )
        identifiers = [{record.subject_id for record in split} for split in first]
        self.assertFalse(identifiers[0] & identifiers[1])
        self.assertFalse(identifiers[0] & identifiers[2])
        self.assertFalse(identifiers[1] & identifiers[2])

    def test_view_selection_and_target_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            image_paths = []
            for index in range(72):
                path = Path(directory) / f"IMG_{index:04d}.png"
                Image.new("RGB", (2, 3), (index, 0, 0)).save(path)
                image_paths.append(path)
            target = np.arange(11, dtype=np.float32)
            record = SubjectRecord("P0001", tuple(image_paths), 20, target)
            normalizer = TargetNormalizer(np.ones(11), np.full(11, 2.0))
            dataset = ThreeViewDataset([record], normalizer)
            dataset._load_rgb = lambda path: Image.open(path).convert("RGB")

            item = dataset[0]

            self.assertEqual(item["view_indices"], (2, 20, 38))
            np.testing.assert_allclose(
                item["labels"].numpy(), (target - 1.0) / 2.0
            )
            self.assertEqual(
                [image.getpixel((0, 0))[0] for image in item["images"]], [2, 20, 38]
            )

    def test_view_jitter_requires_five_degree_steps(self):
        with self.assertRaisesRegex(ValueError, "multiple of 5"):
            ThreeViewDataset([], TargetNormalizer(np.zeros(11), np.ones(11)), 3)

    def test_quarter_turn_adapts_to_available_view_count(self):
        paths = tuple(Path(f"image_{index}.heic") for index in range(40))
        target = np.arange(11, dtype=np.float32)
        record = SubjectRecord("P0001", paths, 7, target)
        normalizer = TargetNormalizer(np.zeros(11), np.ones(11))
        dataset = ThreeViewDataset([record], normalizer)
        dataset._load_rgb = lambda path: Image.new(
            "RGB", (1, 1), (int(path.stem.split("_")[-1]), 0, 0)
        )

        item = dataset[0]

        self.assertEqual(item["view_indices"], (37, 7, 17))

    def test_challenge_metric_is_zero_for_exact_predictions(self):
        labels = np.full((2, 11), 0.05)
        self.assertEqual(challenge_metric(labels, labels), 0.0)

    def test_missing_front_uses_nearest_numbered_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subject_dir = root / "P0001"
            subject_dir.mkdir()
            for number in range(10, 20):
                (subject_dir / f"IMG_{number:04d}.HEIC").touch()
            labels_path = root / "labels.csv"
            with labels_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["subject", *[f"x{i}" for i in range(11)]])
                writer.writerow(["P0001", *([0.1] * 11)])
            fronts_path = root / "fronts.csv"
            fronts_path.write_text("P0001, IMG_0021\n", encoding="utf-8")
            diagnostics = {}

            records = load_subject_records(
                root, labels_path, fronts_path, diagnostics=diagnostics
            )

            self.assertEqual(records[0].front_index, 9)
            self.assertEqual(diagnostics["approximated_front_image"], 1)


class ModelPolicyTests(unittest.TestCase):
    def test_unknown_policy_is_rejected_without_loading_model(self):
        from vlm_regression.model import SmolVLMRegressor

        model = SmolVLMRegressor.__new__(SmolVLMRegressor)
        torch.nn.Module.__init__(model)
        with self.assertRaisesRegex(ValueError, "Unknown policy"):
            model.set_trainable("not_a_policy")


if __name__ == "__main__":
    unittest.main()
