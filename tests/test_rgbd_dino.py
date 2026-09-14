import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rgbd_dino.data import (
    RGBDTransform,
    ThreeViewRGBDDataset,
    disparity_to_depth,
)
from vlm_regression.data import SubjectRecord, TargetNormalizer


class RGBDDataTests(unittest.TestCase):
    def test_disparity_is_converted_to_metric_depth(self):
        disparity = torch.tensor([0, 255], dtype=torch.uint8)
        depth = disparity_to_depth(disparity, 0.5, 2.0)
        torch.testing.assert_close(depth, torch.tensor([2.0, 0.5]))

    def test_rgb_and_depth_transform_remain_aligned(self):
        rgb = torch.zeros(3, 256, 341, dtype=torch.uint8)
        depth = torch.ones(1, 256, 341)
        rgb[:, :, 170:] = 255
        depth[:, :, 170:] = 2.0
        transformed, _ = RGBDTransform(training=False)(rgb, depth)
        rgb_edge = transformed[:3].mean(0) > transformed[:3].mean()
        depth_edge = transformed[3] > transformed[3].mean()
        self.assertGreater((rgb_edge == depth_edge).float().mean().item(), 0.95)

    @patch("rgbd_dino.data.decode_rgbd")
    def test_three_view_order_and_right_flip(self, decode):
        rgb = torch.arange(12, dtype=torch.uint8).reshape(1, 3, 4).repeat(3, 1, 1)
        depth = torch.ones(1, 3, 4)
        decode.return_value = (rgb, depth)
        paths = tuple(Path(f"IMG_{index:04d}.HEIC") for index in range(40))
        record = SubjectRecord(
            "P0001", paths, 7, np.arange(11, dtype=np.float32)
        )
        dataset = ThreeViewRGBDDataset(
            [record],
            TargetNormalizer(np.zeros(11), np.ones(11)),
            tempfile.gettempdir(),
        )

        item = dataset[0]

        self.assertEqual(tuple(item["pixel_values"].shape), (3, 4, 224, 224))
        torch.testing.assert_close(
            item["pixel_values"][2], torch.flip(item["pixel_values"][0], (-1,))
        )


if __name__ == "__main__":
    unittest.main()
