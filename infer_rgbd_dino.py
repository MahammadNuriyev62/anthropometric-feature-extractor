#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from rgbd_dino.data import RGBDTransform, decode_rgbd
from rgbd_dino.model import RGBDThreeViewRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the trained RGB-D DINO regressor on three HEIC views."
    )
    parser.add_argument("left", type=Path)
    parser.add_argument("front", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/rgbd_dino_best/model.safetensors"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("artifacts/rgbd_dino_best/experiment.json"),
    )
    parser.add_argument("--cache-root", type=Path, default=Path("data/rgbd_cache_256"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    normalizer = metadata["normalizer"]
    transform = RGBDTransform(training=False)
    views = []
    depth_stats = []
    for index, path in enumerate((args.left, args.front, args.right)):
        rgb, depth = decode_rgbd(path, args.cache_root)
        rgbd, stats = transform(rgb, depth)
        if index == 2:
            rgbd = torch.flip(rgbd, dims=(-1,))
        views.append(rgbd)
        depth_stats.append(stats)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RGBDThreeViewRegressor()
    model.load_state_dict(load_file(args.checkpoint.as_posix()))
    model.to(device).eval()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        prediction = model(
            torch.stack(views).unsqueeze(0).to(device),
            torch.stack(depth_stats).unsqueeze(0).to(device),
        ).logits.float()
    prediction = prediction.cpu().numpy()[0]
    prediction = (
        prediction * np.asarray(normalizer["std"])
        + np.asarray(normalizer["mean"])
    )
    print(json.dumps({"anthropometrics_meters": prediction.tolist()}, indent=2))


if __name__ == "__main__":
    main()
