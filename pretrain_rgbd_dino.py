#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from rgbd_dino.data import RGBDSSLData
from rgbd_dino.model import RGBDDinoStudentTeacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continue DINOv2 pretraining on RGB-D.")
    parser.add_argument("--images-root", default="data")
    parser.add_argument("--split-file", default="outputs/vlm_full_80/full_e2e/experiment.json")
    parser.add_argument("--cache-root", default="data/rgbd_cache_256")
    parser.add_argument("--output-dir", default="outputs/rgbd_dino_ssl")
    parser.add_argument("--model-name", default="facebook/dinov2-small")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--train-last-blocks", type=int, default=4)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--teacher-momentum", type=float, default=0.996)
    parser.add_argument("--teacher-final-momentum", type=float, default=0.999)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))["split"]
    held_out = set(split["validation"] + split["test"])
    image_paths = sorted(
        path
        for subject_dir in Path(args.images_root).glob("P[0-9][0-9][0-9][0-9]")
        if subject_dir.name not in held_out
        for path in subject_dir.glob("*.HEIC")
    )
    random.Random(args.seed).shuffle(image_paths)
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    dataset = RGBDSSLData(image_paths, args.cache_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    model = RGBDDinoStudentTeacher(
        args.model_name, args.train_last_blocks, args.mask_ratio
    ).cuda()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, len(loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
    history_path = output_dir / "history.jsonl"

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        totals = {
            "loss": 0.0,
            "global_loss": 0.0,
            "patch_loss": 0.0,
            "variance_loss": 0.0,
            "feature_std": 0.0,
        }
        progress = tqdm(loader, desc=f"SSL epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            batch = {
                key: value.cuda(non_blocking=True) for key, value in batch.items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model(**batch)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            momentum = args.teacher_final_momentum - (
                args.teacher_final_momentum - args.teacher_momentum
            ) * (math.cos(math.pi * global_step / total_steps) + 1) / 2
            model.update_teacher(momentum)
            global_step += 1
            for key in totals:
                totals[key] += float(losses[key])
            progress.set_postfix(loss=float(losses["loss"]))
        metrics = {
            "epoch": epoch + 1,
            "steps": global_step,
            **{key: value / len(loader) for key, value in totals.items()},
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        model.save_encoder(output_dir / "encoder.pt")
        torch.save(model.student.state_dict(), output_dir / "student_encoder.pt")
        print(json.dumps(metrics))
    (output_dir / "config.json").write_text(
        json.dumps({**vars(args), "num_images": len(image_paths)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
