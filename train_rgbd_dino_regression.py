#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
import torch

from rgbd_dino.data import ThreeViewRGBDDataset
from rgbd_dino.model import RGBDThreeViewRegressor
from train_vlm_regression import RegressionTrainer, mean_baseline_metrics, metric_fn
from vlm_regression.data import (
    TargetNormalizer,
    create_subject_splits,
    load_subject_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train three-view RGB-D DINO regression.")
    parser.add_argument("--images-root", default="data")
    parser.add_argument("--anthropometrics", default="data/anthropometrics.csv")
    parser.add_argument("--front-images", default="data/images/front_images.csv")
    parser.add_argument("--cache-root", default="data/rgbd_cache_256")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--output-dir", default="outputs/rgbd_dino_regression")
    parser.add_argument(
        "--policy", choices=("head_only", "last_blocks", "full"), default="last_blocks"
    )
    parser.add_argument("--last-blocks", type=int, default=2)
    parser.add_argument("--view-jitter-degrees", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="Zero the depth channel and depth statistics for an RGB control.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = {}
    records = load_subject_records(
        args.images_root,
        args.anthropometrics,
        args.front_images,
        diagnostics=diagnostics,
    )
    train_records, val_records, test_records = create_subject_splits(
        records, seed=args.seed
    )
    normalizer = TargetNormalizer.fit(train_records)
    train_dataset = ThreeViewRGBDDataset(
        train_records,
        normalizer,
        args.cache_root,
        training=True,
        view_jitter_degrees=args.view_jitter_degrees,
        use_depth=not args.rgb_only,
    )
    val_dataset = ThreeViewRGBDDataset(
        val_records, normalizer, args.cache_root, use_depth=not args.rgb_only
    )
    test_dataset = ThreeViewRGBDDataset(
        test_records, normalizer, args.cache_root, use_depth=not args.rgb_only
    )
    model = RGBDThreeViewRegressor(
        encoder_checkpoint=args.encoder_checkpoint
    )
    parameter_counts = model.set_trainable(args.policy, args.last_blocks)
    metadata = {
        "config": vars(args),
        "dataset_scan": diagnostics,
        "parameter_counts": parameter_counts,
        "split": {
            "train": [record.subject_id for record in train_records],
            "validation": [record.subject_id for record in val_records],
            "test": [record.subject_id for record in test_records],
        },
        "normalizer": normalizer.to_dict(),
        "mean_baseline": {
            "validation": mean_baseline_metrics(train_records, val_records),
            "test": mean_baseline_metrics(train_records, test_records),
        },
    }
    (output_dir / "experiment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="challenge_metric",
        greater_is_better=False,
        save_total_limit=1,
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer: Trainer = RegressionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=metric_fn(normalizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        backbone_learning_rate=args.backbone_learning_rate,
    )
    trainer.train()
    metadata["results"] = {
        "validation": trainer.evaluate(
            val_dataset, metric_key_prefix="validation"
        ),
        "test": trainer.evaluate(test_dataset, metric_key_prefix="test"),
    }
    trainer.save_model(str(output_dir / "best_model"))
    (output_dir / "experiment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata["results"], indent=2))


if __name__ == "__main__":
    main()
