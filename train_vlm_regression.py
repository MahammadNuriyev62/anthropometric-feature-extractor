#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from transformers import (
    AutoProcessor,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.globals import ANTHROPOMETRICS_MEAN, ANTHROPOMETRICS_STD
from vlm_regression.data import (
    MEASUREMENT_NAMES,
    TargetNormalizer,
    ThreeViewDataset,
    create_subject_splits,
    load_subject_records,
)
from vlm_regression.model import SmolVLMRegressor

PROMPT = (
    "The images show the same person in left profile, front, and right profile "
    "order. Estimate the head width and ten ear measurements."
)


@dataclass
class ExperimentConfig:
    model_name: str
    images_root: str
    output_dir: str
    policy: str
    view_jitter_degrees: int
    photometric_augmentation: bool
    epochs: int
    learning_rate: float
    backbone_learning_rate: float
    batch_size: int
    seed: int
    image_size: int
    max_subjects: int | None
    pretrained: bool


class ThreeViewCollator:
    def __init__(self, processor) -> None:
        self.processor = processor
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Left profile:"},
                    {"type": "image"},
                    {"type": "text", "text": "Front view:"},
                    {"type": "image"},
                    {"type": "text", "text": "Right profile:"},
                    {"type": "image"},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        self.prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True
        )

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.processor(
            text=[self.prompt] * len(examples),
            images=[example["images"] for example in examples],
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.stack([example["labels"] for example in examples])
        return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune SmolVLM for three-view 11-value regression."
    )
    parser.add_argument(
        "--model-name", default="HuggingFaceTB/SmolVLM-256M-Instruct"
    )
    parser.add_argument("--images-root", default="data")
    parser.add_argument("--anthropometrics", default="data/anthropometrics.csv")
    parser.add_argument("--front-images", default="data/images/front_images.csv")
    parser.add_argument("--output-dir", default="outputs/vlm_regression")
    parser.add_argument(
        "--policy",
        choices=("head_only", "connector", "vision_last", "language_last", "full"),
        default="head_only",
    )
    parser.add_argument("--vision-layers", type=int, default=2)
    parser.add_argument("--language-layers", type=int, default=2)
    parser.add_argument("--view-jitter-degrees", type=int, default=0)
    parser.add_argument("--photometric-augmentation", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument(
        "--subject-ids-file",
        help="JSON list of subject IDs to keep the dataset fixed across runs.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    parser.add_argument(
        "--random-init-backbone",
        action="store_true",
        help="Initialize SmolVLM randomly as a control for pretrained visual priors.",
    )
    return parser.parse_args()


def metric_fn(normalizer: TargetNormalizer):
    def compute_metrics(prediction) -> dict[str, float]:
        predictions = normalizer.denormalize(prediction.predictions)
        labels = normalizer.denormalize(prediction.label_ids)
        errors_mm = (predictions - labels) * 1000.0
        metrics = {
            "mae_mm": float(np.abs(errors_mm).mean()),
            "rmse_mm": float(np.sqrt(np.square(errors_mm).mean())),
            "challenge_metric": challenge_metric(predictions, labels),
        }
        for index, name in enumerate(MEASUREMENT_NAMES):
            metrics[f"mae_mm_{name}"] = float(np.abs(errors_mm[:, index]).mean())
        return metrics

    return compute_metrics


def mean_baseline_metrics(train_records, records) -> dict[str, float]:
    train_mean = np.stack([record.targets for record in train_records]).mean(axis=0)
    labels = np.stack([record.targets for record in records])
    errors_mm = (train_mean[None, :] - labels) * 1000.0
    return {
        "mae_mm": float(np.abs(errors_mm).mean()),
        "rmse_mm": float(np.sqrt(np.square(errors_mm).mean())),
        "challenge_metric": challenge_metric(
            np.broadcast_to(train_mean, labels.shape), labels
        ),
    }


def challenge_metric(predictions: np.ndarray, labels: np.ndarray) -> float:
    prediction_z = (predictions - ANTHROPOMETRICS_MEAN) / ANTHROPOMETRICS_STD
    label_z = (labels - ANTHROPOMETRICS_MEAN) / ANTHROPOMETRICS_STD
    return float(np.linalg.norm(prediction_z - label_z, axis=1).mean())


class RegressionTrainer(Trainer):
    def __init__(self, *args, backbone_learning_rate: float, **kwargs) -> None:
        self.backbone_learning_rate = backbone_learning_rate
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        decay_names = set(self.get_decay_parameter_names(self.model))
        parameter_groups = []
        for is_head, learning_rate in (
            (False, self.backbone_learning_rate),
            (True, self.args.learning_rate),
        ):
            for use_decay in (True, False):
                parameters = [
                    parameter
                    for name, parameter in self.model.named_parameters()
                    if parameter.requires_grad
                    and name.startswith("regression_head.") == is_head
                    and (name in decay_names) == use_decay
                ]
                if parameters:
                    parameter_groups.append(
                        {
                            "params": parameters,
                            "lr": learning_rate,
                            "weight_decay": self.args.weight_decay if use_decay else 0.0,
                        }
                    )
        optimizer_class, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
            self.args, self.model
        )
        self.optimizer = optimizer_class(parameter_groups, **optimizer_kwargs)
        return self.optimizer


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_diagnostics = {}
    records = load_subject_records(
        args.images_root,
        args.anthropometrics,
        args.front_images,
        diagnostics=scan_diagnostics,
    )
    print(f"Dataset scan: {json.dumps(scan_diagnostics, sort_keys=True)}")
    if args.subject_ids_file:
        requested_subjects = json.loads(
            Path(args.subject_ids_file).read_text(encoding="utf-8")
        )
        requested_set = set(requested_subjects)
        records_by_id = {record.subject_id: record for record in records}
        missing_subjects = [
            subject_id
            for subject_id in requested_subjects
            if subject_id not in records_by_id
        ]
        if missing_subjects:
            raise ValueError(
                "Requested subjects are no longer complete: "
                + ", ".join(missing_subjects)
            )
        records = [
            records_by_id[subject_id]
            for subject_id in requested_subjects
            if subject_id in requested_set
        ]
    if args.max_subjects is not None:
        records = records[: args.max_subjects]
    train_records, val_records, test_records = create_subject_splits(
        records, seed=args.seed
    )
    normalizer = TargetNormalizer.fit(train_records)
    train_dataset = ThreeViewDataset(
        train_records,
        normalizer,
        view_jitter_degrees=args.view_jitter_degrees,
        photometric_augmentation=args.photometric_augmentation,
        image_size=args.image_size,
    )
    val_dataset = ThreeViewDataset(val_records, normalizer, image_size=args.image_size)
    test_dataset = ThreeViewDataset(test_records, normalizer, image_size=args.image_size)

    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.image_processor.size = {"longest_edge": args.image_size}
    model = SmolVLMRegressor(
        args.model_name,
        dtype=torch.float32,
        pretrained=not args.random_init_backbone,
    )
    parameter_counts = model.set_trainable(
        args.policy, args.vision_layers, args.language_layers
    )

    config = ExperimentConfig(
        model_name=args.model_name,
        images_root=args.images_root,
        output_dir=args.output_dir,
        policy=args.policy,
        view_jitter_degrees=args.view_jitter_degrees,
        photometric_augmentation=args.photometric_augmentation,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        backbone_learning_rate=args.backbone_learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        image_size=args.image_size,
        max_subjects=args.max_subjects,
        pretrained=not args.random_init_backbone,
    )
    metadata = {
        "config": asdict(config),
        "parameter_counts": parameter_counts,
        "dataset_scan": scan_diagnostics,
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
    print(
        f"Subjects: {len(train_records)} train / {len(val_records)} validation / "
        f"{len(test_records)} test"
    )
    print(
        f"Trainable parameters: {parameter_counts['trainable']:,} / "
        f"{parameter_counts['total']:,}"
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=5,
        load_best_model_at_end=True,
        metric_for_best_model="mae_mm",
        greater_is_better=False,
        save_total_limit=1,
        bf16=torch.cuda.is_available(),
        fp16=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = RegressionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=ThreeViewCollator(processor),
        compute_metrics=metric_fn(normalizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        backbone_learning_rate=args.backbone_learning_rate,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    validation_metrics = trainer.evaluate(val_dataset, metric_key_prefix="validation")
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    trainer.save_model(str(output_dir / "best_model"))
    processor.save_pretrained(output_dir / "processor")

    metadata["results"] = {
        "validation": validation_metrics,
        "test": test_metrics,
    }
    (output_dir / "experiment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata["results"], indent=2))


if __name__ == "__main__":
    main()
