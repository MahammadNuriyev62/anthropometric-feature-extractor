#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from vlm_regression.data import load_subject_records


EXPERIMENTS = (
    ("full_e2e", "full", 0, False, 1e-5, False),
    ("full_e2e_view_jitter", "full", 10, False, 1e-5, False),
    ("full_e2e_photo_aug", "full", 0, True, 1e-5, False),
    ("full_e2e_combined_aug", "full", 10, True, 1e-5, False),
    ("pretrained_features_head_only", "head_only", 0, False, 5e-5, False),
    ("head_only_combined_aug", "head_only", 10, True, 5e-5, False),
    ("connector_combined_aug", "connector", 10, True, 5e-5, False),
    ("vision_last_combined_aug", "vision_last", 10, True, 5e-5, False),
    ("language_last_combined_aug", "language_last", 10, True, 5e-5, False),
    ("random_features_head_only", "head_only", 0, False, 5e-5, True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VLM regression ablation suite.")
    parser.add_argument("--output-root", default="outputs/vlm_ablation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--images-root", default="data")
    parser.add_argument("--anthropometrics", default="data/anthropometrics.csv")
    parser.add_argument("--front-images", default="data/images/front_images.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument(
        "--overwrite", action="store_true", help="Rerun completed experiments."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    records = load_subject_records(
        args.images_root, args.anthropometrics, args.front_images
    )
    if args.max_subjects:
        records = records[: args.max_subjects]
    if len(records) < 3:
        raise ValueError(f"At least 3 complete subjects are required, found {len(records)}")
    subject_manifest = output_root / "subjects.json"
    subject_manifest.write_text(
        json.dumps([record.subject_id for record in records], indent=2),
        encoding="utf-8",
    )
    results = {}
    train_script = Path(__file__).with_name("train_vlm_regression.py")
    for (
        name,
        policy,
        jitter,
        photo_aug,
        backbone_learning_rate,
        random_init,
    ) in EXPERIMENTS:
        if args.skip_full and policy == "full":
            continue
        output_dir = output_root / name
        experiment_file = output_dir / "experiment.json"
        if experiment_file.exists() and not args.overwrite:
            existing = json.loads(experiment_file.read_text(encoding="utf-8"))
            if "results" in existing:
                print(f"\n=== {name}: using completed run ===", flush=True)
                results[name] = existing
                (output_root / "summary.json").write_text(
                    json.dumps(results, indent=2), encoding="utf-8"
                )
                write_summary_csv(output_root / "summary.csv", results)
                continue
        command = [
            sys.executable,
            str(train_script),
            "--output-dir",
            str(output_dir),
            "--policy",
            policy,
            "--view-jitter-degrees",
            str(jitter),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            "3e-4",
            "--backbone-learning-rate",
            str(backbone_learning_rate),
            "--images-root",
            args.images_root,
            "--anthropometrics",
            args.anthropometrics,
            "--front-images",
            args.front_images,
            "--seed",
            str(args.seed),
            "--num-workers",
            str(args.num_workers),
            "--subject-ids-file",
            str(subject_manifest.resolve()),
        ]
        if photo_aug:
            command.append("--photometric-augmentation")
        if random_init:
            command.append("--random-init-backbone")
        if args.max_subjects:
            command.extend(["--max-subjects", str(args.max_subjects)])
        print(f"\n=== {name} ===", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode == 0 and experiment_file.exists():
            results[name] = json.loads(experiment_file.read_text(encoding="utf-8"))
        else:
            results[name] = {"error": f"Exited with status {completed.returncode}"}
        (output_root / "summary.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        write_summary_csv(output_root / "summary.csv", results)
    if any("error" in result for result in results.values()):
        raise SystemExit(1)


def write_summary_csv(path: Path, results: dict) -> None:
    fields = (
        "experiment",
        "policy",
        "pretrained",
        "view_jitter_degrees",
        "photometric_augmentation",
        "validation_mae_mm",
        "validation_challenge_metric",
        "test_mae_mm",
        "test_challenge_metric",
        "mean_baseline_test_mae_mm",
        "mean_baseline_test_challenge_metric",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, result in results.items():
            if "error" in result:
                continue
            config = result["config"]
            metrics = result["results"]
            baseline = result["mean_baseline"]["test"]
            writer.writerow(
                {
                    "experiment": name,
                    "policy": config["policy"],
                    "pretrained": config["pretrained"],
                    "view_jitter_degrees": config["view_jitter_degrees"],
                    "photometric_augmentation": config[
                        "photometric_augmentation"
                    ],
                    "validation_mae_mm": metrics["validation"][
                        "validation_mae_mm"
                    ],
                    "validation_challenge_metric": metrics["validation"][
                        "validation_challenge_metric"
                    ],
                    "test_mae_mm": metrics["test"]["test_mae_mm"],
                    "test_challenge_metric": metrics["test"][
                        "test_challenge_metric"
                    ],
                    "mean_baseline_test_mae_mm": baseline["mae_mm"],
                    "mean_baseline_test_challenge_metric": baseline[
                        "challenge_metric"
                    ],
                }
            )


if __name__ == "__main__":
    main()
