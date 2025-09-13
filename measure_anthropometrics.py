#!/usr/bin/env python3
"""
Refactored Ear Landmark Detector using the Heic3DImage class.
Cleaner implementation with better separation of concerns.
"""

import json
import argparse
from src.extractor import Extractor
from src.dataset import Dataset, InputImageSet


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Process dataset with ear and head landmark detection models"
    )

    parser.add_argument(
        "--ear-detector-path",
        type=str,
        default="./outputs/ear_detection_model.pt",
        help="Path to the ear detection model (default: ./outputs/ear_detection_model.pt)",
    )

    parser.add_argument(
        "--ear-keypoint-model-path",
        type=str,
        default="./outputs/ear_keypoint_detection_model.pt",
        help="Path to the ear keypoint detection model (default: ./outputs/ear_keypoint_detection_model.pt)",
    )

    parser.add_argument(
        "--head-keypoint-model-path",
        type=str,
        default="./outputs/head_keypoint_detection_model.pt",
        help="Path to the head keypoint detection model (default: ./outputs/head_keypoint_detection_model.pt)",
    )

    parser.add_argument(
        "--images-root",
        type=str,
        default="./data/images",
        help="Root directory for images (default: ./data/images)",
    )

    parser.add_argument(
        "--anthropometrics-path",
        type=str,
        default="./data/anthropometrics.csv",
        help="Path to anthropometrics CSV file (default: ./data/anthropometrics.csv)",
    )

    parser.add_argument(
        "--front-images-path",
        type=str,
        default="./data/images/front_images.csv",
        help="Path to front images CSV file (default: ./data/images/front_images.csv)",
    )

    parser.add_argument(
        "--output-file",
        type=str,
        default="./results_e2e.jsonl",
        help="Output file path for results (default: ./results_e2e.jsonl)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    return parser.parse_args()


def main():
    """Main entry point for processing dataset."""
    args = parse_arguments()

    # Initialize dataset
    dataset = Dataset(
        images_root=args.images_root,
        anthropometrics_path=args.anthropometrics_path,
        front_images_path=args.front_images_path,
        image_set=InputImageSet.FRONT_LEFT_RIGHT,
    )

    # Initialize extractor with model paths from arguments
    extractor = Extractor(
        seed=args.seed,
        ear_detector_path=args.ear_detector_path,
        ear_keypoint_model_path=args.ear_keypoint_model_path,
        head_keypoint_model_path=args.head_keypoint_model_path,
    )

    # Process dataset
    for image_paths, anthropometrics in dataset:
        anthropometrics_extracted = extractor.extract(image_paths)
        subject = image_paths[0].parent.name

        with open(args.output_file, "a") as f:
            result = {
                "subject": subject,
                "extracted": anthropometrics_extracted.tolist(),
                "ground_truth": anthropometrics.tolist(),
            }
            f.write(json.dumps(result) + "\n")

    print(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
