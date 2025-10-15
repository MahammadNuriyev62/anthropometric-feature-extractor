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
        default="./ensemble_results_e2e.jsonl",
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
        image_set=InputImageSet.FULL,
    )

    # Initialize extractor with model paths from arguments
    extractor = Extractor(
        seed=args.seed,
    )
    
    test_set = ['P0129', 'P0045', 'P0092', 'P0050', 'P0078', 'P0042', 'P0054', 'P0075', 'P0014', 'P0089']


    # Process dataset
    for image_paths, anthropometrics in dataset:
        subject = image_paths[0].parent.name
        print("subject: ", subject)
        
        if subject not in test_set:
            continue
        
        anthropometrics_extracted = extractor.extract(image_paths)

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
