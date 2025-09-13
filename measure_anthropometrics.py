#!/usr/bin/env python3
"""
Refactored Ear Landmark Detector using the Heic3DImage class.
Cleaner implementation with better separation of concerns.
"""

import json
from src.extractor import Extractor
from src.dataset import Dataset, InputImageSet


def main():
    """Main entry point for processing dataset."""
    dataset = Dataset(
        images_root="./data/images",
        anthropometrics_path="./data/anthropometrics.csv",
        front_images_path="./data/images/front_images.csv",
        image_set=InputImageSet.FRONT_LEFT_RIGHT,
    )

    for image_paths, anthropometrics in dataset:
        anthropometrics_extracted = Extractor().extract(image_paths)
        subject = image_paths[0].parent.name

        with open("./results_e2e.jsonl", "a") as f:
            result = {
                "subject": subject,
                "extracted": anthropometrics_extracted.tolist(),
                "ground_truth": anthropometrics.tolist(),
            }
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
