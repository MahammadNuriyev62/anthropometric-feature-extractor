#!/usr/bin/env python3
"""
Refactored Ear Landmark Detector using the Heic3DImage class.
Cleaner implementation with better separation of concerns.
"""

from src.heic_3d_image import Heic3DImage
from ultralytics import YOLO
import cv2
import numpy as np
import torch
import json
from src.dataset import Dataset, InputImageSet
from typing import List, Dict, Optional, Tuple


# Check device availability
if torch.backends.mps.is_available():
    print("MPS is available! Using GPU acceleration.")
    device = "mps"
elif torch.cuda.is_available():
    print("CUDA is available! Using GPU acceleration.")
    device = "cuda"
else:
    print("No GPU acceleration available, using CPU.")
    device = "cpu"


# fmt: off
SKIP = ['P0001', 'P0002', 'P0003', 'P0005', 'P0006', 'P0007', 'P0008', 'P0009', 'P0010', 'P0011', 'P0012', 'P0018', 'P0020', 'P0021', 'P0022', 'P0025', 'P0026', 'P0027', 'P0028', 'P0029', 'P0030', 'P0031', 'P0032', 'P0033', 'P0034', 'P0035', 'P0037', 'P0038', 'P0039', 'P0040', 'P0049', 'P0051', 'P0055', 'P0056', 'P0060', 'P0061', 'P0062', 'P0065', 'P0066', 'P0067', 'P0068', 'P0071', 'P0073', 'P0074', 'P0075', 'P0076', 'P0077', 'P0078', 'P0079', 'P0081', 'P0083', 'P0085', 'P0086', 'P0087', 'P0088', 'P0089', 'P0090', 'P0092', 'P0093', 'P0096', 'P0097', 'P0100', 'P0101', 'P0103', 'P0104', 'P0105', 'P0106', 'P0107', 'P0108', 'P0109', 'P0110', 'P0114', 'P0116', 'P0118', 'P0121', 'P0122', 'P0123', 'P0124', 'P0125', 'P0128', 'P0129', 'P0130', 'P0131', 'P0132', 'P0133', 'P0134', 'P0135', 'P0136', 'P0139', 'P0140', 'P0141', 'P0143', 'P0145', 'P0146', 'P0147', 'P0148', 'P0149', 'P0151', 'P0153', 'P0154', 'P0155', 'P0156', 'P0158', 'P0159', 'P0160', 'P0161', 'P0162', 'P0163', 'P0166', 'P0168', 'P0169', 'P0170', 'P0171', 'P0172', 'P0175', 'P0180', 'P0181', 'P0183', 'P0184', 'P0187', 'P0190', 'P0191', 'P0192', 'P0193', 'P0194', 'P0195', 'P0198', 'P0200', 'P0202', 'P0203', 'P0204', 'P0205', 'P0206', 'P0212', 'P0213', 'P0214', 'P0215', 'P0216', 'P0217', 'P0219', 'P0220', 'P0225', 'P0226', 'P0227', 'P0228', 'P0229', 'P0230', 'P0231', 'P0232', 'P0233', 'P0235', 'P0236', 'P0237', 'P0239', 'P0240', 'P0241', 'P0243', 'P0244', 'P0246', 'P0247', 'P0248', 'P0250', 'P0251', 'P0252', 'P0253', 'P0255', 'P0256', 'P0257', 'P0258', 'P0259', 'P0260', 'P0262', 'P0263', 'P0265', 'P0267', 'P0268', 'P0270', 'P0271', 'P0273', 'P0274', 'P0275', 'P0276', 'P0277', 'P0279', 'P0280', 'P0281', 'P0282', 'P0283', 'P0285', 'P0286', 'P0288', 'P0289', 'P0291', 'P0292', 'P0295', 'P0296', 'P0297', 'P0299', 'P0300', 'P0301', 'P0302', 'P0303', 'P0305', 'P0306', 'P0308', 'P0310', 'P0311', 'P0314', 'P0317', 'P0318', 'P0319', 'P0320', 'P0321', 'P0322']


class EarLandmarkDetector:
    """Handles ear detection and landmark extraction."""

    def __init__(self, ear_model_path: str, keypoint_model_path: str):
        """Initialize the detector with model paths."""
        self.ear_detector = YOLO(ear_model_path).to(device)
        self.keypoint_detector = YOLO(keypoint_model_path).to(device)
        self.landmark_labels = ["A", "B", "C", "D", "E", "F", "G", "H"]

    def detect_landmarks(
        self, image_bgr: np.ndarray, conf_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Detect ear landmarks in an image.

        Args:
            image_bgr: BGR image (OpenCV format)
            conf_threshold: Confidence threshold for detections

        Returns:
            List of detected ears with landmarks
        """
        all_landmarks = []

        # Step 1: Detect ear bounding boxes
        ear_results = self.ear_detector(image_bgr, seed=42)

        for result in ear_results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    conf = box.conf.item()
                    if conf > conf_threshold:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].int().tolist()

                        # Crop ear region
                        ear_crop = image_bgr[y1:y2, x1:x2]

                        # Step 2: Detect keypoints on cropped ear
                        keypoint_results = self.keypoint_detector(ear_crop, seed=42)

                        for kp_result in keypoint_results:
                            if kp_result.keypoints is not None:
                                # Get keypoints (8 landmarks)
                                keypoints = kp_result.keypoints.xy.cpu().numpy()
                                kp_conf = kp_result.keypoints.conf.cpu().numpy()

                                for ear_kpts, ear_conf in zip(keypoints, kp_conf):
                                    # Transform keypoints back to original image coordinates
                                    original_keypoints = []
                                    keypoint_confidences = []
                                    for i, (kx, ky) in enumerate(ear_kpts):
                                        if ear_conf[i] > conf_threshold:
                                            # Map crop coordinates to original image
                                            orig_x = int(kx + x1)
                                            orig_y = int(ky + y1)
                                            original_keypoints.append((orig_x, orig_y))
                                            keypoint_confidences.append(ear_conf[i])

                                    all_landmarks.append(
                                        {
                                            "bbox": (x1, y1, x2, y2),
                                            "keypoints": original_keypoints,
                                            "keypoint_confidences": keypoint_confidences,
                                            "bbox_conf": conf,
                                        }
                                    )

        return all_landmarks


class Ear3DAnalyzer:
    """Analyzes 3D distances between ear landmarks using Heic3DImage."""

    # Define landmark pairs to measure
    LANDMARK_PAIRS = [
        ("C-B", 2, 1),  # C-B
        ("A-D", 0, 3),  # A-D
        ("C-F", 2, 5),  # C-F
        ("G-H", 6, 7),  # G-H
        ("A-E", 0, 4),  # A-E
    ]

    def __init__(self, heic_image: Heic3DImage):
        """Initialize with a Heic3DImage instance."""
        self.heic_image = heic_image

    def calculate_landmark_distances(self, landmarks: List[Dict]) -> List[Dict]:
        """
        Calculate 3D distances between landmark pairs for all detected ears.

        Args:
            landmarks: List of detected ears with keypoints

        Returns:
            List of distance measurements for each ear
        """
        all_distances = []
        image_size = (
            self.heic_image.rgb_shape[1],
            self.heic_image.rgb_shape[0],
        )  # (width, height)

        for ear_idx, ear_data in enumerate(landmarks):
            keypoints = ear_data["keypoints"]

            # Check if we have all 8 landmarks
            if len(keypoints) < 8:
                print(f"Ear {ear_idx + 1}: Insufficient landmarks ({len(keypoints)}/8)")
                all_distances.append({"ear_index": ear_idx, "distances": None})
                continue

            distances = {}

            for pair_name, idx1, idx2 in self.LANDMARK_PAIRS:
                # Get 2D coordinates
                x1, y1 = keypoints[idx1]
                x2, y2 = keypoints[idx2]

                # Calculate 3D distance using Heic3DImage
                result = self.heic_image.calculate_pixel_distance_3d(
                    x1, y1, x2, y2, image_size=image_size
                )

                distances[pair_name] = result

            all_distances.append({"ear_index": ear_idx, "distances": distances})

        return all_distances


class EarMeasurementVisualizer:
    """Handles visualization of ear landmarks and measurements."""

    LANDMARK_COLORS = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 128),
        (255, 165, 0),
    ]

    PAIR_COLORS = {
        "C-B": (255, 255, 0),  # Yellow
        "A-D": (0, 255, 255),  # Cyan
        "C-F": (255, 0, 255),  # Magenta
        "G-H": (0, 255, 0),  # Green
        "A-E": (255, 165, 0),  # Orange
    }

    @staticmethod
    def visualize(
        image_bgr: np.ndarray, landmarks: List[Dict], distances_3d: List[Dict]
    ) -> np.ndarray:
        """Create visualization with landmarks and 3D distances."""
        img = image_bgr.copy()
        labels = ["A", "B", "C", "D", "E", "F", "G", "H"]

        for ear_idx, (ear_data, dist_data) in enumerate(zip(landmarks, distances_3d)):
            x1, y1, x2, y2 = ear_data["bbox"]
            keypoints = ear_data["keypoints"]

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"Ear {ear_idx + 1}: {ear_data['bbox_conf']:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

            # Draw keypoints
            for i, (x, y) in enumerate(keypoints[:8]):  # Ensure max 8 points
                color = EarMeasurementVisualizer.LANDMARK_COLORS[i]
                cv2.circle(img, (x, y), 8, color, -1)
                cv2.putText(
                    img,
                    labels[i],
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    color,
                    3,
                )

            # Draw lines and distances
            if dist_data["distances"] and len(keypoints) >= 8:
                for pair_name, idx1, idx2 in Ear3DAnalyzer.LANDMARK_PAIRS:
                    p1 = keypoints[idx1]
                    p2 = keypoints[idx2]
                    line_color = EarMeasurementVisualizer.PAIR_COLORS[pair_name]

                    # Draw line
                    cv2.line(img, p1, p2, line_color, 2)

                    # Draw distance text
                    if pair_name in dist_data["distances"]:
                        distance_cm = dist_data["distances"][pair_name]["distance_cm"]
                        mid_x = (p1[0] + p2[0]) // 2
                        mid_y = (p1[1] + p2[1]) // 2
                        text = f"{pair_name}: {distance_cm:.1f}cm"
                        cv2.putText(
                            img,
                            text,
                            (mid_x - 30, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            line_color,
                            2,
                            cv2.LINE_AA,
                        )

        return img


def process_heic_with_3d_measurements(
    heic_image: Heic3DImage,
    ear_model_path: str = "./outputs/ear_detection_model.pt",
    keypoint_model_path: str = "./outputs/ear_keypoint_detection_model.pt",
    output_path: Optional[str] = None,
    visualize: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Process a HEIC image with 3D ear measurements.

    Args:
        image_path: Path to HEIC image
        ear_model_path: Path to ear detection model
        keypoint_model_path: Path to keypoint detection model
        output_path: Optional path to save visualization
        visualize: Whether to display results

    Returns:
        Tuple of (landmarks, 3D distances)
    """
    print(f"Using device: {device}")
    print(f"Loaded: {heic_image}")

    # Get BGR image for detection
    image_bgr = heic_image.rgb_bgr_original

    # Initialize detector
    detector = EarLandmarkDetector(ear_model_path, keypoint_model_path)

    # Detect landmarks
    landmarks = detector.detect_landmarks(image_bgr)
    print(f"Detected {len(landmarks)} ears with landmarks")

    # Calculate 3D distances
    analyzer = Ear3DAnalyzer(heic_image)
    distances_3d = analyzer.calculate_landmark_distances(landmarks)

    # Print results
    for dist_data in distances_3d:
        ear_idx = dist_data["ear_index"]
        distances = dist_data["distances"]

        if distances:
            print(f"\nEar {ear_idx + 1} - 3D Distances:")
            for pair_name, dist_info in distances.items():
                print(
                    f"  {pair_name}: {dist_info['distance_cm']:.1f} cm "
                    f"({dist_info['distance_mm']:.1f} mm)"
                )

    # Visualize if requested
    if visualize:
        result_img = EarMeasurementVisualizer.visualize(
            image_bgr, landmarks, distances_3d
        )

        # Display
        cv2.imshow("Ear Landmarks with 3D Measurements", result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, result_img)
            print(f"Saved visualization to: {output_path}")

    return landmarks, distances_3d


def main():
    """Main entry point for processing dataset."""
    dataset = Dataset(
        images_root="./data/images",
        anthropometrics_path="./data/anthropometrics.csv",
        front_images_path="./data/images/front_images.csv",
        image_set=InputImageSet.FRONT_LEFT_RIGHT,
    )

    results = []

    for image_paths, anthropometrics in dataset:
        left_image_path = image_paths[0]
        right_image_path = image_paths[2]  # type: ignore
        subject = left_image_path.parent.name
        
        if subject in SKIP:
            print(f"Skipping {subject}")
            continue

        try:
            # Process image
            landmarks_left, distances_3d_left = process_heic_with_3d_measurements(
                Heic3DImage(left_image_path),
                visualize=False,  # Set to True if you want to see each image
            )

            landmarks_right, distances_3d_right = process_heic_with_3d_measurements(
                Heic3DImage(right_image_path, flip_horizontally=True),
                visualize=False,  # Set to True if you want to see each image
            )

            # Extract measurements for left ear (first detected ear)
            if (
                distances_3d_left
                and distances_3d_left[0]["distances"]
                and distances_3d_right
                and distances_3d_right[0]["distances"]
            ):
                measurements_left = [
                    dist_info["distance_m"]
                    for dist_info in distances_3d_left[0]["distances"].values()
                ]
                measurements_right = [
                    dist_info["distance_m"]
                    for dist_info in distances_3d_right[0]["distances"].values()
                ]
                
                p1_left, p2_left, p3_left, p4_left, p5_left = measurements_left
                p1_right, p2_right, p3_right, p4_right, p5_right = measurements_right

                result = {
                    "subject": subject,
                    "p1_left": {"predicted": p1_left, "ground_truth": anthropometrics[1]},
                    "p2_left": {"predicted": p2_left, "ground_truth": anthropometrics[2]},
                    "p3_left": {"predicted": p3_left, "ground_truth": anthropometrics[3]},
                    "p4_left": {"predicted": p4_left, "ground_truth": anthropometrics[4]},
                    "p5_left": {"predicted": p5_left, "ground_truth": anthropometrics[5]},
                    "p1_right": {"predicted": p1_right, "ground_truth": anthropometrics[6]},
                    "p2_right": {"predicted": p2_right, "ground_truth": anthropometrics[7]},
                    "p3_right": {"predicted": p3_right, "ground_truth": anthropometrics[8]},
                    "p4_right": {"predicted": p4_right, "ground_truth": anthropometrics[9]},
                    "p5_right": {"predicted": p5_right, "ground_truth": anthropometrics[10]},
                }
                results.append(result)

                # Save to JSONL
                with open("./results.jsonl", "a") as f:
                    print("HELLO", results)
                    f.write(json.dumps(result) + "\n")

                print(f"Processed {subject} successfully")

        except Exception as e:
            print(f"Error processing {subject}: {e}")
            continue

    print(f"\nProcessed {len(results)} subjects successfully")


if __name__ == "__main__":
    main()
