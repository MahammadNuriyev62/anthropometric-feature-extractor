from pathlib import Path
from typing import List, Tuple
import torch
from ultralytics import YOLO
import numpy as np

from src.heic_3d_image import Heic3DImage
from .anthropometrics_extractor import AnthropometricsExtractor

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


class Extractor(AnthropometricsExtractor):
    """Anthropometrics extractor implementation."""

    def __init__(
        self,
        seed: int = 42,
        ear_detector_path="./outputs/ear_detection_model.pt",
        ear_keypoint_model_path="./outputs/ear_keypoint_detection_model.pt",
        head_keypoint_model_path="./outputs/head_keypoint_detection_model.pt",
    ) -> None:
        super().__init__()
        self.device = device
        self.ear_detector = YOLO(ear_detector_path).to(device)
        self.ear_keypoint_detector = YOLO(ear_keypoint_model_path).to(device)
        self.head_keypoint_detector = YOLO(head_keypoint_model_path).to(device)
        self.seed = seed

    def extract(self, image_paths: Tuple[Path]) -> np.ndarray:
        if len(image_paths) == 3:
            left_path, front_path, right_path = image_paths
        elif len(image_paths) == 36:
            left_path = image_paths[0]
            front_path = image_paths[17]
            right_path = image_paths[35]
        elif len(image_paths) == 72:
            left_path = image_paths[17]
            front_path = image_paths[35]
            right_path = image_paths[53]
        else:
            raise ValueError(
                "Invalid number of images provided. Expected 3, 36, or 72 images."
            )

        left_image = Heic3DImage(left_path)
        front_image = Heic3DImage(front_path)
        right_image = Heic3DImage(right_path, flip_horizontally=True)

        # self.calculate_pinna(heic_image=Heic3DImage(left_path))
        lA, lB, lC, lD, lE, lF, lG, lH = self.detect_ear_landmarks(left_image)
        rA, rB, rC, rD, rE, rF, rG, rH = self.detect_ear_landmarks(right_image)
        fI, fJ = self.detect_head_landmarks(front_image)

        distances = [
            img.calculate_pixel_distance_3d(
                p1[0],
                p1[1],
                p2[0],
                p2[1],
                image_size=(img.rgb_shape[1], img.rgb_shape[0]),
            )
            for (p1, p2, img) in [
                (fI, fJ, front_image),
                (lC, lB, left_image),
                (lD, lA, left_image),
                (lF, lC, left_image),
                (lG, lH, left_image),
                (lA, lE, left_image),
                (rC, rB, right_image),
                (rD, rA, right_image),
                (rF, rC, right_image),
                (rG, rH, right_image),
                (rA, rE, right_image),
            ]
        ]

        return np.array([d["distance_m"] for d in distances])

    def detect_ear_landmarks(
        self, image: Heic3DImage, conf_threshold: float = 0.5
    ) -> List[np.ndarray]:
        image_bgr = image.rgb_bgr_original

        # Detect ear bounding boxes
        ear_results = self.ear_detector(image_bgr, seed=self.seed)

        # Get the first bounding box coordinates
        x1, y1, x2, y2 = ear_results[0].boxes[0].xyxy[0].int().tolist()

        # Crop ear region
        ear_crop = image_bgr[y1:y2, x1:x2]

        # Detect keypoints on cropped ear
        keypoint_results = self.ear_keypoint_detector(ear_crop, seed=self.seed)

        landmarks = keypoint_results[0].keypoints.xy[0].cpu().numpy().tolist()

        return [
            np.array([landmark[0] + x1, landmark[1] + y1]) for landmark in landmarks
        ]

    def detect_head_landmarks(
        self, image: Heic3DImage, conf_threshold: float = 0.5
    ) -> List[np.ndarray]:
        image_bgr = image.rgb_bgr_original

        keypoint_results = self.head_keypoint_detector(image_bgr, seed=self.seed)

        landmarks = keypoint_results[0].keypoints.xy[0].cpu().numpy().tolist()

        return landmarks
