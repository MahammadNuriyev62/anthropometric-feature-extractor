from pathlib import Path
from typing import List, Tuple, Any
import torch
import numpy as np
import numpy.typing as npt
from ultralytics import YOLO
from ultralytics.engine.results import Results
import cv2
from src.heic_3d_image import Heic3DImage
from src.measure_head_model import DepthHeadModel
from src.measure_pinna_model import DepthPinnaNet
from .anthropometrics_extractor import AnthropometricsExtractor
from src.globals import ANTHROPOMETRICS_MEAN


EAR_CROP_HEIGHT = 64
EAR_CROP_WIDTH = 64
HEAD_CROP_HEIGHT = 64
HEAD_CROP_WIDTH = 64


# Check device availability
device = "cpu"
if torch.backends.mps.is_available():
    print("MPS is available! Using GPU acceleration.")
    device = "mps"
elif torch.cuda.is_available():
    print("CUDA is available! Using GPU acceleration.")
    device = "cuda"
else:
    print("No GPU acceleration available, using CPU.")


class Extractor(AnthropometricsExtractor):
    """Anthropometrics extractor implementation."""

    def __init__(
        self,
        seed=42,
        ear_detector_path="./outputs/ear_detection_model.pt",
        head_detector_path="./outputs/head_detection_model.pt",
        head_model_path="./outputs/smolhead.pth",
        pinna_model_paths = [
            "ensemble_ckpts/1.pth",
            "ensemble_ckpts/2.pth",
            "ensemble_ckpts/3.pth",
            "ensemble_ckpts/4.pth",
            "ensemble_ckpts/5.pth",
            ],
        head_model_paths = [
            "head_ensemble_ckpts/1.pth",
            "head_ensemble_ckpts/2.pth",
            "head_ensemble_ckpts/3.pth",
            "head_ensemble_ckpts/4.pth",
            "head_ensemble_ckpts/5.pth",
            ],
        **kwargs: Any,
    ) -> None:
        super().__init__()
        # Set all random seeds
        self.seed = seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        self.device = device
        self.ear_detector = YOLO(ear_detector_path).to(device)
        self.head_detector = YOLO(head_detector_path).to(device)
        self.measure_pinna_models: List[DepthPinnaNet] = []
        self.measure_head_models: List[DepthPinnaNet] = []
        for path in pinna_model_paths:
            model = DepthPinnaNet().to(device)
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=True)['state_dict']
            )
            model.eval()
            self.measure_pinna_models.append(model)
        for path in head_model_paths:
            model = DepthPinnaNet(input_channels=1, num_outputs=1).to(device)
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=True)
            )
            model.eval()
            self.measure_head_models.append(model)

        self.ear_detector.eval()
        self.head_detector.eval()

    def extract(self, image_paths: Tuple[Path, ...]) -> npt.NDArray[np.float32]:
        """
        Extract anthropometric measurements from images.

        Args:
            image_paths: Tuple of Path objects to HEIC images

        Returns:
            Array of measurements
        """
        left_image, front_image, right_image = self.extract_images(image_paths)

        right_measurements = self.detect_ear_measurements(right_image)
        print("Right ear measurements:", right_measurements)
        left_measurements = self.detect_ear_measurements(left_image)
        print("Left ear measurements:", left_measurements)
        head_measurements = self.detect_head_measurements(front_image)
        print("Head measurements:", head_measurements)

        left_measurements_flat = np.array(left_measurements).flatten()
        right_measurements_flat = np.array(right_measurements).flatten()
        head_measurements_flat = np.array(head_measurements).flatten()

        result: npt.NDArray[np.float32] = np.concatenate(
            [
                # ANTHROPOMETRICS_MEAN[0:1],  # Use mean head measurement as placeholder
                head_measurements_flat,
                left_measurements_flat,
                right_measurements_flat,
            ],
            axis=0,
        )
        return result

    def detect_ear_measurements(
        self, image: Heic3DImage, conf_threshold: float = 0.5
    ) -> npt.NDArray[np.float32]:
        """
        Detect ear and predict measurements using the neural network.

        Args:
            image: HEIC 3D image object
            conf_threshold: Confidence threshold for detection (unused currently)

        Returns:
            Array of 5 measurements
        """
        image_bgr = image.rgb_original

        # Detect ear bounding boxes
        ear_results: List[Results] = self.ear_detector(image_bgr, seed=self.seed)

        if (
            ear_results is None
            or len(ear_results) == 0
            or ear_results[0].boxes is None
            or len(ear_results[0].boxes) == 0
        ):
            print("No ear detected, falling back to mean values.")
            return ANTHROPOMETRICS_MEAN[1:6]  # Return mean values if no ear detected

        # Get the first bounding box coordinates
        x1, y1, x2, y2 = ear_results[0].boxes[0].xyxy[0].int().tolist()

        depth_x1 = int(x1 * image._depth_width / image._rgb_width)
        depth_y1 = int(y1 * image._depth_height / image._rgb_height)
        depth_x2 = int(x2 * image._depth_width / image._rgb_width)
        depth_y2 = int(y2 * image._depth_height / image._rgb_height)

        depth_cropped = image.depth_original[depth_y1:depth_y2, depth_x1:depth_x2]

        depth_resized = cv2.resize(
            depth_cropped,
            (EAR_CROP_WIDTH, EAR_CROP_HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        )

        ci = image.get_camera_intrinsics_cropped(
            image.depth_original.shape,  # type: ignore
            (depth_x1, depth_y1, depth_x2, depth_y2),
            depth_resized.shape,  # type: ignore
        )

        depth_tensor = (
            torch.from_numpy(depth_resized)
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        intrinsics_tensor = (
            torch.from_numpy(np.array([ci["fx"], ci["fy"], ci["cx"], ci["cy"]]))
            .float()
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            all_measurements = np.array([
                model(depth_tensor, intrinsics_tensor).squeeze(0).cpu() for model in self.measure_pinna_models])
            return np.mean(all_measurements, axis=0) # [5]

        return ANTHROPOMETRICS_MEAN[1:6]

    def detect_head_measurements(
        self, image: Heic3DImage, conf_threshold: float = 0.5
    ) -> npt.NDArray[np.float32]:
        """
        Detect head and predict measurements using the neural network.

        Args:
            image: HEIC 3D image object
            conf_threshold: Confidence threshold for detection (unused currently)

        Returns:
            Array of 5 measurements
        """
        image_bgr = image.rgb_original

        # Detect head bounding boxes
        head_results: List[Results] = self.head_detector(image_bgr, seed=self.seed)

        if (
            head_results is None
            or len(head_results) == 0
            or head_results[0].boxes is None
            or len(head_results[0].boxes) == 0
        ):
            print("No head detected, falling back to mean values.")
            return ANTHROPOMETRICS_MEAN[0:1]  # Return mean values if no head detected

        # Get the first bounding box coordinates
        x1, y1, x2, y2 = head_results[0].boxes[0].xyxy[0].int().tolist()

        depth_x1 = int(x1 * image._depth_width / image._rgb_width)
        depth_y1 = int(y1 * image._depth_height / image._rgb_height)
        depth_x2 = int(x2 * image._depth_width / image._rgb_width)
        depth_y2 = int(y2 * image._depth_height / image._rgb_height)

        depth_cropped = image.depth_original[depth_y1:depth_y2, depth_x1:depth_x2]

        depth_resized = cv2.resize(
            depth_cropped,
            (HEAD_CROP_WIDTH, HEAD_CROP_HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        )

        ci = image.get_camera_intrinsics_cropped(
            image.depth_original.shape,  # type: ignore
            (depth_x1, depth_y1, depth_x2, depth_y2),
            depth_resized.shape,  # type: ignore
        )

        depth_tensor = (
            torch.from_numpy(depth_resized)
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        intrinsics_tensor = (
            torch.from_numpy(np.array([ci["fx"], ci["fy"], ci["cx"], ci["cy"]]))
            .float()
            .unsqueeze(0)
            .to(self.device)
        )
    
        with torch.no_grad():
            all_measurements = np.array([
                model(depth_tensor, intrinsics_tensor).squeeze(0).cpu() for model in self.measure_head_models])
            return np.mean(all_measurements, axis=0) # [5]

        return ANTHROPOMETRICS_MEAN[0:1]

    def extract_images(
        self, image_paths: Tuple[Path, ...]
    ) -> Tuple[Heic3DImage, Heic3DImage, Heic3DImage]:
        """
        Extract left, front, and right images from the provided paths.

        Args:
            image_paths: Tuple of Path objects (3, 36, or 72 images)

        Returns:
            Tuple of (left_image, front_image, right_image)

        Raises:
            ValueError: If number of images is not 3, 36, or 72
        """

        if len(image_paths) == 3:
            left_path, front_path, right_path = image_paths
        elif len(image_paths) == 36:
            left_path = image_paths[0]
            front_path = image_paths[17]
            right_path = image_paths[35]
        elif len(image_paths) == 72:
            left_path = image_paths[18]  # image_paths[0] is the rear most image
            front_path = image_paths[36]
            right_path = image_paths[54]
        else:
            raise ValueError(
                "Invalid number of images provided. Expected 3, 36, or 72 images."
            )

        return (
            Heic3DImage(left_path),
            Heic3DImage(front_path),
            Heic3DImage(right_path, flip_horizontally=True),
        )
