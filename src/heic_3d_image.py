#!/usr/bin/env python3
"""
Unified class for handling HEIC images with depth data.
Provides seamless access to RGB images, depth maps, and 3D coordinate conversion.
"""

import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener
import exiftool
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import cv2


# Register HEIF opener
register_heif_opener()


class Heic3DImage:
    """
    A comprehensive class for handling HEIC images with depth data.

    This class loads all data immediately upon initialization and provides
    clean interfaces for accessing RGB images, depth maps, and converting
    between 2D pixels and 3D coordinates at any resolution.

    Attributes are loaded immediately - no lazy loading with None values.
    """

    def __init__(self, image_path: str | Path, flip_horizontally: bool = False):
        """
        Initialize the Heic3DImage with all data loaded immediately.

        Args:
            image_path: Path to the HEIC image file
        """
        self._image_path = Path(image_path)
        if not self._image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Load metadata
        self._metadata = self._load_metadata()

        # Extract disparity parameters
        self._disparity_min = self._metadata["XMP:FloatMinValue"]
        self._disparity_max = self._metadata["XMP:FloatMaxValue"]
        self._disparity_resolution = self._metadata["XMP:IntMaxValue"]
        self._pixel_size = self._metadata.get("XMP:PixelSize", 0)

        self._rgb_original, self._disparity_raw = self._load_image_and_depth()
        self._depth_original = self._compute_depth_from_disparity()

        self._depth_original = cv2.medianBlur(
            self._depth_original.astype(np.float32), 5
        )

        # Store dimensions
        self._rgb_height, self._rgb_width = self._rgb_original.shape[:2]
        self._depth_height, self._depth_width = self._depth_original.shape

        # Extract camera intrinsics (original resolution)
        self._fx_orig = self._extract_intrinsic("fx")
        self._fy_orig = self._extract_intrinsic("fy")
        self._cx_orig = self._extract_intrinsic("cx")
        self._cy_orig = self._extract_intrinsic("cy")

        if flip_horizontally:
            self._rgb_original = np.fliplr(self._rgb_original)
            self._disparity_raw = np.fliplr(self._disparity_raw)
            self._depth_original = np.fliplr(self._depth_original)

            self._cx_orig = self._rgb_width - 1 - self._cx_orig

    def _load_metadata(self) -> Dict[str, Any]:
        """Load and return camera metadata using ExifTool."""
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(self._image_path.as_posix())[0]
        return metadata

    def _load_image_and_depth(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load RGB image and raw disparity data."""
        with Image.open(self._image_path) as im:
            # RGB image - rotate 90 degrees (standard for iPhone depth photos)
            rgb_array = np.array(im.transpose(Image.Transpose.ROTATE_90))

            # Get disparity image and flip it (standard transformation)
            disparity = np.flipud(np.array(im.info["depth_images"][0]).T)

            return rgb_array, disparity

    def _compute_depth_from_disparity(self) -> np.ndarray:
        """Convert raw disparity values to depth in meters."""
        disparity_range = (self._disparity_min, self._disparity_max)

        disparity_normalized = (
            self._disparity_raw / self._disparity_resolution * np.diff(disparity_range)
            + self._disparity_min
        )
        return 1 / disparity_normalized

    def _extract_intrinsic(self, param: str) -> float:
        """Extract specific camera intrinsic parameter."""
        intrinsics_flat = self._metadata["XMP:IntrinsicMatrix"]
        intrinsics = np.array(intrinsics_flat).reshape([3, 3]).T

        if param == "fx":
            return intrinsics[0, 0]
        elif param == "fy":
            return intrinsics[1, 1]
        elif param == "cx":
            return intrinsics[0, 2]
        elif param == "cy":
            return intrinsics[1, 2]
        else:
            raise ValueError(f"Unknown intrinsic parameter: {param}")

    @property
    def rgb_original(self) -> np.ndarray:
        """Get the original RGB image (already rotated)."""
        return self._rgb_original.copy()

    @property
    def rgb_bgr_original(self) -> np.ndarray:
        """Get the original image in BGR format (for OpenCV)."""
        return cv2.cvtColor(self._rgb_original, cv2.COLOR_RGB2BGR)

    @property
    def depth_original(self) -> np.ndarray:
        """Get the original depth map in meters."""
        return self._depth_original.copy()

    @property
    def disparity_raw(self) -> np.ndarray:
        """Get the raw disparity map."""
        return self._disparity_raw.copy()

    @property
    def rgb_shape(self) -> Tuple[int, int]:
        """Get (height, width) of the RGB image."""
        return (self._rgb_height, self._rgb_width)

    @property
    def depth_shape(self) -> Tuple[int, int]:
        """Get (height, width) of the depth map."""
        return (self._depth_height, self._depth_width)

    @property
    def depth_range(self) -> Tuple[float, float]:
        """Get (min, max) depth values in meters."""
        valid_depths = self._depth_original[~np.isnan(self._depth_original)]
        if len(valid_depths) == 0:
            return (0.0, 0.0)
        return (float(np.min(valid_depths)), float(np.max(valid_depths)))

    @property
    def camera_intrinsics_original(self) -> Dict[str, float]:
        """Get camera intrinsics at original resolution."""
        return {
            "fx": self._fx_orig,
            "fy": self._fy_orig,
            "cx": self._cx_orig,
            "cy": self._cy_orig,
        }

    def get_rgb_resized(self, size: Tuple[int, int]) -> np.ndarray:
        """
        Get RGB image resized to specified dimensions.

        Args:
            size: (width, height) for the resized image

        Returns:
            Resized RGB image
        """
        width, height = size
        img_pil = Image.fromarray(self._rgb_original)
        resized = img_pil.resize((width, height), Image.Resampling.LANCZOS)
        return np.array(resized)

    def get_depth_resized(self, size: Tuple[int, int]) -> np.ndarray:
        """
        Get depth map resized to specified dimensions.

        Args:
            size: (width, height) for the resized depth map

        Returns:
            Resized depth map in meters
        """
        width, height = size
        depth_pil = Image.fromarray(self._depth_original)
        resized = depth_pil.resize((width, height), Image.Resampling.BILINEAR)
        return np.array(resized)

    def get_camera_intrinsics_scaled(
        self, image_size: Tuple[int, int]
    ) -> Dict[str, float]:
        """
        Get camera intrinsics scaled for a specific image size.

        Args:
            image_size: (width, height) of the target image

        Returns:
            Dictionary with scaled fx, fy, cx, cy
        """
        width, height = image_size
        scale_x = width / self._rgb_width
        scale_y = height / self._rgb_height

        return {
            "fx": self._fx_orig * scale_x,
            "fy": self._fy_orig * scale_y,
            "cx": self._cx_orig * scale_x,
            "cy": self._cy_orig * scale_y,
        }

    def pixel_to_3d(
        self,
        x: float,
        y: float,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Convert pixel coordinates to 3D point using camera intrinsics and depth.
        """
        if image_size is None:
            image_size = (self._rgb_width, self._rgb_height)

        img_width, img_height = image_size

        # Ensure coordinates are within bounds
        x = np.clip(x, 0, img_width - 1)
        y = np.clip(y, 0, img_height - 1)

        # Get scaled intrinsics
        intrinsics = self.get_camera_intrinsics_scaled(image_size)

        # Get depth at the specified resolution
        if image_size == (self._depth_width, self._depth_height):
            # Original resolution - direct lookup
            depth_x_int = int(x)
            depth_y_int = int(y)
            z = self._depth_original[depth_y_int, depth_x_int]
        else:
            # Different resolution - use resized depth
            depth_resized = self.get_depth_resized(image_size)
            x_int = int(x)
            y_int = int(y)
            z = depth_resized[y_int, x_int]

        # Convert to 3D using pinhole camera model
        X = (x - intrinsics["cx"]) * z / intrinsics["fx"]
        Y = (y - intrinsics["cy"]) * z / intrinsics["fy"]
        Z = z

        return np.array([X, Y, Z]), z

    def get_camera_intrinsics_cropped(
        self,
        resized_shape: Tuple[int, int],
        crop_box: Tuple[int, int, int, int],
        final_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, float]:
        """
        Get camera intrinsics for an image that has been resized, cropped, and optionally resized again.

        Args:
            resized_shape: (height, weight) of the intermediate resized image
            crop_box: (x1, y1, x2, y2) crop coordinates on the resized image
                    where (x1, y1) is top-left and (x2, y2) is bottom-right
            final_shape: Optional (height, width) if the cropped image is resized again

        Returns:
            Dictionary with fx, fy, cx, cy for the final image
        """
        x1, y1, x2, y2 = crop_box
        resized_height, resized_width = resized_shape
        crop_width = x2 - x1
        crop_height = y2 - y1

        # First get intrinsics for the resized image
        scale_x = resized_width / self._rgb_width
        scale_y = resized_height / self._rgb_height

        # Scaled focal lengths and principal point for resized image
        fx_scaled = self._fx_orig * scale_x
        fy_scaled = self._fy_orig * scale_y
        cx_scaled = self._cx_orig * scale_x
        cy_scaled = self._cy_orig * scale_y

        # Adjust principal point for the crop
        cx_cropped = cx_scaled - x1
        cy_cropped = cy_scaled - y1

        # If there's an additional resize after cropping
        if final_shape is not None:
            final_height, final_width = final_shape
            post_scale_x = final_width / crop_width
            post_scale_y = final_height / crop_height

            fx_final = fx_scaled * post_scale_x
            fy_final = fy_scaled * post_scale_y
            cx_final = cx_cropped * post_scale_x
            cy_final = cy_cropped * post_scale_y

            return {
                "fx": fx_final,
                "fy": fy_final,
                "cx": cx_final,
                "cy": cy_final,
                "width": final_width,
                "height": final_height,
            }

        return {
            "fx": fx_scaled,
            "fy": fy_scaled,
            "cx": cx_cropped,
            "cy": cy_cropped,
            "width": crop_width,
            "height": crop_height,
        }

    def calculate_distance_3d(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two 3D points.

        Args:
            p1, p2: 3D points as numpy arrays

        Returns:
            Distance in meters
        """
        return float(np.linalg.norm(p2 - p1))

    def calculate_pixel_distance_3d(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        image_size: Optional[Tuple[int, int]] = None,
        z1: Optional[float] = None,
        z2: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Calculate 3D distance between two pixel coordinates.

        Args:
            x1, y1: First pixel coordinates
            x2, y2: Second pixel coordinates
            image_size: (width, height) of the image. If None, uses original size.

        Returns:
            Dictionary with distance information and 3D coordinates
        """
        p1_3d, depth1 = self.pixel_to_3d(x1, y1, image_size)
        p2_3d, depth2 = self.pixel_to_3d(x2, y2, image_size)

        p1_3d[2] = z1 if z1 else p1_3d[2]
        p2_3d[2] = z2 if z2 else p2_3d[2]

        distance = self.calculate_distance_3d(p1_3d, p2_3d)

        return {
            "distance_m": distance,
            "distance_cm": distance * 100,
            "distance_mm": distance * 1000,
            "point1_3d": p1_3d.tolist(),
            "point2_3d": p2_3d.tolist(),
            "depth1_m": float(depth1),
            "depth2_m": float(depth2),
            "delta_x": float(p2_3d[0] - p1_3d[0]),
            "delta_y": float(p2_3d[1] - p1_3d[1]),
            "delta_z": float(p2_3d[2] - p1_3d[2]),
        }

    def get_info(self) -> Dict[str, Any]:
        """Get comprehensive information about the image."""
        depth_min, depth_max = self.depth_range

        return {
            "image_path": str(self._image_path),
            "rgb_shape": self.rgb_shape,
            "depth_shape": self.depth_shape,
            "depth_range_m": (depth_min, depth_max),
            "camera_intrinsics": self.camera_intrinsics_original,
            "disparity_params": {
                "min": self._disparity_min,
                "max": self._disparity_max,
                "resolution": self._disparity_resolution,
                "pixel_size": self._pixel_size,
            },
        }

    def __repr__(self) -> str:
        """String representation of the Heic3DImage."""
        depth_min, depth_max = self.depth_range
        return (
            f"Heic3DImage(path='{self._image_path.name}', "
            f"rgb_shape={self.rgb_shape}, "
            f"depth_range=[{depth_min:.2f}, {depth_max:.2f}]m)"
        )
