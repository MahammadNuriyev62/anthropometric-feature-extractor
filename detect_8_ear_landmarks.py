from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
import exiftool
from src.dataset import Dataset, InputImageSet
import json

dataset = Dataset(
    images_root="./data/images",
    anthropometrics_path="./data/anthropometrics.csv",
    front_images_path="./data/images/front_images.csv",
    image_set=InputImageSet.FRONT_LEFT_RIGHT,
)

# Register HEIF opener for HEIC support
register_heif_opener()

# Check if MPS is available and set device
if torch.backends.mps.is_available():
    print("MPS is available! Using GPU acceleration.")
    device = "mps"
elif torch.cuda.is_available():
    print("CUDA is available! Using GPU acceleration.")
    device = "cuda"
else:
    print("No GPU acceleration available, using CPU.")
    device = "cpu"

# Load models with GPU acceleration
ear_detector = YOLO("./outputs/ear_detection_model.pt").to(
    device
)  # TODO: make sure to use the best models
ear_keypoint_detector = YOLO("./outputs/ear_keypoint_detection_model.pt").to(
    device
)  # TODO: make sure to use the best models


class Ear3DAnalyzer:
    """Class to handle 3D distance calculations for ear landmarks"""

    def __init__(self, image_path):
        self.image_path = Path(image_path)
        self.depth_image = None
        self.disparity_raw = None
        self.camera_intrinsics = None
        self.original_rgb_h = None
        self.original_rgb_w = None
        self._load_depth_and_metadata()

    def _load_depth_and_metadata(self):
        """Load depth data and camera metadata from HEIC file"""
        with Image.open(self.image_path) as im:
            # Get RGB dimensions (after rotation)
            rgb_rotated = im.transpose(Image.Transpose.ROTATE_90)
            self.original_rgb_h, self.original_rgb_w = np.asarray(rgb_rotated).shape[:2]

            # Get disparity image and flip it
            self.disparity_raw = np.flipud(np.asarray(im.info["depth_images"][0]).T)

        # Load camera metadata using ExifTool
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(self.image_path.as_posix())[0]

        # Extract camera intrinsics
        intrinsics_flat = metadata["XMP:IntrinsicMatrix"]
        intrinsics_original = np.array(intrinsics_flat).reshape([3, 3]).T

        # Store original intrinsics (we'll scale them as needed)
        self.fx_orig = intrinsics_original[0, 0]
        self.fy_orig = intrinsics_original[1, 1]
        self.cx_orig = intrinsics_original[0, 2]
        self.cy_orig = intrinsics_original[1, 2]

        # Extract disparity parameters
        self.disparity_min = metadata["XMP:FloatMinValue"]
        self.disparity_max = metadata["XMP:FloatMaxValue"]
        self.disparity_resolution = metadata["XMP:IntMaxValue"]

        # Convert disparity to depth
        disparity_range = self.disparity_max - self.disparity_min
        disparity_normalized = (
            self.disparity_raw / self.disparity_resolution * disparity_range
            + self.disparity_min
        )
        self.depth_original = 1 / disparity_normalized

        print(f"Loaded depth data with shape: {self.depth_original.shape}")
        print(
            f"Depth range: {np.nanmin(self.depth_original):.2f} - {np.nanmax(self.depth_original):.2f} meters"
        )

    def pixel_to_3d(self, x, y, image_size):
        """Convert pixel coordinates to 3D point using camera intrinsics and depth.

        Args:
            x, y: Pixel coordinates in the current image
            image_size: Tuple of (height, width) of the current image
        """
        img_h, img_w = image_size

        # Scale intrinsics to match current image size
        scale_x = img_w / self.original_rgb_w
        scale_y = img_h / self.original_rgb_h

        fx = self.fx_orig * scale_x
        fy = self.fy_orig * scale_y
        cx = self.cx_orig * scale_x
        cy = self.cy_orig * scale_y

        # Map pixel coordinates to depth image coordinates
        # Depth image might have different dimensions
        depth_h, depth_w = self.depth_original.shape
        depth_x = int(x * depth_w / img_w)
        depth_y = int(y * depth_h / img_h)

        # Ensure coordinates are within bounds
        depth_x = min(max(0, depth_x), depth_w - 1)
        depth_y = min(max(0, depth_y), depth_h - 1)

        # Get depth value
        z = self.depth_original[depth_y, depth_x]

        # Convert to 3D using pinhole camera model
        X = (x - cx) * z / fx
        Y = (y - cy) * z / fy
        Z = z

        return np.array([X, Y, Z])

    def calculate_distance_3d(self, p1, p2):
        """Calculate Euclidean distance between two 3D points"""
        return np.linalg.norm(p2 - p1)


def load_image(image_path):
    """Load image from various formats including HEIC"""
    # Use PIL to load HEIC and other formats
    pil_image = Image.open(image_path)

    # Convert to RGB if needed
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Convert PIL to OpenCV format (BGR)
    img_array = pil_image.transpose(Image.Transpose.ROTATE_90)
    img = cv2.cvtColor(np.array(img_array), cv2.COLOR_RGB2BGR)

    return img


def detect_ear_landmarks(image_path, conf_threshold=0.5):
    # Load image (supports HEIC)
    img = load_image(image_path)
    img_height, img_width = img.shape[:2]

    # Step 1: Detect ear bounding boxes (model already on device)
    ear_results = ear_detector(img)

    all_landmarks = []

    for result in ear_results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                conf = box.conf.item()
                if conf > conf_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()

                    # Crop ear region
                    ear_crop = img[y1:y2, x1:x2]

                    # Step 2: Detect keypoints on cropped ear (model already on device)
                    keypoint_results = ear_keypoint_detector(ear_crop)

                    for kp_result in keypoint_results:
                        if kp_result.keypoints is not None:
                            # Get keypoints (8 landmarks)
                            keypoints = (
                                kp_result.keypoints.xy.cpu().numpy()
                            )  # [num_ears, 8, 2]
                            kp_conf = (
                                kp_result.keypoints.conf.cpu().numpy()
                            )  # confidence scores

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

    return all_landmarks, (img_height, img_width)


def calculate_3d_distances(image_path, landmarks, image_size):
    """Calculate 3D distances between specified landmark pairs"""

    # Initialize 3D analyzer
    analyzer = Ear3DAnalyzer(image_path)

    # Define landmark pairs to measure (using indices 0-7 for A-H)
    landmark_pairs = [
        ("C-B", 2, 1),  # C-B
        ("A-D", 0, 3),  # A-D
        ("C-F", 2, 5),  # C-F
        ("G-H", 6, 7),  # G-H
        ("A-E", 0, 4),  # A-E
    ]

    all_distances = []

    for ear_idx, ear_data in enumerate(landmarks):
        keypoints = ear_data["keypoints"]

        # Check if we have all 8 landmarks
        if len(keypoints) < 8:
            print(f"Ear {ear_idx + 1}: Insufficient landmarks ({len(keypoints)}/8)")
            all_distances.append({"ear_index": ear_idx, "distances": None})
            continue

        distances = {}

        for pair_name, idx1, idx2 in landmark_pairs:
            # Get 2D coordinates
            x1, y1 = keypoints[idx1]
            x2, y2 = keypoints[idx2]

            # Convert to 3D
            p1_3d = analyzer.pixel_to_3d(x1, y1, image_size)
            p2_3d = analyzer.pixel_to_3d(x2, y2, image_size)

            # Calculate distance
            distance = analyzer.calculate_distance_3d(p1_3d, p2_3d)
            distances[pair_name] = {
                "distance_m": distance,
                "distance_cm": distance * 100,
                "point1_3d": p1_3d.tolist(),
                "point2_3d": p2_3d.tolist(),
            }

        all_distances.append({"ear_index": ear_idx, "distances": distances})

    return all_distances


def visualize_results_with_distances(image_path, landmarks, distances_3d):
    img = load_image(image_path)

    # Colors for different landmarks
    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 128),
        (255, 165, 0),
    ]

    # Define landmark pairs for drawing lines
    landmark_pairs = [
        ("C-B", 2, 1, (255, 255, 0)),  # Yellow
        ("A-D", 0, 3, (0, 255, 255)),  # Cyan
        ("C-F", 2, 5, (255, 0, 255)),  # Magenta
        ("G-H", 6, 7, (0, 255, 0)),  # Green
        ("A-E", 0, 4, (255, 165, 0)),  # Orange
    ]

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

        labels = ["A", "B", "C", "D", "E", "F", "G", "H"]

        # Draw keypoints
        for i, (x, y) in enumerate(keypoints):
            color = colors[i % len(colors)]
            cv2.circle(img, (x, y), 8, color, -1)
            cv2.putText(
                img, labels[i], (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 3
            )

        # Draw lines between measured pairs and display distances
        if dist_data["distances"] and len(keypoints) >= 8:
            for pair_name, idx1, idx2, line_color in landmark_pairs:
                p1 = keypoints[idx1]
                p2 = keypoints[idx2]

                # Draw line
                cv2.line(img, p1, p2, line_color, 2)

                # Calculate midpoint for text placement
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2

                # Get distance value
                if pair_name in dist_data["distances"]:
                    distance_cm = dist_data["distances"][pair_name]["distance_cm"]

                    # Draw distance text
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


def save_image_as_jpg(img, output_path):
    """Save image as JPG regardless of input format"""
    if not output_path.lower().endswith(".jpg"):
        output_path = output_path.rsplit(".", 1)[0] + ".jpg"
    cv2.imwrite(output_path, img)
    return output_path


def process_image_with_3d(image_path, output_path=None, visualize=False):
    """Process image with 3D distance calculations"""
    print(f"Processing image: {image_path}")
    print(f"Using device: {device}")

    # Detect landmarks
    landmarks, image_size = detect_ear_landmarks(image_path)
    print(f"Detected {len(landmarks)} ears with landmarks")

    # Calculate 3D distances if HEIC file with depth data
    distances_3d = None
    if Path(image_path).suffix.lower() in [".heic", ".heif"]:
        try:
            print("\nCalculating 3D distances...")
            distances_3d = calculate_3d_distances(image_path, landmarks, image_size)

            # Print distance results
            for dist_data in distances_3d:
                ear_idx = dist_data["ear_index"]
                distances = dist_data["distances"]

                if distances:
                    print(f"\nEar {ear_idx + 1} - 3D Distances:")
                    for pair_name, dist_info in distances.items():
                        print(
                            f"  {pair_name}: {dist_info['distance_cm']:.1f} cm ({dist_info['distance_m']:.3f} m)"
                        )

        except Exception as e:
            print(f"Could not calculate 3D distances: {e}")
            distances_3d = [
                {"ear_index": i, "distances": None} for i in range(len(landmarks))
            ]
    else:
        print("Note: 3D distance calculation requires HEIC files with depth data")
        distances_3d = [
            {"ear_index": i, "distances": None} for i in range(len(landmarks))
        ]

    # Visualize results with distances
    if not visualize:
        return landmarks, distances_3d

    result_img = visualize_results_with_distances(image_path, landmarks, distances_3d)

    # Display
    cv2.imshow("Ear Landmarks Detection with 3D Distances", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save if output path provided
    if output_path:
        saved_path = save_image_as_jpg(result_img, output_path)
        print(f"Results saved to: {saved_path}")

    return landmarks, distances_3d


# Example usage
if __name__ == "__main__":
    # Process single HEIC image with 3D distance calculation
    for image_paths, anthropometrics in dataset:
        image_path = image_paths[0]
        subject = image_path.parent.name

        anthropometrics = anthropometrics[6:]
        landmarks, distances_3d = process_image_with_3d(
            image_paths[0], "result_with_3d_distances.jpg"
        )

        anthropometrics_estimated = [
            float(item["distance_m"]) for item in distances_3d[0]["distances"].values()
        ]

        # TODO: calculate for right ear to by flipping rgb and depth images horizontally

        with open("results.jsonl", "a") as f:
            json_record = {
                "subject": subject,
                "p1 right": anthropometrics_estimated[0],
                "p2 right": anthropometrics_estimated[1],
                "p3 right": anthropometrics_estimated[2],
                "p4 right": anthropometrics_estimated[3],
                "p5 right": anthropometrics_estimated[4],
            }
            f.write(json.dumps(json_record) + "\n")
