from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

# Register HEIF opener for HEIC support
register_heif_opener()

# Load models
ear_detector = YOLO("./outputs/ear_detection_model.pt")
ear_keypoint_detector = YOLO("./ear_keypoint_detection_model.pt")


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

    # Step 1: Detect ear bounding boxes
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

                    # Step 2: Detect keypoints on cropped ear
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
                                for i, (kx, ky) in enumerate(ear_kpts):
                                    if ear_conf[i] > conf_threshold:
                                        # Map crop coordinates to original image
                                        orig_x = int(kx + x1)
                                        orig_y = int(ky + y1)
                                        original_keypoints.append((orig_x, orig_y))

                                all_landmarks.append(
                                    {
                                        "bbox": (x1, y1, x2, y2),
                                        "keypoints": original_keypoints,
                                        "bbox_conf": conf,
                                    }
                                )

    return all_landmarks


def visualize_results(image_path, landmarks):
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

    for ear_data in landmarks:
        x1, y1, x2, y2 = ear_data["bbox"]
        keypoints = ear_data["keypoints"]

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"Ear: {ear_data['bbox_conf']:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

        # Draw keypoints
        for i, (x, y) in enumerate(keypoints):
            color = colors[i % len(colors)]
            cv2.circle(img, (x, y), 4, color, -1)
            cv2.putText(
                img, str(i + 1), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
            )

    return img


def save_image_as_jpg(img, output_path):
    """Save image as JPG regardless of input format"""
    if not output_path.lower().endswith(".jpg"):
        output_path = output_path.rsplit(".", 1)[0] + ".jpg"
    cv2.imwrite(output_path, img)
    return output_path


def process_image(image_path, output_path=None):
    print(f"Processing image: {image_path}")

    # Detect landmarks
    landmarks = detect_ear_landmarks(image_path)
    print(f"Detected {len(landmarks)} ears with landmarks")

    # Visualize results
    result_img = visualize_results(image_path, landmarks)

    # Display
    cv2.imshow("Ear Landmarks Detection", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save if output path provided
    if output_path:
        saved_path = save_image_as_jpg(result_img, output_path)
        print(f"Results saved to: {saved_path}")

    return landmarks


def process_multiple_images(image_paths, output_dir=None):
    """Process multiple HEIC/image files"""
    all_results = {}

    for i, image_path in enumerate(image_paths):
        try:
            print(f"\nProcessing {i + 1}/{len(image_paths)}: {image_path}")
            landmarks = detect_ear_landmarks(image_path)

            if landmarks:
                result_img = visualize_results(image_path, landmarks)

                # Save with auto-generated name if output_dir provided
                if output_dir:
                    import os

                    filename = os.path.basename(image_path).rsplit(".", 1)[0]
                    output_path = os.path.join(
                        output_dir, f"{filename}_ear_landmarks.jpg"
                    )
                    save_image_as_jpg(result_img, output_path)

                all_results[image_path] = landmarks
                print(f"  Found {len(landmarks)} ears")
            else:
                print(f"  No ears detected")
                all_results[image_path] = []

        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            all_results[image_path] = None

    return all_results


# Example usage
if __name__ == "__main__":
    # Process single HEIC image
    landmarks = process_image("./data/images/P0111/IMG_0797.HEIC", "result.jpg")

    # Process multiple images
    # image_list = ['photo1.HEIC', 'photo2.HEIC', 'photo3.jpg']
    # results = process_multiple_images(image_list, 'output_folder/')

    # Print landmark details
    for ear_data in landmarks:
        print(f"Ear bbox: {ear_data['bbox']}, confidence: {ear_data['bbox_conf']:.3f}")
        print(f"Landmarks: {len(ear_data['keypoints'])} points")
        for i, (x, y) in enumerate(ear_data["keypoints"]):
            print(f"  Point {i + 1}: ({x}, {y})")
