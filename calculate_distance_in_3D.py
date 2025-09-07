#!/usr/bin/env python3
"""
3D Distance Calculator for HEIC Images with Depth Data
Allows selection of two points and calculates their 3D distance.
Both RGB and depth images are resized to 448x448 for simplicity.
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import exiftool
from pillow_heif import register_heif_opener
import sys
from pathlib import Path

# Register HEIF opener
register_heif_opener()


class Point3DDistanceCalculator:
    def __init__(self, image_path, target_size=448):
        """Initialize the calculator with an HEIC image path."""
        self.image_path = Path(image_path)
        self.target_size = target_size
        self.points = []
        self.rgb_image = None
        self.depth_image = None
        self.camera_intrinsics = None

        # Load image and metadata
        self._load_image_and_depth()
        self._load_metadata()

    def _load_image_and_depth(self):
        """Load RGB image and depth data from HEIC file, resize both to target size."""
        with Image.open(self.image_path) as im:
            # RGB image - rotate 90 degrees as per the notebook
            rgb_original = im.transpose(Image.Transpose.ROTATE_90)

            # Store original size for intrinsics scaling
            self.original_rgb_h, self.original_rgb_w = np.asarray(rgb_original).shape[
                :2
            ]

            # Resize RGB to target size
            rgb_resized = rgb_original.resize(
                (self.target_size, self.target_size), Image.Resampling.LANCZOS
            )
            self.rgb_image = np.asarray(rgb_resized)

            # Get disparity image and flip it
            disparity = np.flipud(np.asarray(im.info["depth_images"][0]).T)
            self.disparity_raw = disparity

            # Store original depth size
            self.original_depth_h, self.original_depth_w = disparity.shape

            print(
                f"Original RGB image shape: {self.original_rgb_h}x{self.original_rgb_w}"
            )
            print(
                f"Original Disparity image shape: {self.original_depth_h}x{self.original_depth_w}"
            )
            print(f"Target size for both: {self.target_size}x{self.target_size}")

    def _load_metadata(self):
        """Load camera metadata using ExifTool and scale intrinsics to target size."""
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(self.image_path.as_posix())[0]

        # Extract camera intrinsics - it comes as a flat list
        intrinsics_flat = metadata["XMP:IntrinsicMatrix"]
        intrinsics_original = np.array(intrinsics_flat).reshape([3, 3]).T

        # Scale intrinsics to match our target size (448x448)
        # The intrinsics are originally for the full resolution RGB image
        scale_x = self.target_size / self.original_rgb_w
        scale_y = self.target_size / self.original_rgb_h
        print(f"Scaling intrinsics by (x: {scale_x:.4f}, y: {scale_y:.4f})")
        self.fx = intrinsics_original[0, 0] * scale_x
        self.fy = intrinsics_original[1, 1] * scale_y
        self.cx = intrinsics_original[0, 2] * scale_x
        self.cy = intrinsics_original[1, 2] * scale_y

        # Extract disparity parameters
        self.disparity_min = metadata["XMP:FloatMinValue"]
        self.disparity_max = metadata["XMP:FloatMaxValue"]
        self.disparity_resolution = metadata["XMP:IntMaxValue"]
        self.pixel_size = metadata["XMP:PixelSize"]

        # Convert disparity to depth
        disparity_range = self.disparity_max - self.disparity_min
        disparity_normalized = (
            self.disparity_raw / self.disparity_resolution * disparity_range
            + self.disparity_min
        )
        depth_original = 1 / disparity_normalized

        # Resize depth image to target size
        depth_pil = Image.fromarray(depth_original)
        depth_resized = depth_pil.resize(
            (self.target_size, self.target_size), Image.Resampling.BILINEAR
        )
        self.depth_image = np.asarray(depth_resized)

        print(
            f"\nScaled camera intrinsics (for {self.target_size}x{self.target_size}):"
        )
        print(f"  fx: {self.fx:.2f}")
        print(f"  fy: {self.fy:.2f}")
        print(f"  cx: {self.cx:.2f}")
        print(f"  cy: {self.cy:.2f}")
        print(f"\nDisparity parameters:")
        print(f"  Min: {self.disparity_min:.4f}, Max: {self.disparity_max:.4f}")
        print(f"  Resolution: {self.disparity_resolution}")
        print(f"  Pixel size: {self.pixel_size}")
        print(
            f"\nDepth range: {np.nanmin(self.depth_image):.2f} - {np.nanmax(self.depth_image):.2f} meters"
        )

    def pixel_to_3d(self, x, y):
        """Convert pixel coordinates to 3D point using camera intrinsics and depth.

        Since both RGB and depth are the same size (448x448), and intrinsics are
        pre-scaled, this is straightforward.
        """
        # Ensure coordinates are within bounds
        x = min(max(0, x), self.target_size - 1)
        y = min(max(0, y), self.target_size - 1)

        # Get integer pixel coordinates
        x_int = int(x)
        y_int = int(y)

        # Get depth value at this pixel
        z = self.depth_image[y_int, x_int]

        # Extract intrinsic parameters
        fx = self.fx
        fy = self.fy
        cx = self.cx
        cy = self.cy

        # Convert to 3D using pinhole camera model
        X = (x - cx) * z / fx
        Y = (y - cy) * z / fy
        Z = z

        return np.array([X, Y, Z]), (x_int, y_int, z)

    def calculate_distance(self, p1_3d, p2_3d):
        """Calculate Euclidean distance between two 3D points."""
        return np.linalg.norm(p2_3d - p1_3d)

    def on_click(self, event):
        """Handle mouse click events."""
        if event.inaxes and event.button == 1:  # Left click
            x, y = event.xdata, event.ydata

            if len(self.points) < 2:
                # Add point
                self.points.append((x, y))

                # Draw point on image
                self.ax.plot(x, y, "ro", markersize=10)

                # Convert to 3D and display coordinates
                p3d, (x_int, y_int, depth) = self.pixel_to_3d(x, y)
                print(f"\nPoint {len(self.points)}:")
                print(f"  Pixel coords: ({x:.1f}, {y:.1f})")
                print(f"  Integer coords: ({x_int}, {y_int})")
                print(f"  Depth: {depth:.3f} m")
                print(
                    f"  3D position: ({p3d[0]:.3f}, {p3d[1]:.3f}, {p3d[2]:.3f}) meters"
                )

                if len(self.points) == 2:
                    # Calculate and display distance
                    p1_3d, _ = self.pixel_to_3d(self.points[0][0], self.points[0][1])
                    p2_3d, _ = self.pixel_to_3d(self.points[1][0], self.points[1][1])
                    distance = self.calculate_distance(p1_3d, p2_3d)

                    # Draw line between points
                    self.ax.plot(
                        [self.points[0][0], self.points[1][0]],
                        [self.points[0][1], self.points[1][1]],
                        "g-",
                        linewidth=2,
                    )

                    # Display distance
                    mid_x = (self.points[0][0] + self.points[1][0]) / 2
                    mid_y = (self.points[0][1] + self.points[1][1]) / 2
                    self.ax.text(
                        mid_x,
                        mid_y,
                        f"{distance:.3f}m",
                        color="yellow",
                        fontsize=12,
                        fontweight="bold",
                        bbox=dict(boxstyle="round", facecolor="black", alpha=0.7),
                    )

                    # Display component distances
                    dx = p2_3d[0] - p1_3d[0]
                    dy = p2_3d[1] - p1_3d[1]
                    dz = p2_3d[2] - p1_3d[2]

                    print(f"\n{'=' * 50}")
                    print(
                        f"3D DISTANCE: {distance:.3f} meters ({distance * 100:.1f} cm)"
                    )
                    print(f"  ΔX: {dx:.3f} m")
                    print(f"  ΔY: {dy:.3f} m")
                    print(f"  ΔZ: {dz:.3f} m")
                    print(f"{'=' * 50}")
                    print(
                        "\nClick anywhere to measure again, or close the window to exit."
                    )

                elif len(self.points) == 1:
                    print("Click to select the second point...")

                self.fig.canvas.draw()

            else:
                # Reset for new measurement
                self.points = []
                self.ax.clear()
                self.ax.imshow(self.rgb_image)
                self.ax.set_title(
                    f"Click two points to measure 3D distance ({self.target_size}x{self.target_size})"
                )
                self.ax.axis("off")
                self.fig.canvas.draw()
                print("\nReset. Click to select the first point...")

    def run(self):
        """Run the interactive distance measurement tool."""
        print(f"\nFinal image sizes:")
        print(f"  RGB: {self.rgb_image.shape[:2]}")
        print(f"  Depth: {self.depth_image.shape}")

        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.imshow(self.rgb_image)
        self.ax.set_title(
            f"Click two points to measure 3D distance ({self.target_size}x{self.target_size})"
        )
        self.ax.axis("off")

        # Connect click event
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

        print("\n" + "=" * 50)
        print("3D DISTANCE MEASUREMENT TOOL")
        print("=" * 50)
        print("Instructions:")
        print("1. Click on the first point")
        print("2. Click on the second point")
        print("3. The 3D distance will be calculated and displayed")
        print("4. Click again to start a new measurement")
        print("\nClick to select the first point...")

        plt.tight_layout()
        plt.show()


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python 3d_distance_tool.py <path_to_heic_image> [target_size]")
        print("\nExample:")
        print("  python 3d_distance_tool.py data/images/P0001/IMG_0205.HEIC")
        print("  python 3d_distance_tool.py data/images/P0001/IMG_0205.HEIC 512")
        sys.exit(1)

    image_path = sys.argv[1]
    target_size = int(sys.argv[2]) if len(sys.argv) > 2 else 448

    if not Path(image_path).exists():
        print(f"Error: File '{image_path}' not found!")
        sys.exit(1)

    try:
        calculator = Point3DDistanceCalculator(image_path, target_size)
        calculator.run()
    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
