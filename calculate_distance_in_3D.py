#!/usr/bin/env python3
"""
Refactored 3D Distance Calculator using the Heic3DImage class.
Much simpler and cleaner implementation.
"""

import matplotlib.pyplot as plt
import sys
from pathlib import Path
from src.heic_3d_image import Heic3DImage


class Point3DDistanceCalculator:
    def __init__(self, image_path, target_size=448):
        """Initialize the calculator with a HEIC image."""
        self.heic_image = Heic3DImage(image_path)
        self.target_size = target_size
        self.points = []

        # Get resized RGB image for display
        self.rgb_display = self.heic_image.get_rgb_resized((target_size, target_size))

        print(f"\nLoaded: {self.heic_image}")
        print(f"Display size: {target_size}x{target_size}")

        # Print info
        info = self.heic_image.get_info()
        depth_min, depth_max = info["depth_range_m"]
        print(f"Depth range: {depth_min:.2f} - {depth_max:.2f} meters")
        print(f"Camera intrinsics (scaled for {target_size}x{target_size}):")
        intrinsics = self.heic_image.get_camera_intrinsics_scaled(
            (target_size, target_size)
        )
        for key, val in intrinsics.items():
            print(f"  {key}: {val:.2f}")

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
                p3d, depth = self.heic_image.pixel_to_3d(
                    x, y, image_size=(self.target_size, self.target_size)
                )

                print(f"\nPoint {len(self.points)}:")
                print(f"  Pixel coords: ({x:.1f}, {y:.1f})")
                print(f"  Depth: {depth:.3f} m")
                print(
                    f"  3D position: ({p3d[0]:.3f}, {p3d[1]:.3f}, {p3d[2]:.3f}) meters"
                )

                if len(self.points) == 2:
                    # Calculate and display distance using the convenient method
                    result = self.heic_image.calculate_pixel_distance_3d(
                        self.points[0][0],
                        self.points[0][1],
                        self.points[1][0],
                        self.points[1][1],
                        image_size=(self.target_size, self.target_size),
                    )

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
                        f"{result['distance_m']:.3f}m",
                        color="yellow",
                        fontsize=12,
                        fontweight="bold",
                        bbox=dict(boxstyle="round", facecolor="black", alpha=0.7),
                    )

                    print(f"\n{'=' * 50}")
                    print(
                        f"3D DISTANCE: {result['distance_m']:.3f} meters ({result['distance_cm']:.1f} cm)"
                    )
                    print(f"  ΔX: {result['delta_x']:.3f} m")
                    print(f"  ΔY: {result['delta_y']:.3f} m")
                    print(f"  ΔZ: {result['delta_z']:.3f} m")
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
                self.ax.imshow(self.rgb_display)
                self.ax.set_title(
                    f"Click two points to measure 3D distance ({self.target_size}x{self.target_size})"
                )
                self.ax.axis("off")
                self.fig.canvas.draw()
                print("\nReset. Click to select the first point...")

    def run(self):
        """Run the interactive distance measurement tool."""
        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.imshow(self.rgb_display)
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
