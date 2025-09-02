import os
import shutil
import re

def extract_nth_image(base_folder="images", output_folder="25_degrees_rotation", image_order=0):
    """
    Extracts the 10th image from each subfolder within the base_folder
    and places them into a specified output folder.
    """

    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Regex to extract the number from the image name
    # It looks for "IMG_" followed by one or more digits
    img_number_pattern = re.compile(r"IMG_(\d+)\.HEIC")

    # Iterate through each subfolder in the base_folder
    for folder_name in os.listdir(base_folder):
        subfolder_path = os.path.join(base_folder, folder_name)

        if os.path.isdir(subfolder_path):
            heic_images = []
            for img_name in os.listdir(subfolder_path):
                if img_name.lower().endswith(".heic"):
                    match = img_number_pattern.match(img_name)
                    if match:
                        img_number = int(match.group(1))
                        heic_images.append((img_number, img_name))

            if len(heic_images) < 10:
                print(f"Less than 10 HEIC images found in {subfolder_path}. Skipping.")
                continue

            # Sort images by their extracted number to ensure consistent ordering
            heic_images.sort()

            # The 10th image (index 9 because lists are 0-indexed)
            tenth_image_number, tenth_image_name = heic_images[image_order]
            shutil.copy(
                os.path.join(subfolder_path, tenth_image_name),
                os.path.join(output_folder, f"{folder_name}_{tenth_image_name}")
            )
            print(f"Copied 10th numbered image '{tenth_image_name}' from '{folder_name}' to '{output_folder}'")

# Example usage:
# Make sure your "images" folder is in the same directory as this script,
# or provide the full path to your "images" folder.
# TODO - pass dict with folder names and image order as arguments and create all folders at once

# dict with folder name as key and image order as value
folders_to_extract = {
    "right_images": 0,
    "25_degrees_rotation": 4,
    "50_degrees_rotation": 9,
    "left_images": 71,
}

for folder, order in folders_to_extract.items():
    extract_nth_image(output_folder=folder, image_order=order)
