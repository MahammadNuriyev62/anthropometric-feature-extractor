import os
import shutil
import re

def extract_first_and_last_images(base_folder="images", output_left="left_images", output_right="right_images"):
    """
    Extracts the image with the lowest and highest number from each subfolder
    within the base_folder and places them into separate output folders.
    """

    # Create output directories if they don't exist
    os.makedirs(output_left, exist_ok=True)
    os.makedirs(output_right, exist_ok=True)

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

            if not heic_images:
                print(f"No HEIC images found in {subfolder_path}")
                continue

            # Sort images by their extracted number
            heic_images.sort()

            # The first element after sorting will be the image with the lowest number
            first_image_number, first_image_name = heic_images[0]
            shutil.copy(
                os.path.join(subfolder_path, first_image_name),
                os.path.join(output_left, f"{folder_name}_{first_image_name}")
            )
            print(f"Copied lowest numbered image '{first_image_name}' from '{folder_name}' to '{output_left}'")

            # The last element after sorting will be the image with the highest number
            last_image_number, last_image_name = heic_images[-1]
            shutil.copy(
                os.path.join(subfolder_path, last_image_name),
                os.path.join(output_right, f"{folder_name}_{last_image_name}")
            )
            print(f"Copied highest numbered image '{last_image_name}' from '{folder_name}' to '{output_right}'")

# Example usage:
# Make sure your "images" folder is in the same directory as this script,
# or provide the full path to your "images" folder.
extract_first_and_last_images()