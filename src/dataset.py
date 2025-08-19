import csv
from enum import Enum
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .globals import DEFAULT_ANTHROPOMETRICS_PATH, DEFAULT_FRONT_IMAGES_PATH, DEFAULT_IMAGES_ROOT

INCOMPLETE = ['P0270', 'P0272', 'P0317']
EMPTY = ['P0127']
FLIPPED = ['P0090', 'P0141', 'P0184', 'P0225', 'P0229', 'P0232', 'P0233', 'P0235', 'P0236', 'P0237', 'P0238', 'P0239',
           'P0260', 'P0263', 'P0265', 'P0272', 'P0275', 'P0277', 'P0284', 'P0285', 'P0291', 'P0297', 'P0301', 'P0307', 
           'P0312', 'P0316']
CROPPED = ['P0224']
INVALID = ['P0182']

class InputImageSet(Enum):
    FULL = 0,
    FRONTAL = 1,
    FRONT_LEFT_RIGHT = 2


class Dataset:
    """Dataset class to access items of the provided dataset.
    
    Each item contains the data of a single human subject, consisting of a tuple of subject images from various camera
    angles, as well as the subject's anthropometric measurements.
    
    The images are provided as a tuple of file paths. This provides the opportunity to access the file's metadata, 
    such as the camera intrinsics or the depth image range.
    
    Details about the individual dimensions of the anthropometrics measurements can be found in the supporting material.
    """

    num_images_per_subject = 72
    camera_angle_resolution_deg = 360. / num_images_per_subject

    def __init__(self, 
                 images_root: Path | str = DEFAULT_IMAGES_ROOT, 
                 anthropometrics_path: Path | str = DEFAULT_ANTHROPOMETRICS_PATH, 
                 front_images_path: Path | str = DEFAULT_FRONT_IMAGES_PATH,
                 image_set: InputImageSet = InputImageSet.FULL):
        images_root = Path(images_root) if isinstance(images_root, str) else images_root
        anthropometrics_path = Path(anthropometrics_path) if isinstance(anthropometrics_path, str) else anthropometrics_path
        front_images_path = Path(front_images_path) if isinstance(front_images_path, str) else front_images_path

        assert(images_root.exists() and images_root.is_dir())

        self.images_root = images_root
        self.anthropometrics = self.load_anthropometrics(anthropometrics_path)
        self.image_set = image_set

        self.subject_ids = [id for id in self.anthropometrics.keys()
                            if id not in set(INCOMPLETE).union(EMPTY, FLIPPED, CROPPED, INVALID) 
                            and (images_root / id).exists()]
        self.front_image_names = self.load_front_image_names(front_images_path)
        
    def __getitem__(self, index: int) -> Tuple[Tuple[Path], np.ndarray]:
        subject_id = self.subject_ids[index]
        
        image_dir = self.images_root / subject_id
        all_image_paths = sorted([item.absolute() for item in image_dir.iterdir() 
                                  if item.is_file() and item.suffix.lower() == '.heic'])
        assert len(all_image_paths) == self.num_images_per_subject
        
        front_direction_index = all_image_paths.index(image_dir.absolute() / \
                                                      (self.front_image_names[subject_id] + '.HEIC'))
        image_indices = self.get_image_indices(self.image_set, front_direction_index)
        image_paths = tuple([all_image_paths[i] for i in image_indices])
        
        anthropometrics = self.anthropometrics[subject_id]

        return image_paths, anthropometrics

    def __len__(self):
        return len(self.subject_ids)
    
    def get_identifier(self, index: int) -> str:
        return self.subject_ids[index]
    
    @staticmethod
    def load_anthropometrics(anthropometrics_path: Path) -> Dict[str, np.array]:
        with open(anthropometrics_path, 'rt', encoding='utf-8') as file:
            reader = csv.reader(file, delimiter=',')
            next(reader, None)  # skip the header
            anthropometrics = {row[0].strip(): np.array(list(map(float, row[1:]))) for row in reader}
        return anthropometrics

    @staticmethod
    def load_front_image_names(front_images_path: Path) -> Dict[str, str]:
        with open(front_images_path, 'rt', encoding='utf-8') as file:
            reader = csv.reader(file, delimiter=',')
            front_image_names = {subject_id: name.strip() for subject_id, name in reader}
        return front_image_names

    @staticmethod
    def get_image_indices(image_set: InputImageSet, front_direction_index: int) -> np.ndarray:
        if image_set == InputImageSet.FULL:
            return Dataset.angle_to_index(np.arange(180., -180., -Dataset.camera_angle_resolution_deg), front_direction_index)
        if image_set == InputImageSet.FRONTAL:
            return Dataset.angle_to_index(np.arange(90., -90., -Dataset.camera_angle_resolution_deg), front_direction_index)
        if image_set == InputImageSet.FRONT_LEFT_RIGHT:
            return Dataset.angle_to_index(np.array([90., 0., -90.]), front_direction_index)
        
        raise NotImplementedError

    @staticmethod
    def angle_to_index(angle_deg: np.ndarray | float, front_direction_index: int) -> np.ndarray | float:
        index = (np.round(-angle_deg / Dataset.camera_angle_resolution_deg) + front_direction_index) % Dataset.num_images_per_subject
        return index.astype(int) if isinstance(angle_deg, np.ndarray) else int(index)
