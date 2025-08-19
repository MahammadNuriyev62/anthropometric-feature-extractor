from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple

import numpy as np


class AnthropometricsExtractor(ABC):
    """Baseclass for all anthropometric feature extractors."""

    @abstractmethod
    def extract(self, image_paths: Tuple[Path]) -> np.ndarray:
        raise NotImplementedError
