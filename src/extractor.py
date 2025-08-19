from pathlib import Path
from typing import Tuple

import numpy as np
from .anthropometrics_extractor import AnthropometricsExtractor


class Extractor(AnthropometricsExtractor):
    """Anthropometrics extractor implementation."""

    def extract(self, image_paths: Tuple[Path]) -> np.ndarray:
        raise NotImplementedError
