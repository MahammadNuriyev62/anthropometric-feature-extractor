from pathlib import Path
from typing import Tuple

import numpy as np
from .globals import ANTHROPOMETRICS_MEAN
from .anthropometrics_extractor import AnthropometricsExtractor


class Baseline(AnthropometricsExtractor):
    """Baseline anthropometrics extractor.
    This naive implementation always returns the mean anthropometrics across all subjects."""

    def extract(self, image_paths: Tuple[Path]) -> np.ndarray:
        return ANTHROPOMETRICS_MEAN
