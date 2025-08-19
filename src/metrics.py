import numpy as np

from .globals import ANTHROPOMETRICS_MEAN, ANTHROPOMETRICS_STD


def compute_metric(estimate: np.ndarray, ground_truth: np.ndarray) -> float:
    """Computes the Euclidean distance of the standardized feature vectors."""
    assert estimate.ndim == 1 and ground_truth.ndim == 1
    return np.linalg.norm(standardize(estimate) - standardize(ground_truth))


def standardize(anthropometrics: np.ndarray) -> np.ndarray:
    """Standardizes an anthropometric feature vector."""
    return (anthropometrics - ANTHROPOMETRICS_MEAN) / ANTHROPOMETRICS_STD
