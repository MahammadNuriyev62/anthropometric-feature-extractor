"""RGB-D DINOv2 self-supervision and anthropometric regression."""

from .data import RGBDSSLData, ThreeViewRGBDDataset, decode_rgbd
from .model import RGBDDinoStudentTeacher, RGBDThreeViewRegressor

__all__ = [
    "RGBDSSLData",
    "RGBDDinoStudentTeacher",
    "RGBDThreeViewRegressor",
    "ThreeViewRGBDDataset",
    "decode_rgbd",
]
