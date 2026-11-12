"""Camera calibration (pinhole model) and loading for the WILDTRACK dataset.

The WILDTRACK calibration files are OpenCV-compatible:

- intrinsic_zero/intr_<name>.xml  -> ``camera_matrix`` + ``distortion_coefficients``
- extrinsic/extr_<name>.xml       -> ``rvec`` + ``tvec`` (rotation vector + translation)

World coordinates inside these files are expressed in CENTIMETERS, with the
ground plane at ``z = 0``. The public pipeline converts to meters internally.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from xml.dom import minidom

import numpy as np


@dataclass
class CameraCalibration:
    """Pinhole calibration for a single static camera.

    Attributes
    ----------
    name: camera name (e.g. "CVLab1").
    view_id: zero-based view index (0..6).
    K: 3x3 intrinsic matrix (undistorted images -> zero distortion).
    dist: distortion coefficients (unused for the provided frames).
    rvec: rotation vector (3x1).
    tvec: translation vector (3x1, cm).
    R: rotation matrix (3x3) derived from ``rvec``.
    T: translation vector (3x1, cm).
    H: 3x3 ground-plane homography mapping world (cm) -> image pixels.
    H_inv: inverse homography mapping image pixels -> world (cm).
    """

    name: str
    view_id: int
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray = field(init=False)
    T: np.ndarray = field(init=False)
    H: np.ndarray = field(init=False)
    H_inv: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.R, _ = cv2_rodrigues(self.rvec)
        self.T = self.tvec.reshape(3, 1).astype(np.float64)
        # Ground-plane homography: for z = 0, P = K [R[:, :2] | T].
        self.H = self.K @ np.hstack([self.R[:, :2], self.T])
        self.H_inv = np.linalg.inv(self.H)


def cv2_rodrigues(rvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rodrigues transform without importing cv2 at module import time."""
    import cv2

    return cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))


def _load_opencv_xml(filename: str, element_name: str) -> np.ndarray:
    """Load a matrix element (``camera_matrix``, ``distortion_coefficients``)."""
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Calibration file not found: {filename}")
    tree = ElementTree.parse(filename)
    node = tree.find(element_name)
    if node is None:
        raise ValueError(f"Element '{element_name}' not found in {filename}")
    rows = int(node.find("rows").text)
    cols = int(node.find("cols").text)
    data = node.find("data").text
    return np.fromstring(data, dtype=np.float32, count=rows * cols, sep=" ").reshape((rows, cols))


def _load_extrinsic(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``rvec`` and ``tvec`` from an OpenCV extrinsic XML file."""
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Calibration file not found: {filename}")
    xmldoc = minidom.parse(filename)
    rvec = [
        float(v)
        for v in xmldoc.getElementsByTagName("rvec")[0].childNodes[0].nodeValue.strip().split()
    ]
    tvec = [
        float(v)
        for v in xmldoc.getElementsByTagName("tvec")[0].childNodes[0].nodeValue.strip().split()
    ]
    return np.asarray(rvec, dtype=np.float64), np.asarray(tvec, dtype=np.float64)


def load_camera_calibration(
    name: str,
    view_id: int,
    intrinsic_path: str,
    extrinsic_path: str,
) -> CameraCalibration:
    """Load a single camera's calibration from its intrinsic/extrinsic XML files."""
    K = _load_opencv_xml(intrinsic_path, "camera_matrix")
    dist = _load_opencv_xml(intrinsic_path, "distortion_coefficients")
    rvec, tvec = _load_extrinsic(extrinsic_path)
    return CameraCalibration(
        name=name,
        view_id=view_id,
        K=K.astype(np.float64),
        dist=dist.astype(np.float64),
        rvec=rvec.reshape(3, 1),
        tvec=tvec.reshape(3, 1),
    )
