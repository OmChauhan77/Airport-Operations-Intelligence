"""WILDTRACK Seven-Camera HD Dataset loader.

Downloads / expected layout::

    <root>/
      Image_subsets/          C1/ ... C7/  each with 00000000.png, 00000005.png, ...
      calibrations/
        intrinsic_zero/       intr_CVLab1.xml ... intr_IDIAP3.xml
        extrinsic/            extr_CVLab1.xml ... extr_IDIAP3.xml
      annotations_positions/  00000000.json, 00000005.json, ...

Annotations are provided for 400 synchronized frames (every 5th stored frame at
2 fps). Each annotation lists a ``personID``, a ``positionID`` (index into a
480x1440 ground-plane grid, 2.5 cm spacing, origin at -3.0,-9.0 m), and per-view
bounding boxes. We only use ``positionID`` for ground-truth evaluation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from geometry.calibration import CameraCalibration, load_camera_calibration

# view_id (0..6) -> camera name; frames live in Image_subsets/C{view_id+1}.
CAMERA_NAMES = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]

# Ground-plane grid used to encode ``positionID`` -> world position.
GRID_W = 480  # X cells
GRID_H = 1440  # Y cells
GRID_ORIGIN_M = (-3.0, -9.0)
GRID_STEP_M = 0.025

# Valid annotated ground-plane region in meters: (xmin, xmax, ymin, ymax).
GROUND_BOUNDS = (
    GRID_ORIGIN_M[0],
    GRID_ORIGIN_M[0] + GRID_STEP_M * GRID_W,
    GRID_ORIGIN_M[1],
    GRID_ORIGIN_M[1] + GRID_STEP_M * GRID_H,
)


@dataclass
class GroundTruth:
    person_id: int
    x: float
    y: float
    views: list  # raw per-view bbox dicts (optional)


def position_id_to_world(position_id: int) -> tuple[float, float]:
    """Map a WILDTRACK ``positionID`` to ground-plane coordinates in meters."""
    gx = position_id % GRID_W
    gy = position_id // GRID_W
    return GRID_ORIGIN_M[0] + GRID_STEP_M * gx, GRID_ORIGIN_M[1] + GRID_STEP_M * gy


class WildtrackDataset:
    """Reads frames, calibration and ground-truth from a WILDTRACK root folder."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.frame_dir = os.path.join(root, "Image_subsets")
        self.calib_root = os.path.join(root, "calibrations")
        self.annotation_dir = os.path.join(root, "annotations_positions")

        if not os.path.isdir(self.frame_dir):
            raise FileNotFoundError(
                f"Image_subsets/ not found under {root}. Did you download and extract "
                "the WILDTRACK dataset?"
            )

        self.calibrations = self._load_calibrations()
        self.frame_indices = self._list_frame_indices()

    # ------------------------------------------------------------------ #
    # Calibration
    # ------------------------------------------------------------------ #
    def _load_calibrations(self) -> list[CameraCalibration]:
        calibs = []
        for view_id, name in enumerate(CAMERA_NAMES):
            intrinsic = os.path.join(self.calib_root, "intrinsic_zero", f"intr_{name}.xml")
            extrinsic = os.path.join(self.calib_root, "extrinsic", f"extr_{name}.xml")
            calibs.append(load_camera_calibration(name, view_id, intrinsic, extrinsic))
        return calibs

    def get_calibration(self, view_id: int) -> CameraCalibration:
        return self.calibrations[view_id]

    # ------------------------------------------------------------------ #
    # Frames
    # ------------------------------------------------------------------ #
    def _list_frame_indices(self) -> list[int]:
        if not os.path.isdir(self.annotation_dir):
            return self._list_frame_indices_from_images()
        indices = []
        for fname in os.listdir(self.annotation_dir):
            if fname.endswith(".json"):
                try:
                    indices.append(int(fname.split(".")[0]))
                except ValueError:
                    continue
        return sorted(indices)

    def _list_frame_indices_from_images(self) -> list[int]:
        cam0 = os.path.join(self.frame_dir, "C1")
        if not os.path.isdir(cam0):
            raise FileNotFoundError(f"No C1/ folder under {self.frame_dir}")
        indices = []
        for fname in os.listdir(cam0):
            if fname.endswith(".png"):
                try:
                    indices.append(int(fname.split(".")[0]))
                except ValueError:
                    continue
        return sorted(indices)

    def __len__(self) -> int:
        return len(self.frame_indices)

    def frame_path(self, index: int, view_id: int) -> str:
        return os.path.join(self.frame_dir, f"C{view_id + 1}", f"{index:08d}.png")

    def load_frame(self, index: int, view_id: int) -> Optional[np.ndarray]:
        import cv2

        path = self.frame_path(index, view_id)
        if not os.path.isfile(path):
            return None
        return cv2.imread(path)

    def load_frame_batch(self, index: int) -> dict[int, np.ndarray]:
        """Return {view_id: BGR image} for all cameras that have this frame."""
        batch = {}
        for view_id in range(len(CAMERA_NAMES)):
            frame = self.load_frame(index, view_id)
            if frame is not None:
                batch[view_id] = frame
        return batch

    # ------------------------------------------------------------------ #
    # Ground truth
    # ------------------------------------------------------------------ #
    def load_ground_truth(self, index: int) -> list[GroundTruth]:
        path = os.path.join(self.annotation_dir, f"{index:08d}.json")
        if not os.path.isfile(path):
            return []
        with open(path, "r") as f:
            data = json.load(f)
        gt = []
        for annot in data:
            person_id = int(annot["personID"])
            x, y = position_id_to_world(int(annot["positionID"]))
            gt.append(GroundTruth(person_id=person_id, x=x, y=y, views=annot.get("views", [])))
        return gt
