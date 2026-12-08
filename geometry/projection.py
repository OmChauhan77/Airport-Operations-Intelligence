"""Ground-plane projection helpers.

The pipeline represents ground positions in METERS. The calibration math in
``calibration.py`` uses CENTIMETERS (matching the WILDTRACK extrinsic files), so
all conversion happens here.
"""

from __future__ import annotations

import numpy as np

from .calibration import CameraCalibration

CM_PER_M = 100.0


def footpoint(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Bottom-center of a bounding box (best ground-position proxy)."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


def image_to_ground(calib: CameraCalibration, u: float, v: float) -> tuple[float, float] | None:
    """Back-project an image pixel onto the ground plane (z=0), returning meters.

    Uses the exact ray-plane intersection (equivalent to applying ``H_inv``).
    Returns ``None`` when the pixel is at/above the horizon (the viewing ray is
    parallel to, or points away from, the ground plane), where the back-projection
    is undefined/unstable.
    """
    p = np.array([u, v, 1.0], dtype=np.float64)
    C = (-calib.R.T @ calib.T).ravel()  # camera center in world (cm)
    direction = calib.R.T @ np.linalg.inv(calib.K) @ p
    if direction[2] >= 0.0:
        return None
    lam = -C[2] / direction[2]
    world_cm = C + lam * direction
    return float(world_cm[0] / CM_PER_M), float(world_cm[1] / CM_PER_M)


def ground_to_image(calib: CameraCalibration, x_m: float, y_m: float) -> tuple[float, float]:
    """Project a ground point (meters) into image pixels."""
    import cv2

    point = np.array([[[x_m * CM_PER_M, y_m * CM_PER_M, 0.0]]], dtype=np.float64)
    img_pts, _ = cv2.projectPoints(point, calib.rvec, calib.tvec, calib.K, calib.dist)
    return float(img_pts[0][0][0]), float(img_pts[0][0][1])


def image_to_ground_homography(calib: CameraCalibration, u: float, v: float) -> tuple[float, float]:
    """Back-project using the explicit ground-plane homography (meters)."""
    p = calib.H_inv @ np.array([u, v, 1.0], dtype=np.float64)
    return p[0] / p[2] / CM_PER_M, p[1] / p[2] / CM_PER_M


def world_cm(x_m: float, y_m: float) -> np.ndarray:
    """Meters -> centimeters homogeneous ground point [x, y, 1]."""
    return np.array([x_m * CM_PER_M, y_m * CM_PER_M, 1.0], dtype=np.float64)


def camera_position(calib: CameraCalibration) -> tuple[float, float]:
    """Ground-plane (x, y) of the camera center, in meters."""
    C = (-calib.R.T @ calib.T).ravel()
    return float(C[0] / CM_PER_M), float(C[1] / CM_PER_M)


def camera_fov(
    calib: CameraCalibration,
    img_w: int,
    img_h: int,
    bounds: tuple[float, float, float, float],
    margin: float = 1.0,
    step: int = 80,
) -> list[list[float]]:
    """Approximate the ground-plane region a camera sees (its field of view).

    Samples the image on a grid, back-projects each point onto the ground plane,
    keeps those inside the monitored area (``bounds`` + ``margin``), and returns
    their convex hull as a polygon ``[[x, y], ...]`` in meters. Used to visualise
    coverage / blind spots.
    """
    import cv2

    xmin, xmax, ymin, ymax = bounds
    pts = []
    for u in range(0, img_w + 1, step):
        for v in range(0, img_h + 1, step):
            g = image_to_ground(calib, float(u), float(v))
            if g is None:
                continue
            x, y = g
            if not (xmin - margin <= x <= xmax + margin and ymin - margin <= y <= ymax + margin):
                continue
            pts.append([x, y])
    if len(pts) < 3:
        return []
    hull = cv2.convexHull(np.array(pts, dtype=np.float32))
    return [[float(p[0]), float(p[1])] for p in hull[:, 0, :]]
