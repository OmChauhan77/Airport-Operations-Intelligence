"""Constant-velocity Kalman filter for ground-plane trajectories.

State: [x, y, vx, vy] (meters, m/s). Measurement: [x, y].
"""

from __future__ import annotations

import numpy as np


class KalmanFilter:
    def __init__(
        self,
        dt: float = 0.5,
        process_noise: float = 0.05,
        measurement_noise: float = 0.3,
    ) -> None:
        self.dt = dt
        self.x = np.zeros((4, 1))  # [x, y, vx, vy]
        self.P = np.eye(4) * 10.0

        self.F = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)

        q = process_noise
        self.Q = np.eye(4, dtype=np.float64) * q
        self.R = np.eye(2, dtype=np.float64) * measurement_noise

    def init(self, x: float, y: float) -> None:
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=np.float64)

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        z = np.asarray(z, dtype=np.float64).reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0, 0]), float(self.x[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2, 0]), float(self.x[3, 0])

    def predict_position(self, dt: float) -> tuple[float, float]:
        return (
            float(self.x[0, 0] + self.x[2, 0] * dt),
            float(self.x[1, 0] + self.x[3, 0] * dt),
        )
