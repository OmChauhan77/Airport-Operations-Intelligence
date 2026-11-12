"""Per-camera local tracking (ByteTrack with an IoU fallback).

Local IDs are camera-scoped and meaningless across cameras; the fusion + global
tracker resolve identity on the ground plane.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Observation:
    """A single person detection, tracked locally within one camera."""

    camera_id: int
    local_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    footpoint: tuple[float, float]  # image pixels (bottom-center)
    velocity: tuple[float, float] | None = None  # image px/s (optional motion signal)
    timestamp: float = 0.0
    # filled after projection (ground-plane, meters):
    x: float | None = None
    y: float | None = None
    vx: float | None = None
    vy: float | None = None


class _IoUTracker:
    """Minimal IoU-based tracker used when supervision/ByteTrack is unavailable."""

    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.next_id = 0
        self.tracks: dict[int, tuple[float, float, float, float]] = {}
        self.lost: dict[int, int] = {}

    def update(self, boxes: np.ndarray) -> np.ndarray:
        # boxes: (N, 4) xyxy
        ids = np.full(len(boxes), -1, dtype=int)
        if len(boxes) == 0:
            self._age(set())
            return ids

        matched: set[int] = set()
        track_ids = list(self.tracks.keys())
        if track_ids:
            track_boxes = np.array([self.tracks[t] for t in track_ids])
            ious = self._ious(boxes, track_boxes)
            for i in range(len(boxes)):
                if ious.shape[1] == 0:
                    break
                j = int(np.argmax(ious[i]))
                if ious[i, j] >= self.iou_threshold:
                    ids[i] = track_ids[j]
                    self.tracks[track_ids[j]] = boxes[i]
                    matched.add(track_ids[j])
                    ious[:, j] = -1

        for i in range(len(boxes)):
            if ids[i] == -1:
                ids[i] = self.next_id
                self.next_id += 1
                self.tracks[ids[i]] = boxes[i]
                matched.add(ids[i])

        self._age(matched)
        return ids

    def _age(self, matched: set[int]) -> None:
        for tid in list(self.tracks.keys()):
            if tid in matched:
                self.lost[tid] = 0
            else:
                self.lost[tid] = self.lost.get(tid, 0) + 1
                if self.lost[tid] > self.max_lost:
                    del self.tracks[tid]
                    del self.lost[tid]

    @staticmethod
    def _ious(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # a (N,4), b (M,4) -> (N,M)
        a = a[:, None, :]
        b = b[None, :, :]
        x1 = np.maximum(a[..., 0], b[..., 0])
        y1 = np.maximum(a[..., 1], b[..., 1])
        x2 = np.minimum(a[..., 2], b[..., 2])
        y2 = np.minimum(a[..., 3], b[..., 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
        area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        union = area_a + area_b - inter
        return inter / np.clip(union, 1e-9, None)


class LocalTracker:
    """Tracks people within a single camera and returns ``Observation`` objects."""

    def __init__(
        self,
        camera_id: int,
        tracker: str = "bytetrack",
        dt: float = 0.5,
        history_len: int = 8,
    ) -> None:
        self.camera_id = camera_id
        self.dt = dt
        self.history_len = history_len
        self.history: dict[int, deque] = {}  # local_id -> deque[(footpoint, ts)]

        self._sv_tracker = None
        if tracker == "bytetrack":
            try:
                import supervision as sv

                self._sv_tracker = sv.ByteTrack()
            except Exception:
                self._sv_tracker = None
        if self._sv_tracker is None:
            self._iou_tracker = _IoUTracker()
        else:
            self._iou_tracker = None

    def update(self, detections: np.ndarray, timestamp: float = 0.0) -> list[Observation]:
        """detections: (N, 5) [x1, y1, x2, y2, confidence]."""
        obs_list: list[Observation] = []
        if len(detections) == 0:
            return obs_list

        xyxy = detections[:, :4].astype(np.float64)
        conf = detections[:, 4]

        if self._sv_tracker is not None:
            ids = self._update_supervision(xyxy, conf)
        else:
            ids = self._iou_tracker.update(xyxy.copy())

        for i in range(len(detections)):
            tid = int(ids[i])
            if tid < 0:
                continue
            x1, y1, x2, y2 = xyxy[i]
            fp = ((x1 + x2) / 2.0, float(y2))
            velocity = self._update_history(tid, fp, timestamp)
            obs_list.append(
                Observation(
                    camera_id=self.camera_id,
                    local_id=tid,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(conf[i]),
                    footpoint=fp,
                    velocity=velocity,
                    timestamp=timestamp,
                )
            )
        return obs_list

    def _update_supervision(self, xyxy: np.ndarray, conf: np.ndarray) -> np.ndarray:
        import supervision as sv

        dets = sv.Detections(
            xyxy=xyxy,
            confidence=conf,
            class_id=np.zeros(len(xyxy), dtype=int),
        )
        dets = self._sv_tracker.update_with_detections(dets)
        ids = dets.tracker_id
        if ids is None:
            return -np.ones(len(xyxy), dtype=int)
        return np.asarray(ids, dtype=int)

    def _update_history(
        self, tid: int, footpoint: tuple[float, float], ts: float
    ) -> tuple[float, float] | None:
        if tid not in self.history:
            self.history[tid] = deque(maxlen=self.history_len)
        hist = self.history[tid]
        velocity = None
        if hist:
            (px, py), pts = hist[-1]
            dt = ts - pts
            if dt > 1e-6:
                velocity = ((footpoint[0] - px) / dt, (footpoint[1] - py) / dt)
        hist.append((footpoint, ts))
        return velocity
