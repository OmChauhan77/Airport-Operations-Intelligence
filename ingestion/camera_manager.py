"""Camera ingestion and synchronization.

The WILDTRACK dataset is already synchronized (frames share a common index and a
~50 ms hardware sync). We therefore replace the RTSP / frame-buffer approach of a
live deployment with a simple offline ``CameraManager`` that yields synchronized
frame batches from disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from wildtrack.dataset import CAMERA_NAMES, WildtrackDataset


@dataclass
class FrameBatch:
    """A synchronized set of frames across cameras."""

    frame_index: int
    timestamp: float  # seconds
    frames: dict[int, np.ndarray] = field(default_factory=dict)  # view_id -> BGR image

    @property
    def camera_ids(self) -> list[int]:
        return sorted(self.frames.keys())


class CameraManager:
    """Yields synchronized ``FrameBatch`` objects from the dataset.

    Parameters
    ----------
    dataset: WildtrackDataset
    start: first frame index offset (default 0)
    stop: last frame offset (exclusive); None means all frames
    step: process every N-th annotated frame
    dt: seconds between annotated frames (for timestamps)
    """

    def __init__(
        self,
        dataset: WildtrackDataset,
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        dt: float = 0.5,
    ) -> None:
        self.dataset = dataset
        self.start = start
        self.stop = stop if stop is not None else len(dataset)
        self.step = step
        self.dt = dt

    def iter_batches(self) -> Iterator[FrameBatch]:
        indices = self.dataset.frame_indices[self.start : self.stop : self.step]
        for t, index in enumerate(indices):
            frames = self.dataset.load_frame_batch(index)
            if not frames:
                continue  # a camera may be missing; skip only if all missing
            yield FrameBatch(
                frame_index=index,
                timestamp=t * self.dt,
                frames=frames,
            )

    @property
    def camera_names(self) -> list[str]:
        return CAMERA_NAMES
