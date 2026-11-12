"""Person detection using Ultralytics YOLO (COCO ``person`` class)."""

from __future__ import annotations

import numpy as np


class PersonDetector:
    """YOLO person detector.

    Parameters
    ----------
    model: YOLO weights (e.g. "yolov8n.pt").
    confidence: detection confidence threshold.
    imgsz: inference resolution.
    classes: list of COCO class ids to keep (default [0] = person).
    device: "auto", "cpu", or "cuda:0".
    """

    def __init__(
        self,
        model: str = "yolov8n.pt",
        confidence: float = 0.3,
        imgsz: int = 1280,
        classes: list[int] | None = None,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.confidence = confidence
        self.imgsz = imgsz
        self.classes = classes if classes is not None else [0]
        self.device = device
        if device == "auto":
            try:
                import torch

                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 5) array of [x1, y1, x2, y2, confidence] for people."""
        results = self.model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 5), dtype=np.float32)
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf]).astype(np.float32)
