"""End-to-end offline pipeline: ingestion -> detection -> local tracking ->
projection -> fusion -> global tracking (-> evaluation / visualization)."""

from __future__ import annotations

import os
from typing import Optional

from detection.person_detector import PersonDetector
from geometry.projection import camera_fov, camera_position, image_to_ground
from ingestion.camera_manager import CameraManager
from tracking.fusion import FusedObservation, fuse_observations
from tracking.global_tracker import GlobalTracker
from tracking.local_tracker import LocalTracker, Observation
from wildtrack.dataset import CAMERA_NAMES, GROUND_BOUNDS, WildtrackDataset

WILDTRACK_IMG_SIZE = (1920, 1080)


class TrackingPipeline:
    def __init__(self, config: dict) -> None:
        self.config = config

        dataset_cfg = config["dataset"]
        self.dataset = WildtrackDataset(dataset_cfg["root"])
        self.dt = float(dataset_cfg.get("dt", 0.5))

        self.camera_manager = CameraManager(self.dataset, dt=self.dt)

        det_cfg = config["detection"]
        self.detector = PersonDetector(
            model=det_cfg.get("model", "yolov8n.pt"),
            confidence=float(det_cfg.get("confidence", 0.3)),
            imgsz=int(det_cfg.get("imgsz", 1280)),
            classes=list(det_cfg.get("classes", [0])),
            device=det_cfg.get("device", "auto"),
        )

        local_cfg = config["local_tracking"]
        self.local_trackers: dict[int, LocalTracker] = {
            view_id: LocalTracker(
                camera_id=view_id,
                tracker=local_cfg.get("tracker", "bytetrack"),
                dt=self.dt,
            )
            for view_id in range(len(CAMERA_NAMES))
        }

        fusion_cfg = config["fusion"]
        self.fusion_gate = float(fusion_cfg.get("gate", 0.5))
        self.use_velocity = bool(fusion_cfg.get("use_velocity", True))
        self.velocity_gate = float(fusion_cfg.get("velocity_gate", 1.5))
        self.ground_margin = float(fusion_cfg.get("ground_margin", 1.0))
        self.min_views = int(fusion_cfg.get("min_views", 1))

        gt_cfg = config["global_tracking"]
        self.global_tracker = GlobalTracker(
            dt=self.dt,
            association_gate=float(gt_cfg.get("association_gate", 1.0)),
            lost_timeout=float(gt_cfg.get("lost_timeout", 1.5)),
            min_hits=int(gt_cfg.get("min_hits", 2)),
            process_noise=float(gt_cfg.get("process_noise", 0.05)),
            measurement_noise=float(gt_cfg.get("measurement_noise", 0.3)),
        )

        # Ground-plane velocity estimation per (camera_id, local_id).
        self._last_ground: dict[tuple[int, int], tuple[float, float, float]] = {}

        # Cameras disabled at runtime (excluded from tracking).
        self.disabled_cameras: set[int] = set()

    # ------------------------------------------------------------------ #
    def set_camera_enabled(self, cam_id: int, enabled: bool) -> bool:
        """Enable/disable a camera at runtime; returns the new enabled state."""
        if enabled:
            self.disabled_cameras.discard(cam_id)
        else:
            self.disabled_cameras.add(cam_id)
        return enabled

    def toggle_camera(self, cam_id: int) -> bool:
        enabled = cam_id in self.disabled_cameras
        return self.set_camera_enabled(cam_id, enabled)

    def camera_metadata(self, img_w: int = WILDTRACK_IMG_SIZE[0], img_h: int = WILDTRACK_IMG_SIZE[1]) -> list[dict]:
        """Static per-camera metadata: name, ground position, and field of view."""
        meta = []
        for cam_id in range(len(CAMERA_NAMES)):
            calib = self.dataset.get_calibration(cam_id)
            pos = camera_position(calib)
            fov = camera_fov(calib, img_w, img_h, GROUND_BOUNDS, self.ground_margin)
            meta.append(
                {
                    "id": cam_id,
                    "name": CAMERA_NAMES[cam_id],
                    "position": [round(pos[0], 3), round(pos[1], 3)],
                    "fov": fov,
                    "enabled": cam_id not in self.disabled_cameras,
                }
            )
        return meta

    # ------------------------------------------------------------------ #
    def process_frame(
        self,
        frames: dict[int, object],
        timestamp: float,
    ) -> tuple[list[Observation], list[FusedObservation], list]:
        """Detect/track/fuse/global-update for one synchronized frame set."""
        observations: list[Observation] = []
        xmin, xmax, ymin, ymax = GROUND_BOUNDS
        for cam_id, frame in frames.items():
            if cam_id in self.disabled_cameras:
                continue
            dets = self.detector.detect(frame)
            for obs in self.local_trackers[cam_id].update(dets, timestamp):
                u, v = obs.footpoint
                ground = image_to_ground(self.dataset.get_calibration(cam_id), u, v)
                if ground is None:
                    continue  # at/above horizon -> projection undefined
                obs.x, obs.y = ground
                if not (
                    xmin - self.ground_margin <= obs.x <= xmax + self.ground_margin
                    and ymin - self.ground_margin <= obs.y <= ymax + self.ground_margin
                ):
                    continue  # outside the annotated ground plane

                key = (cam_id, obs.local_id)
                if key in self._last_ground:
                    lx, ly, lts = self._last_ground[key]
                    dt = timestamp - lts
                    if dt > 1e-6:
                        obs.vx = (obs.x - lx) / dt
                        obs.vy = (obs.y - ly) / dt
                self._last_ground[key] = (obs.x, obs.y, timestamp)

                observations.append(obs)

        fused = fuse_observations(
            observations,
            gate=self.fusion_gate,
            use_velocity=self.use_velocity,
            velocity_gate=self.velocity_gate,
        )
        if self.min_views > 1:
            fused = [f for f in fused if f.num_views >= self.min_views]
        active = self.global_tracker.update(fused, timestamp)
        records = self.global_tracker.to_records()
        return observations, fused, records

    # ------------------------------------------------------------------ #
    def run(
        self,
        max_frames: Optional[int] = None,
        visualize: bool = False,
        vis_dir: Optional[str] = None,
        evaluate: bool = True,
    ) -> dict:
        """Process all frames, optionally visualize and evaluate vs ground truth."""
        from evaluation.metrics import evaluate as eval_metrics
        from visualization.ground_plane import GroundPlaneVisualizer

        visualizer = None
        if visualize:
            vis_dir = vis_dir or self.config["evaluation"].get("output_dir", "output")
            visualizer = GroundPlaneVisualizer(vis_dir)

        pred_frames: list[list[tuple]] = []
        gt_frames: list[list[tuple]] = []
        records_per_frame: list[dict] = []

        for n, batch in enumerate(self.camera_manager.iter_batches()):
            if max_frames is not None and n >= max_frames:
                break

            observations, fused, records = self.process_frame(batch.frames, batch.timestamp)

            gt = self.dataset.load_ground_truth(batch.frame_index) if evaluate else []
            gt_list = [(g.person_id, g.x, g.y) for g in gt]
            pred_list = [(r["global_id"], r["x"], r["y"]) for r in records]

            pred_frames.append(pred_list)
            gt_frames.append(gt_list)
            records_per_frame.append(
                {
                    "frame_index": batch.frame_index,
                    "timestamp": batch.timestamp,
                    "unique_count": len(records),
                    "gt_count": len(gt_list),
                    "people": records,
                }
            )

            if visualizer is not None:
                visualizer.render(
                    records,
                    gt=gt_list or None,
                    title=f"frame {batch.frame_index} | count {len(records)}",
                    save_path=os.path.join(vis_dir, f"{batch.frame_index:08d}.png"),
                )

        result: dict = {"frames": records_per_frame}
        if evaluate and gt_frames:
            result["metrics"] = eval_metrics(
                pred_frames,
                gt_frames,
                gate=float(self.config["evaluation"].get("gate", 0.5)),
            )
        return result
