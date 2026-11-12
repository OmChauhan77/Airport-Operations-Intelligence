"""Cross-camera observation fusion on the shared ground plane.

Merges observations of the same physical person (visible in multiple cameras)
into a single fused observation. Uses greedy spatial clustering with a
one-observation-per-camera constraint, plus an optional velocity-consistency gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .local_tracker import Observation


@dataclass
class FusedObservation:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    confidence: float = 0.0
    observed_by: dict[int, int] = field(default_factory=dict)  # camera_id -> local_id

    @property
    def num_views(self) -> int:
        return len(self.observed_by)


class _Cluster:
    def __init__(self, obs: Observation) -> None:
        self.members: list[Observation] = [obs]
        self.cameras: set[int] = {obs.camera_id}

    @property
    def centroid(self) -> tuple[float, float]:
        if not self.members:
            return 0.0, 0.0
        xs = [o.x for o in self.members]
        ys = [o.y for o in self.members]
        return float(np.mean(xs)), float(np.mean(ys))

    @property
    def velocity(self) -> tuple[float, float]:
        vx = [o.vx for o in self.members if o.vx is not None]
        vy = [o.vy for o in self.members if o.vy is not None]
        if not vx:
            return 0.0, 0.0
        return float(np.mean(vx)), float(np.mean(vy))


def fuse_observations(
    observations: list[Observation],
    gate: float = 0.5,
    use_velocity: bool = True,
    velocity_gate: float = 1.5,
) -> list[FusedObservation]:
    """Cluster observations into fused ground-plane detections."""
    if not observations:
        return []

    # Prefer high-confidence observations as cluster seeds.
    ordered = sorted(observations, key=lambda o: -o.confidence)
    clusters: list[_Cluster] = []

    for obs in ordered:
        if obs.x is None or obs.y is None:
            continue

        best: _Cluster | None = None
        best_dist = gate
        for cluster in clusters:
            if obs.camera_id in cluster.cameras:
                continue
            cx, cy = cluster.centroid
            d = float(np.hypot(obs.x - cx, obs.y - cy))
            if d > gate:
                continue
            if use_velocity and obs.vx is not None and obs.vy is not None:
                cvx, cvy = cluster.velocity
                dv = float(np.hypot(obs.vx - cvx, obs.vy - cvy))
                if dv > velocity_gate:
                    continue
            if d < best_dist:
                best_dist = d
                best = cluster

        if best is not None:
            best.members.append(obs)
            best.cameras.add(obs.camera_id)
        else:
            clusters.append(_Cluster(obs))

    fused: list[FusedObservation] = []
    for cluster in clusters:
        weights = np.array([max(o.confidence, 1e-6) for o in cluster.members])
        xs = np.array([o.x for o in cluster.members])
        ys = np.array([o.y for o in cluster.members])
        x = float(np.sum(weights * xs) / np.sum(weights))
        y = float(np.sum(weights * ys) / np.sum(weights))
        vx = vy = 0.0
        vxs = [o.vx for o in cluster.members if o.vx is not None]
        vys = [o.vy for o in cluster.members if o.vy is not None]
        if vxs:
            vx = float(np.mean(vxs))
            vy = float(np.mean(vys))
        observed_by = {o.camera_id: o.local_id for o in cluster.members}
        conf = float(np.max([o.confidence for o in cluster.members]))
        fused.append(
            FusedObservation(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                confidence=conf,
                observed_by=observed_by,
            )
        )

    # Stable ordering (by confidence desc) for deterministic IDs downstream.
    fused.sort(key=lambda f: -f.confidence)
    return fused
