"""Global track manager: persistent identities + live unique count."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .association import associate, euclidean_cost
from .fusion import FusedObservation
from .kalman_filter import KalmanFilter


@dataclass
class GlobalTrack:
    id: int
    kalman: KalmanFilter
    hits: int = 0
    misses: int = 0
    status: str = "tentative"  # tentative | active | lost
    observed_by: dict[int, int] = field(default_factory=dict)  # camera_id -> local_id
    last_seen: float = 0.0

    @property
    def position(self) -> tuple[float, float]:
        return self.kalman.position

    @property
    def velocity(self) -> tuple[float, float]:
        return self.kalman.velocity

    @property
    def confirmed(self) -> bool:
        return self.status == "active"


class GlobalTracker:
    def __init__(
        self,
        dt: float = 0.5,
        association_gate: float = 1.0,
        lost_timeout: float = 1.5,
        min_hits: int = 2,
        process_noise: float = 0.05,
        measurement_noise: float = 0.3,
    ) -> None:
        self.dt = dt
        self.association_gate = association_gate
        self.min_hits = min_hits
        self.timeout_frames = max(1, int(round(lost_timeout / dt))) if dt > 0 else 3
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        self.next_id = 0
        self.tracks: dict[int, GlobalTrack] = {}

    def update(self, fused: list[FusedObservation], timestamp: float) -> list[GlobalTrack]:
        # 1. Predict all existing tracks.
        for track in self.tracks.values():
            track.kalman.predict()

        track_ids = list(self.tracks.keys())
        if not fused and not track_ids:
            return []

        if not track_ids:
            for f in fused:
                self._create_track(f, timestamp)
            return self.active_tracks()

        if not fused:
            self._handle_misses(set(track_ids), timestamp)
            return self.active_tracks()

        # 2. Association between fused observations and predicted track positions.
        obs_pts = np.array([[f.x, f.y] for f in fused])
        pred_pts = np.array([self.tracks[t].kalman.position for t in track_ids])
        cost = euclidean_cost(obs_pts, pred_pts)
        matches, unmatched_obs, unmatched_track_idx = associate(cost, self.association_gate)

        # 3. Update matched tracks.
        matched_track_ids: set[int] = set()
        for i, j in matches:
            tid = track_ids[j]
            track = self.tracks[tid]
            track.kalman.update(np.array([fused[i].x, fused[i].y]))
            track.observed_by = dict(fused[i].observed_by)
            track.hits += 1
            track.misses = 0
            track.last_seen = timestamp
            if track.hits >= self.min_hits:
                track.status = "active"
            matched_track_ids.add(tid)

        # 4. Create new tracks for unmatched observations.
        for i in unmatched_obs:
            self._create_track(fused[i], timestamp)

        # 5. Age unmatched tracks.
        unmatched_tids = {track_ids[j] for j in unmatched_track_idx}
        self._handle_misses(unmatched_tids, timestamp)

        return self.active_tracks()

    def _create_track(self, obs: FusedObservation, timestamp: float) -> None:
        kf = KalmanFilter(
            dt=self.dt,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
        )
        kf.init(obs.x, obs.y)
        track = GlobalTrack(id=self.next_id, kalman=kf)
        self.next_id += 1
        track.observed_by = dict(obs.observed_by)
        track.hits = 1
        track.last_seen = timestamp
        track.status = "active" if track.hits >= self.min_hits else "tentative"
        self.tracks[track.id] = track

    def _handle_misses(self, unmatched_tids: set[int], timestamp: float) -> None:
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            if tid in unmatched_tids:
                track.misses += 1
                track.last_seen = timestamp
                if track.misses >= self.timeout_frames:
                    del self.tracks[tid]
                else:
                    track.status = "lost"

    def active_tracks(self) -> list[GlobalTrack]:
        return [t for t in self.tracks.values() if t.confirmed]

    @property
    def unique_count(self) -> int:
        return len(self.active_tracks())

    def to_records(self) -> list[dict]:
        records = []
        for t in self.active_tracks():
            x, y = t.position
            vx, vy = t.velocity
            records.append(
                {
                    "global_id": t.id,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "velocity": [round(vx, 3), round(vy, 3)],
                    "status": t.status,
                    "visible_in": sorted(t.observed_by.keys()),
                }
            )
        return records
