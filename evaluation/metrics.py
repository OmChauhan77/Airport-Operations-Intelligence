"""Evaluation against WILDTRACK ground truth.

Metrics (computed on the shared ground plane, meters):

- ``count_mae``  : mean absolute error of the live unique-person count.
- ``modp``       : mean matched position error (m).
- ``mota``       : Multiple Object Tracking Accuracy (0..1).
- ``idf1``       : identity F1 (0..1).
- ``id_switches``: number of global-ID changes for a ground-truth identity.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from tracking.association import associate, euclidean_cost


def _to_points(frame: list[tuple]) -> np.ndarray:
    return np.array([[x, y] for _, x, y in frame]) if frame else np.empty((0, 2))


def evaluate(pred_frames: list[list[tuple]], gt_frames: list[list[tuple]], gate: float = 0.5) -> dict:
    """pred/gt frames are lists of ``(id, x, y)`` tuples, one list per frame."""
    assert len(pred_frames) == len(gt_frames), "frame count mismatch"

    total_gt = 0
    fp_total = 0
    fn_total = 0
    matched_dist_sum = 0.0
    num_matches = 0
    count_abs_err_sum = 0.0

    # For ID metrics.
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    per_frame_matches: list[list[tuple[int, int]]] = []  # (pred_id, gt_id)

    for pred_frame, gt_frame in zip(pred_frames, gt_frames):
        pred_pts = _to_points(pred_frame)
        gt_pts = _to_points(gt_frame)
        total_gt += len(gt_frame)
        count_abs_err_sum += abs(len(pred_frame) - len(gt_frame))

        matches, unmatched_p, unmatched_g = associate(euclidean_cost(pred_pts, gt_pts), gate)
        fp_total += len(unmatched_p)
        fn_total += len(unmatched_g)
        num_matches += len(matches)

        frame_pairs = []
        for i, j in matches:
            pid = pred_frame[i][0]
            gid = gt_frame[j][0]
            pair_counts[(pid, gid)] += 1
            frame_pairs.append((pid, gid))
            matched_dist_sum += float(euclidean_cost(pred_pts[i : i + 1], gt_pts[j : j + 1])[0, 0])
        per_frame_matches.append(frame_pairs)

    num_frames = len(gt_frames)
    count_mae = count_abs_err_sum / num_frames if num_frames else 0.0
    modp = matched_dist_sum / num_matches if num_matches else 0.0
    idtp, idfp, idfn = _compute_id_metrics(pair_counts, per_frame_matches)
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0
    id_switches = _count_id_switches(per_frame_matches)
    mota = 1.0 - (fn_total + fp_total + id_switches) / total_gt if total_gt else 0.0

    return {
        "count_mae": round(count_mae, 4),
        "modp": round(modp, 4),
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "id_switches": id_switches,
        "total_gt": total_gt,
        "fp": fp_total,
        "fn": fn_total,
        "num_frames": num_frames,
    }


def _compute_id_metrics(
    pair_counts: dict[tuple[int, int], int],
    per_frame_matches: list[list[tuple[int, int]]],
) -> tuple[int, int, int]:
    """Greedy global pred<->gt identity assignment, then IDTP/IDFP/IDFN."""
    assignment: dict[int, int] = {}  # pred_id -> gt_id
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for (pid, gid), _ in sorted(pair_counts.items(), key=lambda kv: -kv[1]):
        if pid in used_pred or gid in used_gt:
            continue
        assignment[pid] = gid
        used_pred.add(pid)
        used_gt.add(gid)

    idtp = idfp = idfn = 0
    assigned_gts = set(assignment.values())
    for frame_pairs in per_frame_matches:
        matched_gts: set[int] = set()
        for pid, gid in frame_pairs:
            if assignment.get(pid) == gid:
                idtp += 1
                matched_gts.add(gid)
            else:
                idfp += 1
        # Mapped identities that were not matched this frame count as missed.
        idfn += len(assigned_gts - matched_gts)
    return idtp, idfp, idfn


def _count_id_switches(per_frame_matches: list[list[tuple[int, int]]]) -> int:
    """Number of times a ground-truth id's matched pred id changes."""
    last_pred: dict[int, int] = {}
    switches = 0
    for frame_pairs in per_frame_matches:
        for pid, gid in frame_pairs:
            if gid in last_pred and last_pred[gid] != pid:
                switches += 1
            last_pred[gid] = pid
    return switches
