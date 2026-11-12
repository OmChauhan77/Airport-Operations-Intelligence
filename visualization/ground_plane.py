"""Top-down ground-plane visualization (matplotlib)."""

from __future__ import annotations

import os

# WILDTRACK ground plane (meters): X in [-3, 9], Y in [-9, 27].
DEFAULT_LIMITS = (-3.0, 9.0, -9.0, 27.0)


class GroundPlaneVisualizer:
    def __init__(
        self,
        output_dir: str,
        limits: tuple[float, float, float, float] = DEFAULT_LIMITS,
        figsize: tuple[int, int] = (6, 10),
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.output_dir = output_dir
        self.limits = limits
        os.makedirs(output_dir, exist_ok=True)
        self.fig, self.ax = plt.subplots(figsize=figsize)

    def render(
        self,
        tracks: list[dict],
        gt: list[tuple] | None = None,
        title: str = "",
        save_path: str | None = None,
    ) -> str:
        self.ax.clear()
        xmin, xmax, ymin, ymax = self.limits
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymax, ymin)  # invert Y so the map reads top-down
        self.ax.set_aspect("equal")
        self.ax.grid(True, linestyle="--", alpha=0.3)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")

        if gt:
            gx = [g[1] for g in gt]
            gy = [g[2] for g in gt]
            self.ax.scatter(gx, gy, marker="x", color="gray", s=30, alpha=0.6, label="GT")

        for t in tracks:
            self.ax.scatter(t["x"], t["y"], marker="o", color="limegreen", s=60, edgecolors="black")
            self.ax.annotate(str(t["global_id"]), (t["x"], t["y"]), textcoords="offset points",
                             xytext=(0, -8), ha="center", fontsize=7, color="black")

        self.ax.set_title(title or f"Unique people: {len(tracks)}")
        if save_path is None:
            save_path = os.path.join(self.output_dir, "frame_latest.png")
        self.fig.savefig(save_path, dpi=100, bbox_inches="tight")
        return save_path
