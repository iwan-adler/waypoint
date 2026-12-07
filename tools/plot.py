"""Top-down plot of the estimated trajectories against ground truth, plus the map."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from waypoint.se3 import umeyama  # noqa: E402

runs = [("results/room_noloop", "no loop closure", "#d9534f"), ("results/room", "with loop closure", "#2a7ae2")]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axes[0]
for path, label, color in runs:
    al = np.loadtxt(os.path.join(ROOT, path, "aligned.txt"))
    res = json.load(open(os.path.join(ROOT, path, "result.json")))
    if label.startswith("no"):
        ax.plot(al[:, 3], al[:, 4], "k-", lw=2.5, alpha=0.35, label="ground truth")
    ax.plot(al[:, 0], al[:, 1], "-", color=color, lw=1.4,
            label=f"{label}: error {res['ate']['rmse_m']:.2f} m RMS ({res['ate']['rmse_percent_of_path']:.1f}% of path)")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title("camera path, seen from above"); ax.legend(loc="lower center", fontsize=8, bbox_to_anchor=(0.5, -0.42))

ax = axes[1]
traj = np.loadtxt(os.path.join(ROOT, "results/room/trajectory.txt"))
al = np.loadtxt(os.path.join(ROOT, "results/room/aligned.txt"))
s, R, t = umeyama(traj[:, 1:4], al[:, 3:6])
pts = s * np.loadtxt(os.path.join(ROOT, "results/room/points.txt")) @ R.T + t
keep = (pts[:, 2] > 0.2) & (pts[:, 2] < 2.6) & (np.abs(pts[:, 0]) < 6) & (np.abs(pts[:, 1]) < 4)
ax.scatter(pts[keep, 0], pts[keep, 1], s=0.3, c=pts[keep, 2], cmap="viridis")
ax.plot(al[:, 0], al[:, 1], "-", color="#2a7ae2", lw=1)
for lo, hi in [((-5, -3), (5, 3)), ((-1.2, -0.6), (1.2, 0.6)), ((-4.9, 1.8), (-3.6, 2.9)), ((3.4, -2.9), (4.9, -1.9)), ((0.5, 2.4), (1.3, 2.9))]:
    ax.add_patch(plt.Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], fill=False, ec="k", lw=0.8, alpha=0.5))
ax.set_aspect("equal"); ax.set_title(f"map: {keep.sum()} points (outline: true room and furniture)")
ax.set_xlabel("x (m)")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "trajectory.png"), dpi=130)
