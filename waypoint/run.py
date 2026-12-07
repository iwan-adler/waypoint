"""Run SLAM on a folder of frames (or a video) and evaluate against ground truth if present.

    python -m waypoint.run data/room [--no-loop] [--out results/room]
    python -m waypoint.run my_video.mp4 --fov 70        (phone video: frames extracted with ffmpeg)
"""
import argparse
import glob
import json
import os
import subprocess
import tempfile
import time

import numpy as np

from .image import load
from .se3 import quat_to_rot, umeyama
from .slam import Slam


def load_gt(path):
    rows = np.loadtxt(path)
    return {i: (quat_to_rot(r[4:8]), r[1:4]) for i, r in enumerate(rows)}


def ate(traj, gt):
    """Absolute trajectory error after the best similarity alignment (monocular scale is unknown)."""
    est = np.array([c for i, _, c in traj if i in gt])
    ref = np.array([gt[i][1] for i, _, _ in traj if i in gt])
    s, R, t = umeyama(est, ref)
    aligned = s * est @ R.T + t
    err = np.linalg.norm(aligned - ref, axis=1)
    length = np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1))
    return {"rmse_m": float(np.sqrt(np.mean(err ** 2))), "max_m": float(err.max()),
            "path_length_m": float(length), "rmse_percent_of_path": float(100 * np.sqrt(np.mean(err ** 2)) / length),
            "frames": len(est)}, aligned, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--fov", type=float, default=70.0, help="horizontal field of view for videos without calibration")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    if os.path.isdir(a.source):
        files = sorted(glob.glob(os.path.join(a.source, "frames", "*")))
        cam = np.loadtxt(os.path.join(a.source, "camera.txt"))
        K = np.array([[cam[0], 0, cam[2]], [0, cam[1], cam[3]], [0, 0, 1]])
        gt_path = os.path.join(a.source, "groundtruth.txt")
        gt = load_gt(gt_path) if os.path.exists(gt_path) else None
    else:
        tmp = tempfile.mkdtemp()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", a.source, "-vf", "scale=640:-2,format=gray",
                        os.path.join(tmp, "%06d.pgm")], check=True)
        files = sorted(glob.glob(os.path.join(tmp, "*.pgm")))
        h, w = load(files[0]).shape
        f = w / 2 / np.tan(np.radians(a.fov) / 2)
        K = np.array([[f, 0, w / 2 - 0.5], [0, f, h / 2 - 0.5], [0, 0, 1]])
        gt = None
    files = files[::a.every]
    if a.max_frames:
        files = files[:a.max_frames]

    slam = Slam(K, loop_closing=not a.no_loop)
    t0 = time.time()
    for i, path in enumerate(files):
        slam.process(i * a.every, load(path).astype(np.float32))
        if i % 50 == 0:
            print(f"frame {i}/{len(files)}: {len(slam.kfs)} keyframes, {int((~slam.pbad).sum())} points, "
                  f"{time.time() - t0:.0f} s", flush=True)
    if slam.kfs:
        slam.global_ba(iters=10)
    secs = time.time() - t0
    traj = slam.trajectory()
    res = {"frames": len(files), "tracked": len(traj), "keyframes": len(slam.kfs),
           "points": int((~slam.pbad).sum()), "loops": slam.loops, "seconds": round(secs, 1),
           "fps": round(len(files) / secs, 2), "lost": slam.lost}
    if gt:
        res["ate"], aligned, ref = ate(traj, gt)
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "result.json"), "w") as f:
            json.dump(res, f, indent=1)
        np.savetxt(os.path.join(a.out, "trajectory.txt"), np.array([np.r_[i, c] for i, _, c in traj]), fmt="%.6f")
        good = ~slam.pbad
        np.savetxt(os.path.join(a.out, "points.txt"), slam.X[good], fmt="%.4f")
        if gt:
            np.savetxt(os.path.join(a.out, "aligned.txt"), np.c_[aligned, ref], fmt="%.5f")


if __name__ == "__main__":
    main()
