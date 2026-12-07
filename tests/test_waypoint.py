import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from waypoint.ba import bundle_adjust, pose_only
from waypoint.features import match, orb
from waypoint.geometry import pose_from_essential, ransac_essential, ransac_sim3, triangulate
from waypoint.image import load_png, save_png
from waypoint.posegraph import optimize_sim3, sim_exp, sim_log
from waypoint.se3 import exp_so3, log_so3, quat_to_rot, rot_to_quat

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
rng = np.random.default_rng(0)


def proj(R, t, X):
    Xc = X @ R.T + t
    return np.c_[500 * Xc[:, 0] / Xc[:, 2] + 320, 500 * Xc[:, 1] / Xc[:, 2] + 240]


def test_rotations_roundtrip():
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0, 3.1) / np.linalg.norm(w)
        R = exp_so3(w)
        assert np.allclose(log_so3(R), w, atol=1e-6)
        assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-9)


def test_png_roundtrip(tmp_path):
    img = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    save_png(tmp_path / "a.png", img)
    assert np.array_equal(load_png(str(tmp_path / "a.png")), img)


def test_essential_pose_and_triangulation():
    X = rng.uniform([-2, -2, 4], [2, 2, 9], (200, 3))
    R, t = exp_so3([0.02, -0.1, 0.03]), np.array([0.5, 0.05, 0.1])
    a = np.c_[(proj(np.eye(3), np.zeros(3), X) - 320) / 500 * [1, 1], np.ones(200)]
    a[:, 1] = (proj(np.eye(3), np.zeros(3), X)[:, 1] - 240) / 500
    pb = proj(R, t, X)
    b = np.c_[(pb[:, 0] - 320) / 500, (pb[:, 1] - 240) / 500, np.ones(200)]
    b[:20, :2] += 0.05                                  # 10% gross outliers
    E, inl = ransac_essential(a, b, 1.0 / 500)
    assert inl[20:].all() and not inl[:20].any()
    R2, t2, front, Xt = pose_from_essential(E, a[inl], b[inl])
    assert np.degrees(np.linalg.norm(log_so3(R2 @ R.T))) < 0.01
    assert np.dot(t2, t / np.linalg.norm(t)) > 0.9999
    s = np.linalg.norm(t)                               # monocular: scale is free
    assert np.allclose(Xt * s, X[20:], atol=1e-6)


def test_bundle_adjustment_and_pose_only():
    X = rng.uniform([-2, -2, 4], [2, 2, 8], (300, 3))
    n = 6
    Rs = np.stack([exp_so3(rng.normal(scale=0.05, size=3)) for _ in range(n)])
    ts = np.stack([np.array([0.3 * i, 0, 0]) for i in range(n)])
    cam = np.repeat(np.arange(n), 300); pt = np.tile(np.arange(300), n)
    uv = np.concatenate([proj(Rs[c], ts[c], X) for c in range(n)]) + rng.normal(scale=0.5, size=(n * 300, 2))
    out = rng.choice(n * 300, 40, replace=False)
    uv[out] += rng.normal(scale=30, size=(40, 2))
    fixed = np.array([True, True] + [False] * (n - 2))
    R0 = np.stack([exp_so3(rng.normal(scale=0.02, size=3)) @ R if not f else R for R, f in zip(Rs, fixed)])
    t0 = ts + rng.normal(scale=0.05, size=ts.shape) * ~fixed[:, None]
    R1, t1, X1, inl = bundle_adjust(R0, t0, X + rng.normal(scale=0.1, size=X.shape), cam, pt, uv, np.ones(len(cam)), K, fixed, iters=15)
    assert np.abs(t1 - ts).max() < 0.01
    assert np.median(np.linalg.norm(X1 - X, axis=1)) < 0.04   # depth noise from 0.5 px at 4-8 m
    assert (~inl[out]).mean() > 0.9                     # gross outliers are flagged
    R2, t2, _ = pose_only(R0[4], t0[4], X, uv[cam == 4], np.ones(300), K)
    assert np.abs(t2 - ts[4]).max() < 0.01


def test_sim3_alignment_with_outliers():
    P = rng.normal(size=(100, 3))
    R, t, s = exp_so3([0.3, -0.2, 0.5]), np.array([1.0, 2, 3]), 2.5
    Q = s * P @ R.T + t
    Q[:20] += rng.normal(scale=3, size=(20, 3))
    (s2, R2, t2), inl = ransac_sim3(P, Q, 0.05)
    assert inl[20:].all() and abs(s2 - s) < 1e-9


def test_pose_graph_removes_scale_drift():
    # a ring of 20 nodes; odometry edges claim each step shrinks the scale by 3%,
    # the loop edge says the last node is really where the first one is.
    n = 20
    truth = [sim_exp(np.r_[0, 0, 2 * np.pi * i / n, np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), 0, 0]) for i in range(n)]
    drift = sim_exp(np.r_[0, 0, 0, 0, 0, 0, np.log(0.97)])
    edges = [(i, i - 1, drift @ truth[i] @ np.linalg.inv(truth[i - 1])) for i in range(1, n)]
    est = [truth[0]]
    for i in range(1, n):
        est.append(edges[i - 1][2] @ est[-1])
    edges.append((0, n - 1, truth[0] @ np.linalg.inv(truth[n - 1])))
    before = abs(sim_log(est[-1] @ np.linalg.inv(truth[-1]))[6])
    out = optimize_sim3(est, edges, fixed={0})
    after = abs(sim_log(out[-1] @ np.linalg.inv(truth[-1]))[6])
    assert before > 0.4 and after < before / 2


def test_orb_finds_the_same_points_after_a_shift():
    from waypoint.render import Scene, look_at
    s = Scene()
    pos = np.array([0.0, -1.5, 1.5])
    img = s.render(look_at(pos, np.array([0.0, -3.0, 1.2])), pos, ss=1) * 255
    shifted = np.roll(img, (5, 9), (0, 1))
    fa, fb = orb(img.astype(np.uint8)), orb(shifted.astype(np.uint8))
    m = match(fa.desc, fb.desc)
    d = fb.xy[m[:, 1]] - fa.xy[m[:, 0]]
    good = np.linalg.norm(d - [9, 5], axis=1) < 1.5
    assert len(m) > 300 and good.mean() > 0.9
