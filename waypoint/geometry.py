"""Multi-view geometry: essential matrix with RANSAC, relative pose,
triangulation, projection and robust 3D-3D similarity alignment."""
import numpy as np

from .se3 import umeyama


def to_rays(xy, K):
    """Pixels -> normalised image coordinates (x, y, 1)."""
    return np.c_[(xy[:, 0] - K[0, 2]) / K[0, 0], (xy[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(xy))]


def eight_point(a, b):
    """Essential matrix from >= 8 normalised correspondences (b^T E a = 0)."""
    A = np.stack([b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0], b[:, 1] * a[:, 0], b[:, 1] * a[:, 1],
                  b[:, 1], a[:, 0], a[:, 1], np.ones(len(a))], 1)
    E = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1, 1, 0]) @ Vt


def sampson(E, a, b):
    Ea = a @ E.T
    Etb = b @ E
    num = np.sum(b * Ea, 1) ** 2
    return num / (Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2 + 1e-18)


def ransac_essential(a, b, thresh, iters=300, rng=None):
    """Robust essential matrix. thresh is in normalised units (pixels / focal)."""
    rng = rng or np.random.default_rng(0)
    best, best_in = None, np.zeros(len(a), bool)
    for _ in range(iters):
        s = rng.choice(len(a), 8, replace=False)
        E = eight_point(a[s], b[s])
        inl = sampson(E, a, b) < thresh ** 2
        if inl.sum() > best_in.sum():
            best, best_in = E, inl
    if best is not None and best_in.sum() >= 8:
        best = eight_point(a[best_in], b[best_in])
        best_in = sampson(best, a, b) < thresh ** 2
    return best, best_in


def triangulate(R1, t1, R2, t2, a, b):
    """Linear triangulation of normalised points a (view 1) and b (view 2);
    poses are world-to-camera. Returns world points (n x 3)."""
    P1, P2 = np.c_[R1, t1], np.c_[R2, t2]
    A = np.stack([a[:, 0, None] * P1[2] - P1[0], a[:, 1, None] * P1[2] - P1[1],
                  b[:, 0, None] * P2[2] - P2[0], b[:, 1, None] * P2[2] - P2[1]], 1)
    X = np.linalg.svd(A)[2][:, -1]
    return X[:, :3] / X[:, 3:4]


def pose_from_essential(E, a, b):
    """Pick the (R, t) of the four decompositions that puts most points in front."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U = -U
    if np.linalg.det(Vt) < 0: Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    best = None
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate(np.eye(3), np.zeros(3), R, t, a, b)
            front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
            if best is None or front.sum() > best[2].sum():
                best = (R, t, front, X)
    return best


def project(R, t, X, K):
    """World points -> pixels and depths for a world-to-camera pose."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    uv = np.c_[K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2]]
    return uv, z


def parallax_deg(c1, c2, X):
    """Angle at each point between the rays to two camera centres."""
    r1, r2 = X - c1, X - c2
    cos = np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def ransac_sim3(P, Q, thresh, iters=200, rng=None):
    """Similarity (s, R, t) with Q ~ s R P + t from 3D-3D matches, robust to outliers."""
    rng = rng or np.random.default_rng(0)
    best, best_in = None, np.zeros(len(P), bool)
    if len(P) < 3:
        return None, best_in
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        s, R, t = umeyama(P[idx], Q[idx])
        inl = np.linalg.norm(s * P @ R.T + t - Q, axis=1) < thresh
        if inl.sum() > best_in.sum():
            best, best_in = (s, R, t), inl
    if best_in.sum() >= 3:
        best = umeyama(P[best_in], Q[best_in])
        best_in = np.linalg.norm(best[0] * P @ best[1].T + best[2] - Q, axis=1) < thresh
    return best, best_in
