"""Bundle adjustment: Levenberg-Marquardt on reprojection error with a Huber
loss, solved through the Schur complement (cameras first, then each point
in closed form). Poses are world-to-camera (R, t), updated on the left."""
import numpy as np

from .se3 import exp_so3

CHI2 = 5.991          # 95% for 2 degrees of freedom
HUBER = np.sqrt(CHI2)


def residuals(R, t, X, uv, K):
    Xc = np.einsum("nij,nj->ni", R, X) + t
    z = Xc[:, 2]
    pred = np.c_[K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2]]
    return pred - uv, Xc


def jacobians(R, Xc, K):
    """d(pixel)/d(pose perturbation [w, v]) and d(pixel)/d(point)."""
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    dp = np.zeros((len(z), 2, 3))
    dp[:, 0, 0] = fx / z; dp[:, 0, 2] = -fx * x / z ** 2
    dp[:, 1, 1] = fy / z; dp[:, 1, 2] = -fy * y / z ** 2
    skew = np.zeros((len(z), 3, 6))
    # dXc/dw = -[Xc]x, dXc/dv = I
    skew[:, 0, 1], skew[:, 0, 2] = z, -y
    skew[:, 1, 0], skew[:, 1, 2] = -z, x
    skew[:, 2, 0], skew[:, 2, 1] = y, -x
    skew[:, 0, 3] = skew[:, 1, 4] = skew[:, 2, 5] = 1
    Jc = dp @ skew
    Jp = dp @ R
    return Jc, Jp


def robust_weights(r, info):
    e = np.sqrt(np.sum(r * r, 1) * info)
    return np.where(e <= HUBER, 1.0, HUBER / np.maximum(e, 1e-12)) * info


def pose_only(R, t, X, uv, info, K, iters=10):
    """Refine one camera against fixed 3D points. Returns R, t, inlier mask."""
    inl = np.ones(len(X), bool)
    for it in range(4):
        for _ in range(iters):
            Rn = np.broadcast_to(R, (len(X), 3, 3))
            r, Xc = residuals(Rn, t, X, uv, K)
            ok = inl & (Xc[:, 2] > 1e-6)
            if ok.sum() < 6:
                return R, t, ok
            Jc, _ = jacobians(Rn, Xc, K)
            w = robust_weights(r, info)[:, None, None] * ok[:, None, None]
            H = np.einsum("nji,njk->ik", Jc * w, Jc)
            g = np.einsum("nji,nj->i", Jc * w, r)
            dx = -np.linalg.solve(H + 1e-6 * np.eye(6), g)
            dR = exp_so3(dx[:3])
            R, t = dR @ R, dR @ t + dx[3:]
            if np.linalg.norm(dx) < 1e-8:
                break
        Rn = np.broadcast_to(R, (len(X), 3, 3))
        r, Xc = residuals(Rn, t, X, uv, K)
        inl = (np.sum(r * r, 1) * info < CHI2) & (Xc[:, 2] > 0)
    return R, t, inl


def bundle_adjust(Rs, ts, X, cam, pt, uv, info, K, fixed, iters=10):
    """Jointly refine camera poses (Rs, ts) and points X.

    cam, pt: camera and point index of each observation; uv its pixel;
    info its weight (1 / sigma^2); fixed: cameras held constant.
    Returns refined Rs, ts, X and a per-observation inlier mask.
    """
    Rs, ts, X = Rs.copy(), ts.copy(), X.copy()
    nc, npt = len(Rs), len(X)
    var = np.cumsum(~fixed) - 1                  # variable index of each camera
    nv = int((~fixed).sum())
    use = np.ones(len(cam), bool)
    # pairs of observations of the same point by two variable cameras (for the Schur complement)
    order = np.argsort(pt, kind="stable")
    lam = 1e-3

    def cost(Rs, ts, X):
        r, Xc = residuals(Rs[cam], ts[cam], X[pt], uv, K)
        e = np.sum(r * r, 1) * info
        rho = np.where(e <= CHI2, e, 2 * HUBER * np.sqrt(e) - CHI2)
        return np.sum(rho[use & (Xc[:, 2] > 0)])

    cur = cost(Rs, ts, X)
    for _ in range(iters):
        r, Xc = residuals(Rs[cam], ts[cam], X[pt], uv, K)
        good = use & (Xc[:, 2] > 1e-6)
        Jc, Jp = jacobians(Rs[cam], Xc, K)
        w = (robust_weights(r, info) * good)[:, None, None]
        Hcc_o = np.einsum("nji,njk->nik", Jc * w, Jc)
        Hpp_o = np.einsum("nji,njk->nik", Jp * w, Jp)
        Hcp_o = np.einsum("nji,njk->nik", Jc * w, Jp)
        gc_o = np.einsum("nji,nj->ni", Jc * w, r)
        gp_o = np.einsum("nji,nj->ni", Jp * w, r)
        Hpp = np.zeros((npt, 3, 3)); np.add.at(Hpp, pt, Hpp_o)
        gp = np.zeros((npt, 3)); np.add.at(gp, pt, gp_o)
        isvar = ~fixed[cam]
        for attempt in range(6):
            Hpp_d = Hpp + lam * (np.einsum("nii->ni", Hpp)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3))
            Hpp_inv = np.linalg.inv(Hpp_d)
            vo = np.nonzero(isvar)[0]
            vi = var[cam[vo]]
            blocks = np.zeros((nv, 6, 6)); np.add.at(blocks, vi, Hcc_o[vo])
            blocks += lam * (np.einsum("nii->ni", blocks)[:, :, None] * np.eye(6))
            S = np.zeros((6 * nv, 6 * nv))
            for i in range(nv):
                S[6 * i:6 * i + 6, 6 * i:6 * i + 6] = blocks[i]
            # Schur complement: b = -g_c + W Hpp^-1 g_p, S -= W Hpp^-1 W^T over pairs sharing a point
            Y = np.einsum("nij,njk->nik", Hcp_o[vo], Hpp_inv[pt[vo]])        # (obs, 6, 3)
            gcv = np.zeros((nv, 6)); np.add.at(gcv, vi, gc_o[vo])
            bc = np.zeros((nv, 6)); np.add.at(bc, vi, np.einsum("nij,nj->ni", Y, gp[pt[vo]]))
            b = (-gcv + bc).ravel()
            srt = np.argsort(pt[vo], kind="stable")
            ps = pt[vo][srt]
            starts = np.r_[0, np.nonzero(np.diff(ps))[0] + 1, len(ps)]
            counts = np.diff(starts)
            for c in np.unique(counts):
                grp = np.nonzero(counts == c)[0]
                base = starts[grp]
                for a_ in range(c):
                    oa = srt[base + a_]
                    for b_ in range(c):
                        ob = srt[base + b_]
                        blk = np.einsum("nij,nkj->nik", Y[oa], Hcp_o[vo][ob])
                        ia, ib = vi[oa], vi[ob]
                        idx_r = (6 * ia)[:, None, None] + np.arange(6)[None, :, None]
                        idx_c = (6 * ib)[:, None, None] + np.arange(6)[None, None, :]
                        np.add.at(S, (np.broadcast_to(idx_r, blk.shape), np.broadcast_to(idx_c, blk.shape)), -blk)
            try:
                dc = np.linalg.solve(S + 1e-9 * np.eye(len(S)), b).reshape(-1, 6)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            # back-substitute the points
            rhs = -gp.copy()
            np.add.at(rhs, pt[vo], -np.einsum("nji,nj->ni", Hcp_o[vo], dc[vi]))
            dp = np.einsum("nij,nj->ni", Hpp_inv, rhs)
            Rn, tn = Rs.copy(), ts.copy()
            for ci in range(nc):
                if fixed[ci]:
                    continue
                d = dc[var[ci]]
                dR = exp_so3(d[:3])
                Rn[ci], tn[ci] = dR @ Rs[ci], dR @ ts[ci] + d[3:]
            Xn = X + dp
            new = cost(Rn, tn, Xn)
            if new < cur:
                Rs, ts, X, cur = Rn, tn, Xn, new
                lam = max(lam / 3, 1e-7)
                break
            lam *= 10
        else:
            break
    r, Xc = residuals(Rs[cam], ts[cam], X[pt], uv, K)
    inl = (np.sum(r * r, 1) * info < CHI2) & (Xc[:, 2] > 0)
    return Rs, ts, X, inl
