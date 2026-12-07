"""Monocular SLAM: initialise from two views, track against the local map,
add keyframes, triangulate new points, run local bundle adjustment, and close
loops with a Sim(3) pose graph so accumulated drift (including scale drift)
is removed when the camera returns to a place it has seen."""
import numpy as np

from .ba import bundle_adjust, pose_only
from .features import hamming, match, orb
from .geometry import parallax_deg, pose_from_essential, project, ransac_essential, ransac_sim3, sampson, to_rays, triangulate
from .posegraph import optimize_sim3

SCALE = 1.3          # pyramid scale factor (matches features.orb)


class Keyframe:
    def __init__(self, idx, frame, R, t, feats):
        self.idx, self.frame, self.R, self.t, self.f = idx, frame, R, t, feats
        self.mp = np.full(len(feats), -1)          # map point of each feature
        # a small random sample of descriptors, compared cheaply to find loop candidates
        rng = np.random.default_rng(idx)
        self.finger = feats.desc[rng.choice(len(feats), min(250, len(feats)), replace=False)]

    @property
    def center(self):
        return -self.R.T @ self.t


class Slam:
    def __init__(self, K, n_features=1500, loop_closing=True, log=print):
        self.K = K
        self.n = n_features
        self.loop_closing = loop_closing
        self.log = log
        self.kfs = []
        self.X = np.zeros((0, 3))           # map points
        self.pdesc = np.zeros((0, 32), np.uint8)
        self.pobs = []                      # list of [(kf, feature)] per point
        self.pbad = np.zeros(0, bool)
        self.pref = np.zeros(0, int)        # reference keyframe of each point (for loop correction)
        self.ref = None                     # initialisation reference (frame, feats)
        self.frames = []                    # (frame index, keyframe index, R_rel, t_rel) for every tracked frame
        self.last = None                    # last frame pose (R, t)
        self.last_kf_frame = 0
        self.loops = []
        self.lost = 0

    # ------------------------------------------------------------------ map helpers
    def add_point(self, x, desc, obs):
        i = len(self.X)
        self.X = np.vstack([self.X, x])
        self.pdesc = np.vstack([self.pdesc, desc])
        self.pobs.append(list(obs))
        self.pbad = np.r_[self.pbad, False]
        self.pref = np.r_[self.pref, obs[0][0]]
        for k, f in obs:
            self.kfs[k].mp[f] = i
        return i

    def info(self, levels):
        return 1.0 / (SCALE ** levels) ** 2

    # ------------------------------------------------------------------ per frame
    def process(self, idx, img):
        feats = orb(img, self.n)
        if not self.kfs:
            return self.initialise(idx, feats)
        return self.track(idx, feats)

    def initialise(self, idx, feats):
        if self.ref is None or idx - self.ref[0] > 40:
            self.ref = (idx, feats)
            return False
        r_idx, rf = self.ref
        m = match(rf.desc, feats.desc, ratio=0.9)
        if len(m) < 100:
            return False
        disp = np.median(np.linalg.norm(rf.xy[m[:, 0]] - feats.xy[m[:, 1]], axis=1))
        if disp < 30:
            return False
        a, b = to_rays(rf.xy[m[:, 0]], self.K), to_rays(feats.xy[m[:, 1]], self.K)
        E, inl = ransac_essential(a, b, 1.5 / self.K[0, 0])
        if E is None or inl.sum() < 80:
            return False
        R, t, front, X = pose_from_essential(E, a[inl], b[inl])
        mi = m[inl][front]
        X = X[front]
        par = parallax_deg(np.zeros(3), -R.T @ t, X)
        good = par > 1.0
        if good.sum() < 80:
            return False
        mi, X = mi[good], X[good]
        # scale so that the median depth is 1
        s = 1.0 / np.median(X[:, 2])
        X, t = X * s, t * s
        self.kfs = [Keyframe(0, r_idx, np.eye(3), np.zeros(3), rf), Keyframe(1, idx, R, t, feats)]
        for (i, j), x in zip(mi, X):
            self.add_point(x, rf.desc[i], [(0, i), (1, j)])
        self.local_ba(fix_first=True, iters=15)
        self.frames.append((r_idx, 0, np.eye(3), np.zeros(3)))
        self.frames.append((idx, 1, np.eye(3), np.zeros(3)))
        self.last = (self.kfs[1].R, self.kfs[1].t)
        self.last_kf_frame = idx
        self.log(f"initialised from frames {r_idx} and {idx}: {len(self.X)} points")
        return True

    def local_points(self, n_kf=10):
        ids = set()
        for kf in self.kfs[-n_kf:]:
            ids.update(kf.mp[kf.mp >= 0].tolist())
        ids = np.array(sorted(ids), int)
        return ids[~self.pbad[ids]] if len(ids) else ids

    def search_projection(self, R, t, feats, ids, radius):
        """Match map points to features near where they project."""
        uv, z = project(R, t, self.X[ids], self.K)
        h, w = 2 * self.K[1, 2] + 1, 2 * self.K[0, 2] + 1
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ids, uv = ids[ok], uv[ok]
        if len(ids) == 0:
            return np.zeros((0, 2), int)
        # candidates: features within the radius (dense distance matrix is fine at these sizes)
        d2 = ((uv[:, None, :] - feats.xy[None, :, :]) ** 2).sum(-1)
        near = d2 < radius ** 2
        pi, fi = np.nonzero(near)
        if len(pi) == 0:
            return np.zeros((0, 2), int)
        dist = np.zeros(len(pi), np.int32)
        from .features import _POP
        for k in range(32):
            dist += _POP[self.pdesc[ids[pi], k] ^ feats.desc[fi, k]]
        keep = dist < 64
        pi, fi, dist = pi[keep], fi[keep], dist[keep]
        if len(pi) == 0:
            return np.zeros((0, 2), int)
        # best feature for each point, then best point for each feature
        o = np.lexsort((dist, pi))
        pi, fi, dist = pi[o], fi[o], dist[o]
        first = np.r_[True, pi[1:] != pi[:-1]]
        pi, fi, dist = pi[first], fi[first], dist[first]
        o = np.lexsort((dist, fi))
        pi, fi = pi[o], fi[o]
        first = np.r_[True, fi[1:] != fi[:-1]]
        return np.stack([ids[pi[first]], fi[first]], 1)

    def track(self, idx, feats):
        # Search around the previous pose. A constant-velocity prediction looks
        # better on paper, but when the view is dominated by one distant wall the
        # pose is weakly constrained along a rotation/translation valley, and the
        # velocity term keeps pushing along it until tracking diverges.
        Rl, tl = self.last
        ids = self.local_points()
        for radius, (Rp, tp) in ((20, (Rl, tl)), (40, (Rl, tl)), (80, (Rl, tl))):
            m = self.search_projection(Rp, tp, feats, ids, radius)
            if len(m) < 30:
                continue
            Rn, tn, inl = pose_only(Rp, tp, self.X[m[:, 0]], feats.xy[m[:, 1]], self.info(feats.level[m[:, 1]]), self.K)
            if inl.sum() >= 30:
                break
        else:
            self.lost += 1
            self.log(f"frame {idx}: tracking lost")
            return False
        # refine once more with a tighter search around the solved pose
        m2 = self.search_projection(Rn, tn, feats, ids, 6)
        if len(m2) > inl.sum():
            Rn2, tn2, inl2 = pose_only(Rn, tn, self.X[m2[:, 0]], feats.xy[m2[:, 1]], self.info(feats.level[m2[:, 1]]), self.K)
            if inl2.sum() >= inl.sum():
                Rn, tn, inl, m = Rn2, tn2, inl2, m2
        m = m[inl]
        self.last = (Rn, tn)
        kf = self.kfs[-1]
        Rrel, trel = Rn @ kf.R.T, tn - Rn @ kf.R.T @ kf.t
        self.frames.append((idx, len(self.kfs) - 1, Rrel, trel))
        ref_tracked = getattr(kf, "n_tracked", (kf.mp >= 0).sum())
        since = idx - self.last_kf_frame
        if len(m) < 0.75 * ref_tracked or len(m) < 150 or since >= 15 or (since >= 8 and len(m) < 0.9 * ref_tracked):
            self.new_keyframe(idx, feats, Rn, tn, m)
            self.frames[-1] = (idx, len(self.kfs) - 1, np.eye(3), np.zeros(3))
        return True

    # ------------------------------------------------------------------ mapping
    def new_keyframe(self, idx, feats, R, t, m):
        k = len(self.kfs)
        kf = Keyframe(k, idx, R, t, feats)
        kf.n_tracked = len(m)
        self.kfs.append(kf)
        for p, f in m:
            kf.mp[f] = p
            self.pobs[p].append((k, f))
        self.last_kf_frame = idx
        made = 0
        for nb in self.kfs[max(0, k - 5):k][::-1]:
            made += self.triangulate_new(kf, nb)
        self.log(f"keyframe {k} at frame {idx}: {len(m)} tracked, {made} new points")
        self.local_ba()
        if self.loop_closing and k > 25:
            self.detect_loop(kf)

    def triangulate_new(self, a, b):
        ua, ub = np.nonzero(a.mp < 0)[0], np.nonzero(b.mp < 0)[0]
        if len(ua) == 0 or len(ub) == 0:
            return 0
        m = match(a.f.desc[ua], b.f.desc[ub], max_dist=50, ratio=0.75)
        if len(m) < 2:
            return 0
        ia, ib = ua[m[:, 0]], ub[m[:, 1]]
        ra, rb = to_rays(a.f.xy[ia], self.K), to_rays(b.f.xy[ib], self.K)
        # epipolar check with the known relative pose
        Rab = a.R @ b.R.T
        tab = a.t - Rab @ b.t
        tx = np.array([[0, -tab[2], tab[1]], [tab[2], 0, -tab[0]], [-tab[1], tab[0], 0]])
        E = tx @ Rab                                      # x_a^T E x_b = 0
        ep = sampson(E, rb, ra) * self.K[0, 0] ** 2 < 4.0 * SCALE ** (2 * a.f.level[ia])
        if np.linalg.norm(tab) < 1e-6:
            return 0
        ia, ib, ra, rb = ia[ep], ib[ep], ra[ep], rb[ep]
        if len(ia) == 0:
            return 0
        X = triangulate(a.R, a.t, b.R, b.t, ra, rb)
        ua_, za = project(a.R, a.t, X, self.K)
        ub_, zb = project(b.R, b.t, X, self.K)
        ea = np.sum((ua_ - a.f.xy[ia]) ** 2, 1) * self.info(a.f.level[ia])
        eb = np.sum((ub_ - b.f.xy[ib]) ** 2, 1) * self.info(b.f.level[ib])
        par = parallax_deg(a.center, b.center, X)
        ok = (za > 0) & (zb > 0) & (ea < 5.991) & (eb < 5.991) & (par > 1.0)
        for i, j, x in zip(ia[ok], ib[ok], X[ok]):
            self.add_point(x, a.f.desc[i], [(a.idx, i), (b.idx, j)])
        return int(ok.sum())

    def gather(self, kf_ids, fixed_ids):
        """Observations of points seen by keyframes kf_ids (plus fixed keyframes that also see them)."""
        pts = set()
        for k in kf_ids:
            kf = self.kfs[k]
            pts.update(kf.mp[kf.mp >= 0].tolist())
        pts = np.array(sorted(p for p in pts if not self.pbad[p]), int)
        cams, cam, pt, uv, info, owner = {}, [], [], [], [], []
        for j, p in enumerate(pts):
            for k, f in self.pobs[p]:
                if k not in cams:
                    cams[k] = len(cams)
                cam.append(cams[k]); pt.append(j)
                uv.append(self.kfs[k].f.xy[f]); info.append(self.info(self.kfs[k].f.level[f])); owner.append((p, k, f))
        return pts, cams, np.array(cam), np.array(pt), np.array(uv), np.array(info), owner

    def local_ba(self, window=8, fix_first=False, iters=8, kf_ids=None):
        n = len(self.kfs)
        kf_ids = kf_ids if kf_ids is not None else list(range(max(0, n - window), n))
        pts, cams, cam, pt, uv, info, owner = self.gather(kf_ids, [])
        if len(pts) == 0:
            return
        order = sorted(cams, key=cams.get)
        Rs = np.stack([self.kfs[k].R for k in order])
        ts = np.stack([self.kfs[k].t for k in order])
        fixed = np.array([(k not in kf_ids) or k == 0 for k in order])
        if fixed.all():
            return
        Rs, ts, X, inl = bundle_adjust(Rs, ts, self.X[pts], cam, pt, uv, info, self.K, fixed, iters=iters)
        for k, R, t in zip(order, Rs, ts):
            self.kfs[k].R, self.kfs[k].t = R, t
        self.X[pts] = X
        # drop outlier observations; points left with fewer than two views are retired
        for (p, k, f), good in zip(owner, inl):
            if not good:
                if self.kfs[k].mp[f] == p:
                    self.kfs[k].mp[f] = -1
                self.pobs[p] = [o for o in self.pobs[p] if o != (k, f)]
        for p in pts:
            if len(self.pobs[p]) < 2:
                self.pbad[p] = True
                for k, f in self.pobs[p]:
                    if self.kfs[k].mp[f] == p:
                        self.kfs[k].mp[f] = -1
        if self.kfs:
            kl = self.kfs[-1]
            self.last = (kl.R, kl.t) if self.frames and self.frames[-1][0] == kl.frame else self.last

    # ------------------------------------------------------------------ loop closing
    def detect_loop(self, kf):
        k = kf.idx
        cands = range(0, k - 20)
        scores = []
        for c in cands:
            d = hamming(kf.finger, self.kfs[c].finger)
            scores.append(int((d.min(1) < 40).sum()))
        if not scores:
            return
        scores = np.array(scores)
        recent = [int((hamming(kf.finger, self.kfs[j].finger).min(1) < 40).sum()) for j in range(max(0, k - 3), k)]
        best = int(np.argmax(scores))
        if scores[best] < max(25, 0.6 * min(recent)):
            return
        cand = self.kfs[best]
        # 3D-3D matches between the two keyframes' map points
        fa = np.nonzero(kf.mp >= 0)[0]
        fb = np.nonzero(cand.mp >= 0)[0]
        m = match(kf.f.desc[fa], cand.f.desc[fb], max_dist=50, ratio=0.8)
        if len(m) < 30:
            return
        pa, pb = kf.mp[fa[m[:, 0]]], cand.mp[fb[m[:, 1]]]
        keep = pa != pb
        pa, pb = pa[keep], pb[keep]
        if len(pa) < 30:
            return
        depth = np.median(np.linalg.norm(self.X[pb] - cand.center, axis=1))
        G, inl = ransac_sim3(self.X[pa], self.X[pb], 0.05 * depth)
        if G is None or inl.sum() < 25:
            return
        s, Rg, tg = G
        if abs(np.log(s)) < 0.02 and np.linalg.norm(self.X[pa][inl] - self.X[pb][inl], axis=1).mean() < 0.02 * depth:
            return   # already consistent: nothing to correct
        self.log(f"loop: keyframe {k} (frame {kf.frame}) sees keyframe {best} (frame {cand.frame}); "
                 f"{int(inl.sum())} inlier points, scale correction {s:.3f}")
        self.close_loop(kf, cand, G)
        self.loops.append((kf.frame, cand.frame, int(inl.sum())))

    def close_loop(self, kf, cand, G):
        s, Rg, tg = G
        n = len(self.kfs)

        def sim(R, t, s=1.0):
            M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t
            return M

        S = [sim(k.R, k.t) for k in self.kfs]              # world -> camera, similarity form
        Ginv = np.linalg.inv(sim(Rg, tg, s))               # maps corrected world -> drifted world
        edges = []
        for i in range(1, n):
            for j in range(max(0, i - 3), i):
                edges.append((i, j, S[i] @ np.linalg.inv(S[j])))
        S_kf_corr = S[kf.idx] @ Ginv
        edges.append((kf.idx, cand.idx, S_kf_corr @ np.linalg.inv(S[cand.idx])))
        init = [s_.copy() for s_ in S]
        # start the closing keyframe at its corrected pose so the optimizer begins near the answer
        init[kf.idx] = S_kf_corr
        new = optimize_sim3(init, edges, fixed={0})
        for i, k in enumerate(self.kfs):
            sR = new[i][:3, :3]
            sc = np.cbrt(np.linalg.det(sR))
            k.R, k.t = sR / sc, new[i][:3, 3] / sc
        # move every point with its reference keyframe
        for p in range(len(self.X)):
            r = self.pref[p]
            xc = S[r][:3, :3] @ self.X[p] + S[r][:3, 3]          # in the reference camera, old map
            M = new[r]
            self.X[p] = np.linalg.solve(M[:3, :3], xc - M[:3, 3])
        kl = self.kfs[-1]
        self.last = (kl.R, kl.t)
        # merge the duplicated points seen on both sides of the loop, then refine everything
        self.global_ba(iters=10)

    def global_ba(self, iters=10):
        self.local_ba(kf_ids=list(range(len(self.kfs))), iters=iters)

    # ------------------------------------------------------------------ output
    def trajectory(self):
        """Camera-to-world poses of every tracked frame: (frame, R, centre)."""
        out = []
        for idx, k, Rrel, trel in self.frames:
            kf = self.kfs[k]
            R = Rrel @ kf.R
            t = Rrel @ kf.t + trel
            out.append((idx, R.T, -R.T @ t))
        return out
