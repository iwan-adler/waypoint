"""Sim(3) pose-graph optimisation for loop closure.

Each keyframe is a similarity transform S_i (world -> camera, 4x4 with sR).
Each edge (i, j, M_ij) says S_i S_j^-1 should equal M_ij. Monocular SLAM
drifts in scale as well as in position and rotation, which is why the graph
is over similarities rather than rigid transforms. Solved with
Levenberg-Marquardt; Jacobians by central differences (7 parameters per node).
"""
import numpy as np

from .se3 import exp_so3, log_so3


def sim_exp(d):
    M = np.eye(4)
    M[:3, :3] = np.exp(d[6]) * exp_so3(d[:3])
    M[:3, 3] = d[3:6]
    return M


def sim_log(M):
    sR = M[:3, :3]
    s = np.cbrt(np.linalg.det(sR))
    return np.r_[log_so3(sR / s), M[:3, 3], np.log(s)]


def edge_residual(Si, Sj, Mij):
    return sim_log(Mij @ Sj @ np.linalg.inv(Si))


def optimize_sim3(S, edges, fixed=frozenset(), iters=20, loop_weight=1.0):
    S = [s.copy() for s in S]
    n = len(S)
    var = {}
    for i in range(n):
        if i not in fixed:
            var[i] = len(var)
    nv = len(var)
    lam = 1e-4
    eps = 1e-6

    def total(S):
        return sum(np.sum(edge_residual(S[i], S[j], M) ** 2) for i, j, M in edges)

    cur = total(S)
    for _ in range(iters):
        H = np.zeros((7 * nv, 7 * nv))
        g = np.zeros(7 * nv)
        for i, j, M in edges:
            r = edge_residual(S[i], S[j], M)
            J = {}
            for node in (i, j):
                if node not in var:
                    continue
                Jn = np.zeros((7, 7))
                for k in range(7):
                    d = np.zeros(7); d[k] = eps
                    Sp = list(S); Sp[node] = sim_exp(d) @ S[node]
                    Sm = list(S); Sm[node] = sim_exp(-d) @ S[node]
                    Jn[:, k] = (edge_residual(Sp[i], Sp[j], M) - edge_residual(Sm[i], Sm[j], M)) / (2 * eps)
                J[node] = Jn
            for a, Ja in J.items():
                ia = 7 * var[a]
                g[ia:ia + 7] += Ja.T @ r
                for b, Jb in J.items():
                    ib = 7 * var[b]
                    H[ia:ia + 7, ib:ib + 7] += Ja.T @ Jb
        while True:
            dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            Sn = list(S)
            for node, v in var.items():
                Sn[node] = sim_exp(dx[7 * v:7 * v + 7]) @ S[node]
            new = total(Sn)
            if new < cur:
                S, cur = Sn, new
                lam = max(lam / 5, 1e-9)
                break
            lam *= 10
            if lam > 1e6:
                return S
        if np.linalg.norm(dx) < 1e-9:
            break
    return S
