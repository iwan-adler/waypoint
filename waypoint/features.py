"""ORB features from scratch: FAST-9 corners on an image pyramid, Harris
ranking, intensity-centroid orientation and steered BRIEF descriptors.
"""
import numpy as np

from .image import gaussian, resize

# Bresenham circle of radius 3, the 16 pixels FAST compares against
CIRCLE = np.array([(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
                   (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)])
PATCH = 15                       # half size of the descriptor / orientation patch
_rng = np.random.default_rng(42)
# 256 point pairs inside the patch, Gaussian around the centre as in BRIEF
PAIRS = np.clip(np.round(_rng.normal(scale=PATCH / 2.5, size=(256, 4))), -PATCH + 2, PATCH - 2).astype(int)


def fast(img, threshold=20):
    """FAST-9: a pixel is a corner if 9 contiguous circle pixels are all
    brighter than it + threshold, or all darker than it - threshold."""
    h, w = img.shape
    im = img.astype(np.int16)
    c = im[3:h - 3, 3:w - 3]
    ring = np.stack([im[3 + dy:h - 3 + dy, 3 + dx:w - 3 + dx] for dx, dy in CIRCLE])
    corner = np.zeros(c.shape, bool)
    for sign in (1, -1):
        m = (sign * (ring - c) > threshold)
        m = np.concatenate([m, m[:8]])           # wrap around the circle
        run = np.zeros(c.shape, np.int8)
        best = np.zeros(c.shape, np.int8)
        for i in range(24):
            run = np.where(m[i], run + 1, 0)
            best = np.maximum(best, run)
        corner |= best >= 9
    ys, xs = np.nonzero(corner)
    return xs + 3, ys + 3


def harris(img, xs, ys, k=0.04, r=3):
    """Harris corner response at the given pixels, from a (2r+1)^2 window."""
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2
    gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
    ixx, iyy, ixy = gx * gx, gy * gy, gx * gy
    out = np.zeros(len(xs))
    sxx = np.zeros(len(xs)); syy = np.zeros(len(xs)); sxy = np.zeros(len(xs))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy, xx = ys + dy, xs + dx
            sxx += ixx[yy, xx]; syy += iyy[yy, xx]; sxy += ixy[yy, xx]
    out = sxx * syy - sxy * sxy - k * (sxx + syy) ** 2
    return out


def grid_select(xs, ys, score, n, w, h, cells=(8, 6)):
    """Keep the strongest corners, spread over a grid so they cover the image."""
    if len(xs) == 0:
        return np.zeros(0, int)
    cx = np.minimum(xs * cells[0] // w, cells[0] - 1)
    cy = np.minimum(ys * cells[1] // h, cells[1] - 1)
    cell = cy * cells[0] + cx
    order = np.lexsort((-score, cell))
    rank = np.zeros(len(xs), int)
    sc = cell[order]
    starts = np.r_[0, np.nonzero(np.diff(sc))[0] + 1]
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(sc)
        rank[order[s:e]] = np.arange(e - s)
    per_cell = max(1, n // (cells[0] * cells[1]))
    keep = np.nonzero(rank < per_cell)[0]
    if len(keep) < n:
        # top up with the next best anywhere
        rest = np.setdiff1d(np.arange(len(xs)), keep)
        rest = rest[np.argsort(-score[rest])][: n - len(keep)]
        keep = np.r_[keep, rest]
    return keep


def nms(xs, ys, score, shape, radius=3):
    """Non-maximum suppression in a (2r+1)^2 neighbourhood."""
    m = np.full(shape, -np.inf)
    m[ys, xs] = score
    p = np.pad(m, radius, constant_values=-np.inf)
    h, w = shape
    best = np.full(shape, -np.inf)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            best = np.maximum(best, p[dy:dy + h, dx:dx + w])
    keep = m[ys, xs] >= best[ys, xs]
    return keep


def orientation(img, xs, ys, r=PATCH):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx ** 2 + yy ** 2 <= r * r
    oy, ox = yy[disk], xx[disk]
    vals = img[ys[:, None] + oy[None], xs[:, None] + ox[None]]
    return np.arctan2((vals * oy).sum(1), (vals * ox).sum(1))


def describe(smooth, xs, ys, angle):
    """Steered BRIEF: compare 256 rotated point pairs, pack into 32 bytes."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    def rot(px, py):
        return (np.round(c * px - s * py).astype(int), np.round(s * px + c * py).astype(int))
    ax, ay = rot(PAIRS[:, 0], PAIRS[:, 1])
    bx, by = rot(PAIRS[:, 2], PAIRS[:, 3])
    va = smooth[ys[:, None] + ay, xs[:, None] + ax]
    vb = smooth[ys[:, None] + by, xs[:, None] + bx]
    return np.packbits(va < vb, axis=1)


class Features:
    """Keypoints (pixel coordinates in the full image), pyramid level, angle, descriptors."""

    def __init__(self, xy, level, angle, desc):
        self.xy, self.level, self.angle, self.desc = xy, level, angle, desc

    def __len__(self):
        return len(self.xy)


def orb(img, n=1500, levels=4, scale=1.3, threshold=20):
    img = img.astype(np.float32)
    h0, w0 = img.shape
    out_xy, out_lv, out_ang, out_desc = [], [], [], []
    per_level = [n * (1 / scale ** (2 * l)) for l in range(levels)]
    per_level = [int(round(n * p / sum(per_level))) for p in per_level]
    level_img = img
    for lv in range(levels):
        if lv:
            level_img = resize(img, scale ** lv)
        h, w = level_img.shape
        xs, ys = fast(level_img.astype(np.uint8), threshold)
        if len(xs) < 2 * per_level[lv]:
            # low-texture view: lower the threshold rather than starve the tracker
            xs, ys = fast(level_img.astype(np.uint8), max(6, threshold // 3))
        border = PATCH + 3
        ok = (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border)
        xs, ys = xs[ok], ys[ok]
        if len(xs) == 0:
            continue
        sc = harris(level_img, xs, ys)
        keep = nms(xs, ys, sc, level_img.shape)
        xs, ys, sc = xs[keep], ys[keep], sc[keep]
        sel = grid_select(xs, ys, sc, per_level[lv], w, h)
        xs, ys = xs[sel], ys[sel]
        smooth = gaussian(level_img, 1.6)
        ang = orientation(level_img, xs, ys)
        out_desc.append(describe(smooth, xs, ys, ang))
        f = scale ** lv
        out_xy.append(np.stack([xs * f + (f - 1) / 2, ys * f + (f - 1) / 2], 1))
        out_lv.append(np.full(len(xs), lv))
        out_ang.append(ang)
    if not out_xy:
        return Features(np.zeros((0, 2)), np.zeros(0, int), np.zeros(0), np.zeros((0, 32), np.uint8))
    return Features(np.concatenate(out_xy), np.concatenate(out_lv), np.concatenate(out_ang), np.concatenate(out_desc))


_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def hamming(a, b):
    """All-pairs Hamming distances between descriptor sets a (n x 32) and b (m x 32)."""
    d = np.zeros((len(a), len(b)), np.int32)
    for k in range(a.shape[1]):
        d += _POP[a[:, k, None] ^ b[None, :, k]]
    return d


def match(a, b, max_dist=64, ratio=0.8, mutual=True):
    """Indices (i, j) of matches between descriptor sets, with ratio and mutual tests."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((0, 2), int)
    d = hamming(a, b)
    j = np.argmin(d, 1)
    best = d[np.arange(len(a)), j]
    d2 = d.copy()
    d2[np.arange(len(a)), j] = 1 << 20
    second = d2.min(1) if d.shape[1] > 1 else np.full(len(a), 1 << 20)
    ok = (best <= max_dist) & (best < ratio * second)
    if mutual:
        ok &= np.argmin(d, 0)[j] == np.arange(len(a))
    i = np.nonzero(ok)[0]
    return np.stack([i, j[i]], 1)
