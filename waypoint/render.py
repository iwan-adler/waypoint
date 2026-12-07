"""A synthetic test sequence with exact ground truth.

Ray-casts a furnished room (textured walls, floor, ceiling and a few boxes)
from a camera that walks a loop around it and returns to where it started, so
both drift and loop closure can be measured. Textures are layered random
"posters" and noise, which gives the corner detector real structure to find.

    python -m waypoint.render out_dir [--frames 600]

Writes out_dir/frames/000000.png ..., out_dir/groundtruth.txt (t x y z qx qy qz qw,
camera-to-world) and out_dir/camera.txt (fx fy cx cy width height).
"""
import argparse
import os

import numpy as np

from .image import save_png
from .se3 import rot_to_quat

W, H = 640, 480
FX = FY = 500.0
CX, CY = W / 2 - 0.5, H / 2 - 0.5


def texture(rng, size=1024):
    """Grey-level texture: big soft blobs, mid-size posters, small high-contrast marks, fine noise."""
    t = np.zeros((size, size), np.float32)
    # low-frequency shading
    k = rng.normal(size=(8, 8)).astype(np.float32)
    t += np.kron(k, np.ones((size // 8, size // 8), np.float32)) * 0.08
    for count, smin, smax in ((60, 60, 220), (400, 10, 60), (1500, 3, 12)):
        for _ in range(count):
            w, h = rng.integers(smin, smax, 2)
            x, y = rng.integers(0, size - w), rng.integers(0, size - h)
            if rng.random() < 0.5:
                t[y:y + h, x:x + w] = rng.random()
            else:
                yy, xx = np.ogrid[:h, :w]
                m = ((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2 < 1
                t[y:y + h, x:x + w][m] = rng.random()
    t += rng.normal(scale=0.02, size=t.shape).astype(np.float32)
    return np.clip(t, 0, 1)


class Scene:
    """Axis-aligned boxes; the room is a box seen from the inside."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.room = (np.array([-5.0, -3.0, 0.0]), np.array([5.0, 3.0, 3.0]))
        self.boxes = [
            (np.array([-1.2, -0.6, 0.0]), np.array([1.2, 0.6, 1.1])),     # table in the middle
            (np.array([-4.9, 1.8, 0.0]), np.array([-3.6, 2.9, 2.2])),     # cupboard
            (np.array([3.4, -2.9, 0.0]), np.array([4.9, -1.9, 0.9])),     # crate
            (np.array([0.5, 2.4, 0.0]), np.array([1.3, 2.9, 1.8])),       # shelf
        ]
        # every face gets its own texture, so no two surfaces look alike
        self.textures = [texture(rng) for _ in range(6 * (1 + len(self.boxes)))]

    def render(self, R, t, ss=2, pixels=None):
        """Image seen by a camera with orientation R and position t (camera-to-world).
        With `pixels` (n x 2), return the world points those pixels see instead."""
        u, v = np.meshgrid((np.arange(W * ss) + 0.5) / ss - 0.5, (np.arange(H * ss) + 0.5) / ss - 0.5)
        if pixels is not None:
            u, v = pixels[:, 0], pixels[:, 1]
        d = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u)], -1) @ R.T
        o = t
        best = np.full(u.shape, np.inf)
        val = np.zeros(u.shape, np.float32)
        surfaces = [(self.room, True)] + [(b, False) for b in self.boxes]
        for si, ((lo, hi), inside) in enumerate(surfaces):
            for axis in range(3):
                for side, plane in ((0, lo[axis]), (1, hi[axis])):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        s = (plane - o[axis]) / d[..., axis]
                    p = o + d * s[..., None]
                    a1, a2 = [i for i in range(3) if i != axis]
                    ok = (s > 1e-3) & (s < best)
                    ok &= (p[..., a1] >= lo[a1] - 1e-6) & (p[..., a1] <= hi[a1] + 1e-6)
                    ok &= (p[..., a2] >= lo[a2] - 1e-6) & (p[..., a2] <= hi[a2] + 1e-6)
                    if not ok.any():
                        continue
                    tex = self.textures[si * 6 + axis * 2 + side]
                    n = tex.shape[0]
                    scale = 100.0  # texels per metre: a 10 m wall fits in one 1024 texture, nothing repeats
                    tx = (p[..., a1][ok] * scale) % n
                    ty = (p[..., a2][ok] * scale) % n
                    shade = 0.75 + 0.25 * abs(np.cos(axis + side + si))
                    val[ok] = bilinear(tex, tx, ty) * shade
                    best[ok] = s[ok]
        if pixels is not None:
            return o + d * best[..., None]
        img = val.reshape(H, ss, W, ss).mean((1, 3))
        return img


def bilinear(t, x, y):
    n = t.shape[0]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    x0, y0, x1, y1 = x0 % n, y0 % n, (x0 + 1) % n, (y0 + 1) % n
    return ((t[y0, x0] * (1 - fx) + t[y0, x1] * fx) * (1 - fy) + (t[y1, x0] * (1 - fx) + t[y1, x1] * fx) * fy)


def look_at(pos, target, up=np.array([0.0, 0.0, 1.0])):
    """Camera-to-world rotation: camera z forward, x right, y down."""
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def trajectory(n):
    """A walk around the table at eye height, looking outward-ish and around, ending where it began."""
    poses = []
    for i in range(n):
        a = 2 * np.pi * i / n
        pos = np.array([2.9 * np.cos(a), 1.7 * np.sin(a), 1.5 + 0.08 * np.sin(5 * a)])
        # look ahead along the path and swing the view left and right
        ahead = np.array([-np.sin(a), np.cos(a) * 0.6, 0.0])
        out = np.array([np.cos(a), np.sin(a), 0.0])
        sway = 0.6 + 0.5 * np.sin(3 * a)
        target = pos + 2.0 * (ahead + sway * out) + np.array([0, 0, -0.25])
        poses.append((look_at(pos, target), pos))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--noise", type=float, default=0.01)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    scene = Scene()
    rng = np.random.default_rng(1)
    with open(os.path.join(a.out, "groundtruth.txt"), "w") as gt:
        for i, (R, t) in enumerate(trajectory(a.frames)):
            img = scene.render(R, t) + rng.normal(scale=a.noise, size=(H, W))
            save_png(os.path.join(a.out, "frames", f"{i:06d}.png"), np.clip(img * 255, 0, 255).astype(np.uint8))
            q = rot_to_quat(R)
            gt.write(f"{i / 30:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
            if i % 50 == 0:
                print(f"frame {i}/{a.frames}", flush=True)
    with open(os.path.join(a.out, "camera.txt"), "w") as f:
        f.write(f"{FX} {FY} {CX} {CY} {W} {H}\n")


if __name__ == "__main__":
    main()
