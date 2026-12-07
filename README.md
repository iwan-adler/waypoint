# waypoint

**Visual SLAM from a single moving camera, written from scratch in NumPy.**
Give it a phone video and it works out where the camera went and builds a 3D
map of what it saw. When the camera comes back to a place it has already seen,
it recognises it and corrects the drift that built up along the way.

No OpenCV and no SLAM libraries. The feature detector, descriptor matching,
two-view geometry, bundle adjustment, place recognition and pose-graph
optimiser are all in this repository (about 1,300 lines).

![trajectory and map](docs/trajectory.png)

*Left: the camera walks a 14.8 m loop around a room. Without loop closure the
estimate drifts, mostly in scale, which a single camera cannot observe
directly (red). With loop closure the error drops 10× (blue). Right: the
11,000-point map lines up with the true walls and furniture (grey outlines).*

## Results

On the 600-frame test sequence (640×480):

| | no loop closure | with loop closure |
|---|---|---|
| frames tracked | 592 / 600 (first 8 used to initialise) | 592 / 600 |
| tracking failures | 0 | 0 |
| keyframes / map points | 55 / 11,430 | 55 / 11,394 |
| trajectory error (RMS, after similarity alignment) | 1.39 m | **0.14 m** |
| as % of the 14.8 m path | 9.4 % | **0.96 %** |
| speed (pure Python/NumPy, 4-vCPU VM) | 3.0 frames/s | 2.0 frames/s |

The first loop detection (frame 546 recognising frame 17) applies a **scale
correction of 5.96**: by the end of the loop the map had shrunk about 6×.
Monocular SLAM cannot see absolute scale, so it drifts, and correcting it needs
a pose graph over similarity transforms rather than rigid ones.

## How it works

```
frame ─► ORB features ─► track against local map ─► keyframe? ─► triangulate new points
                                                         │          └► local bundle adjustment
                                                         └► loop? ─► Sim(3) RANSAC ─► pose graph ─► global BA
```

**Features** (`features.py`). FAST-9 corners on a 4-level image pyramid,
ranked by Harris response and spread over a grid so they cover the image.
Orientation comes from the intensity centroid, and descriptors are steered
256-bit BRIEF, which together make ORB. Matching uses Hamming distance with a
ratio test and a mutual-best check. In low-texture views the FAST threshold
drops automatically.

**Initialisation** (`geometry.py`). Once two frames have enough parallax, an
essential matrix is estimated with RANSAC (8-point, Sampson error) and
decomposed into the four possible poses. The one that puts the most points in
front of both cameras wins. Points are triangulated (linear DLT), filtered by
parallax, and the map is scaled to a median depth of 1.

**Tracking** (`slam.py`). Map points from the last 10 keyframes are projected
into the new frame and matched to nearby features by descriptor. A pose-only
optimisation (Gauss–Newton, Huber loss, outliers rejected at χ² 95 %) then
solves for the camera. If too few points match, the search radius widens.

**Mapping.** A new keyframe is added when tracking quality drops. Its
unmatched features are matched against the 5 previous keyframes, checked
against the epipolar constraint, triangulated and checked again for
reprojection error, depth and parallax.

**Bundle adjustment** (`ba.py`). Levenberg–Marquardt over the last 8
keyframes and every point they see, with a Huber loss. It uses the Schur
complement, as real BA solvers do: the point blocks are 3×3 and are
eliminated in closed form, which leaves a small dense system in the camera
poses. Older keyframes that see the same points stay fixed and anchor the
solution.

**Loop closing** (`slam.py`, `posegraph.py`). Each keyframe keeps a
fingerprint of 250 descriptors. A new keyframe compares its fingerprint
against all keyframes older than 20, and a candidate must beat how similar the
current keyframe is to its own recent neighbours. Candidates are verified
geometrically: map points matched between the two keyframes give 3D-3D pairs,
and RANSAC fits a **similarity** transform (rotation, translation and scale,
using Umeyama). If enough points agree, the keyframes form a pose graph over
Sim(3) with neighbour edges plus the loop edge. Levenberg–Marquardt
distributes the correction around the loop, map points move with their
keyframes, and a global bundle adjustment finishes the job.

## Ground truth: the test room

Public SLAM datasets could not be downloaded from the build machine, so
`waypoint/render.py` ray-traces its own sequence, which comes with exact ground
truth: a furnished room (walls, floor, ceiling, a table, a cupboard, a crate, a
shelf) with a unique texture on every surface, seen from a camera that walks
around the table looking left and right, with sensor noise.

```
python -m waypoint.render data/room --frames 600      # ~20 min, writes frames + groundtruth.txt
python -m waypoint.run data/room --out results/room
python -m waypoint.run data/room --no-loop --out results/room_noloop
python tools/plot.py
```

A lesson from building it: the first version reused 8 textures across 30
surfaces. Tracking kept failing, because a wall and a box face with the same
pattern looked like one surface seen from two places. A second failure came
from the constant-velocity motion model. When one distant wall fills the view,
the pose is barely constrained along a rotation/translation trade-off, and
the velocity term kept pushing the estimate down that valley until tracking
diverged. Tracking now searches around the previous pose instead (see the
comment in `Slam.track`).

## Your own video

```
python -m waypoint.run my_walk.mp4 --fov 70 --out results/mine
```

Frames are extracted with ffmpeg and scaled to 640 px wide. Without a
calibration the focal length comes from the horizontal field of view (most
phone main cameras are around 65 to 75°). Walk slowly, keep textured surfaces
in view, and end where you started to get a loop closure. The output has the
trajectory, the point cloud, and a JSON summary.

## Tests

```
python -m pytest tests
```

The unit tests check rotations, the PNG codec, essential-matrix recovery with
10 % outliers, triangulation, bundle adjustment with gross outliers, pose-only
refinement, Sim(3) RANSAC, a pose graph that removes injected scale drift, and
that ORB finds the same points in a shifted image.

## Limitations

* **Slow.** 2 to 3 frames per second in NumPy. The heavy parts are
  descriptor matching and BA bookkeeping, which a compiled language would make
  real-time.
* **No relocalisation.** If tracking is lost it stays lost; ORB-SLAM recovers
  with bag-of-words place recognition plus PnP.
* **Evaluated on a synthetic sequence.** Real footage adds motion blur, rolling
  shutter, auto-exposure and lens distortion, none of which are modelled. The
  video path works, but there is no benchmark number for real phone footage.
* **Loop detection is brute force** over fingerprints, which is linear in the
  number of keyframes. A vocabulary tree would scale.
