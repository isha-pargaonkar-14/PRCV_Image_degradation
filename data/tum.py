"""
TUM RGB-D loader (fr3 dynamic-object sequences), mirroring data/realx3d.py.

Usage:
    from data.tum import list_scenes, load_sequence, load_gt_depth
    seq = load_sequence(cfg["tum_root"], "fr3_walking_xyz", num_frames=30, stride=10)
    seq = load_sequence(cfg["tum_root"], "fr3_walking_xyz", condition="dynamic__haze_3",   # degraded frames
                        degraded_root=os.path.join(cfg["cache_root"], "degraded", "tum"))

Layout (each sequence's .tgz unpacked as-is into the root):
    <root>/rgbd_dataset_freiburg3_walking_xyz/
        rgb/<timestamp>.png        640x480 colour
        depth/<timestamp>.png      16-bit, registered to rgb, metres = value / 5000, 0 = invalid
        rgb.txt  depth.txt         "timestamp filename" per line, '#' comments
        groundtruth.txt            "timestamp tx ty tz qx qy qz qw" per line (mocap, ~100 Hz)

Conventions:
    - rgb frames are associated to depth and to groundtruth by nearest timestamp, greedily and
      one-to-one (same rule as TUM's associate.py), rejecting pairs further apart than max_dt seconds.
    - groundtruth gives the colour camera's optical centre pose in the mocap world: that is c2w,
      and the camera axes are already OpenCV (x right, y down, z forward), so no flip is applied.
    - fr3 images are pre-undistorted; K is the published fr3 calibration at 640x480.
    - subsampling: a contiguous window of `num_frames` associated frames at `stride` (default 30
      at stride 10, ~10 s of the 30 Hz video), because the full sequences are hundreds of frames long.
      DEFAULT_NUM_FRAMES / DEFAULT_STRIDE are the defaults the caching scripts use too.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from data.degraded import apply_condition, sequence_name
from data.subsample import contiguous_window, warn_if_short

DEPTH_SCALE = 5000.0
DEFAULT_NUM_FRAMES = 30       # contiguous window length ...
DEFAULT_STRIDE = 10           # ... at this stride: 30 frames span ~10 s (291 associated frames)
FR3_K = np.array([[535.4, 0.0, 320.1],
                  [0.0, 539.2, 247.6],
                  [0.0, 0.0, 1.0]])

# scene id -> folder name inside tum_root
SCENES = {
    f"fr3_{s}": f"rgbd_dataset_freiburg3_{s}"
    for s in ("walking_static", "walking_xyz", "walking_halfsphere", "walking_rpy",
              "sitting_static", "sitting_xyz")
}


@dataclass
class TUMSequence:
    scene: str
    image_paths: List[str]
    c2w: np.ndarray                 # (N, 4, 4) camera-to-world, OpenCV axes
    K: np.ndarray                   # (3, 3) intrinsics at the image resolution on disk
    width: int
    height: int
    frame_names: List[str]          # rgb filename stems, e.g. ["1341846313.553992", ...]
    frame_indices: np.ndarray       # (N,) int indices into the associated (rgb, depth, gt) list
    timestamps: np.ndarray          # (N,) float64 rgb timestamps, seconds
    depth_paths: List[Optional[str]] = field(default_factory=list)
    stride: int = 1
    split: str = "fr3"
    condition: str = "dynamic"     # cache `condition`; degraded variants: "dynamic__<degradation>_<severity>"
    degraded_dir: Optional[str] = None   # folder of the degraded frames (None = clean images)

    @property
    def name(self) -> str:
        """Cache name: the scene (clean), "<scene>__<condition>" for a degraded condition."""
        return sequence_name(self.scene, self.condition)

    @property
    def w2c(self) -> np.ndarray:
        return np.linalg.inv(self.c2w)

    def __len__(self):
        return len(self.image_paths)


def read_file_list(path: str) -> Dict[float, List[str]]:
    """TUM text file -> {timestamp: [remaining fields]}; skips comments and blank lines."""
    out = {}
    with open(path) as fh:
        for line in fh:
            parts = line.replace(",", " ").replace("\t", " ").split()
            if parts and not parts[0].startswith("#"):
                out[float(parts[0])] = parts[1:]
    return out


def associate(first: np.ndarray, second: np.ndarray, max_dt: float = 0.02) -> List[Tuple[int, int]]:
    """
    One-to-one nearest-timestamp matching, closest pairs first (TUM associate.py rule).
    first (A,), second (B,) timestamps -> [(i, j)] index pairs sorted by first[i].
    """
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    order = np.argsort(second)
    s_sorted = second[order]
    cands = []                                            # (|dt|, i, j) within max_dt
    lo = np.searchsorted(s_sorted, first - max_dt, side="left")
    hi = np.searchsorted(s_sorted, first + max_dt, side="right")
    for i in range(len(first)):
        for k in range(lo[i], hi[i]):
            dt = abs(first[i] - s_sorted[k])
            if dt < max_dt:
                cands.append((dt, i, int(order[k])))
    cands.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return sorted(pairs, key=lambda p: first[p[0]])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions in TUM order (qx, qy, qz, qw) -> (..., 3, 3) rotation matrices."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def pose_to_c2w(txyz_qxyzw: np.ndarray) -> np.ndarray:
    """(N, 7) [tx ty tz qx qy qz qw] -> (N, 4, 4) camera-to-world."""
    p = np.asarray(txyz_qxyzw, np.float64).reshape(-1, 7)
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = quat_to_rotmat(p[:, 3:])
    T[:, :3, 3] = p[:, :3]
    return T


def scene_dir(root: str, scene: str) -> str:
    """Accepts 'fr3_walking_xyz' or the full 'rgbd_dataset_freiburg3_walking_xyz'."""
    return os.path.join(root, SCENES.get(scene, scene))


def list_scenes(root: str) -> List[str]:
    """Supported scene ids present under root."""
    return [s for s, d in SCENES.items() if os.path.isdir(os.path.join(root, d))]


def load_sequence(root: str, scene: str, num_frames: Optional[int] = DEFAULT_NUM_FRAMES,
                  stride: int = DEFAULT_STRIDE, start: int = 0, max_dt: float = 0.02,
                  condition: Optional[str] = None, degraded_root: Optional[str] = None) -> TUMSequence:
    """condition / degraded_root: a degraded variant (scripts/make_degraded.py). The frames, GT poses
    and depth are the clean sequence's; only image_paths point to
    <degraded_root>/<scene>/<condition>/<frame>.png (degraded_root = <cache_root>/degraded/tum)."""
    d = scene_dir(root, scene)
    rgb = read_file_list(os.path.join(d, "rgb.txt"))
    dep = read_file_list(os.path.join(d, "depth.txt"))
    gt = read_file_list(os.path.join(d, "groundtruth.txt"))
    rgb_t, dep_t, gt_t = (np.array(sorted(x)) for x in (rgb, dep, gt))

    rgb_dep = dict(associate(rgb_t, dep_t, max_dt))
    rgb_gt = dict(associate(rgb_t, gt_t, max_dt))
    keep = [i for i in range(len(rgb_t)) if i in rgb_dep and i in rgb_gt]   # time order
    if not keep:
        raise ValueError(f"tum/{scene}: no rgb frame has both depth and groundtruth within {max_dt}s")

    idx = contiguous_window(len(keep), num_frames, stride, start)
    rows = [keep[k] for k in idx]

    image_paths = [os.path.join(d, rgb[rgb_t[i]][0]) for i in rows]
    depth_paths = [os.path.join(d, dep[dep_t[rgb_dep[i]]][0]) for i in rows]
    poses = np.array([[float(v) for v in gt[gt_t[rgb_gt[i]]][:7]] for i in rows])
    names = [os.path.splitext(os.path.basename(p))[0] for p in image_paths]
    width, height = Image.open(image_paths[0]).size
    warn_if_short(len(rows), f"tum/{scene}")

    seq = TUMSequence(
        scene=scene, image_paths=image_paths, c2w=pose_to_c2w(poses), K=FR3_K.copy(),
        width=int(width), height=int(height), frame_names=names, frame_indices=np.asarray(idx),
        timestamps=rgb_t[rows].astype(np.float64), depth_paths=depth_paths, stride=stride,
    )
    return apply_condition(seq, degraded_root, condition)


def load_gt_depth(path: str, out_hw: Optional[tuple] = None) -> np.ndarray:
    """Metric depth (H, W) float32, 0 = invalid. Optionally resized (nearest) to out_hw=(H, W)."""
    d = np.asarray(Image.open(path)).astype(np.float32) / DEPTH_SCALE
    if out_hw is not None and d.shape != tuple(out_hw):
        d = np.asarray(Image.fromarray(d).resize((out_hw[1], out_hw[0]), Image.NEAREST))
    return d
