"""
RealX3D loader.

Layout:
    <root>/<res>/<condition>/<scene>/{train,val,test}/0001.JPG ...
    <root>/<res>/<condition>/<scene>/transforms_{split}.json      frame list + intrinsics
    <root>/<res>/<condition>/<scene>/sparse/0/images.txt          COLMAP poses (source of GT poses)
    <root>/pointclouds/<scene>/{cull_pointcloud.ply, colmap2world.npy, depth/0001.png}

Splits: train = DEGRADED capture, val = CLEAN reference of the SAME viewpoints (verified: identical poses).

Conventions - VERIFIED with scripts/check_gt_alignment_v2.py on lowlight/Chocolate:
    - colmap2world.npy maps COLMAP -> laser-scan frame (Sim(3), scale ~0.367)
    - depth PNGs are uint16 MILLIMETRES of the laser frame, at full resolution (~7049x4681)
    - transforms_*.json poses are COLMAP re-centred/rescaled (Instant-NGP style), OpenGL axes.
      We therefore take GT poses from COLMAP and map them into the laser frame, so poses,
      depth (metres) and the laser scan all share ONE metric frame. ATE is in metres.
"""
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PIL import Image

# ---- Verified conventions (see header) ----
DEPTH_SCALE = 1000.0           # png value / 1000 = metres
POSES_IN_COLMAP_FRAME = False  # GT poses returned by load_sequence are already in the laser frame



@dataclass
class RealX3DSequence:
    condition: str
    scene: str
    split: str
    image_paths: List[str]
    c2w: np.ndarray                 # (N, 4, 4) camera-to-world, OpenCV axes, laser frame, metres
    K: np.ndarray                   # (3, 3) intrinsics at the image resolution on disk
    width: int
    height: int
    frame_names: List[str]          # e.g. ["0001", "0002", ...]
    depth_paths: List[Optional[str]] = field(default_factory=list)
    colmap2world: Optional[np.ndarray] = None   # (4, 4) COLMAP -> laser (already applied to c2w)

    @property
    def name(self) -> str:
        return f"{self.condition}__{self.scene}__{self.split}"

    @property
    def w2c(self) -> np.ndarray:
        return np.linalg.inv(self.c2w)

    def __len__(self):
        return len(self.image_paths)


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_colmap_poses(images_txt: str) -> dict:
    """{frame name without extension: 4x4 world-to-camera in the COLMAP frame (OpenCV axes)}."""
    with open(images_txt) as fh:
        lines = [l for l in fh if not l.startswith("#")]
    out = {}
    for i in range(0, len(lines) - 1, 2):          # image line, then its 2D-points line
        t = lines[i].split()
        if len(t) < 10:
            continue
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(np.array(list(map(float, t[1:5]))))
        w2c[:3, 3] = np.array(list(map(float, t[5:8])))
        out[os.path.splitext(os.path.basename(t[9]))[0]] = w2c
    return out


def colmap_to_laser_c2w(c2w_colmap: np.ndarray, colmap2world: np.ndarray) -> np.ndarray:
    """Map a COLMAP camera-to-world pose into the laser frame. colmap2world = s*R | t, so the
    camera centre goes through the full Sim(3) and the rotation through R only (stays orthonormal)."""
    s = np.cbrt(np.linalg.det(colmap2world[:3, :3]))
    R = colmap2world[:3, :3] / s
    out = np.eye(4)
    out[:3, :3] = R @ c2w_colmap[:3, :3]
    out[:3, 3] = colmap2world[:3, :3] @ c2w_colmap[:3, 3] + colmap2world[:3, 3]
    return out


def list_conditions(root: str, res: str = "data_4") -> List[str]:
    d = os.path.join(root, res)
    return sorted(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))


def list_scenes(root: str, condition: str, res: str = "data_4") -> List[str]:
    d = os.path.join(root, res, condition)
    return sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))


def scenes_by_condition(root: str, res: str = "data_4") -> dict:
    """{scene: [conditions it appears in]} - for picking scenes seen under many degradations."""
    out = {}
    for c in list_conditions(root, res):
        for s in list_scenes(root, c, res):
            out.setdefault(s, []).append(c)
    return out


def load_sequence(root: str, condition: str, scene: str, split: str = "train",
                  res: str = "data_4", max_frames: Optional[int] = None) -> RealX3DSequence:
    scene_dir = os.path.join(root, res, condition, scene)
    with open(os.path.join(scene_dir, f"transforms_{split}.json")) as fh:
        meta = json.load(fh)

    frames = sorted(meta["frames"], key=lambda f: f["file_path"])
    if max_frames is not None and len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in idx]

    image_paths, c2ws, names = [], [], []
    for f in frames:
        p = os.path.join(scene_dir, f["file_path"])
        if not os.path.splitext(p)[1]:            # some NeRF jsons omit the extension
            for e in (".JPG", ".jpg", ".png"):
                if os.path.exists(p + e):
                    p = p + e
                    break
        image_paths.append(p)
        names.append(os.path.splitext(os.path.basename(p))[0])

    gt_dir = os.path.join(root, "pointclouds", scene)
    colmap2world = np.load(os.path.join(gt_dir, "colmap2world.npy"))
    colmap_w2c = read_colmap_poses(os.path.join(scene_dir, "sparse", "0", "images.txt"))
    missing = [n for n in names if n not in colmap_w2c]
    if missing:
        raise KeyError(f"{condition}/{scene}: no COLMAP pose for frames {missing[:5]}")
    c2ws = [colmap_to_laser_c2w(np.linalg.inv(colmap_w2c[n]), colmap2world) for n in names]

    K = np.array([[meta["fl_x"], 0, meta["cx"]],
                  [0, meta["fl_y"], meta["cy"]],
                  [0, 0, 1]], dtype=np.float64)

    depth_paths = []
    for n in names:
        dp = os.path.join(gt_dir, "depth", n + ".png")
        depth_paths.append(dp if os.path.exists(dp) else None)

    return RealX3DSequence(
        condition=condition, scene=scene, split=split,
        image_paths=image_paths, c2w=np.stack(c2ws), K=K,
        width=int(meta["w"]), height=int(meta["h"]), frame_names=names,
        depth_paths=depth_paths, colmap2world=colmap2world,
    )


def load_gt_depth(path: str, out_hw: Optional[tuple] = None) -> np.ndarray:
    """Metric depth (H, W) float32, 0 = invalid. Optionally resized (nearest) to out_hw=(H, W)."""
    Image.MAX_IMAGE_PIXELS = None                      # GT depth maps are ~33 MP
    d = np.asarray(Image.open(path)).astype(np.float32) / DEPTH_SCALE
    if out_hw is not None and d.shape != tuple(out_hw):
        d = np.asarray(Image.fromarray(d).resize((out_hw[1], out_hw[0]), Image.NEAREST))
    return d


def load_gt_pointcloud(root: str, scene: str, max_points: int = 500_000, seed: int = 0) -> np.ndarray:
    """Laser-scan point cloud (M, 3) in the GT world frame, randomly subsampled."""
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(os.path.join(root, "pointclouds", scene, "cull_pointcloud.ply"))
    pts = np.asarray(pcd.points)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    return pts


def pose_frame_to_world(seq: RealX3DSequence) -> np.ndarray:
    """GT poses are already in the laser frame, so this is the identity (kept for compatibility)."""
    return np.eye(4)
