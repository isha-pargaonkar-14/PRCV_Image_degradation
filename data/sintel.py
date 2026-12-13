"""
MPI Sintel loader (training split, final pass by default), mirroring data/realx3d.py.

Usage:
    from data.sintel import list_scenes, load_sequence, load_gt_depth
    seq = load_sequence(cfg["sintel_root"], "alley_2", max_frames=30)
    seq = load_sequence(cfg["sintel_root"], "alley_2", condition="dynamic__haze_3",      # degraded frames
                        degraded_root=os.path.join(cfg["cache_root"], "degraded", "sintel"))

Layout (MPI-Sintel-complete + MPI-Sintel-depth-training unzipped into the same root):
    <root>/training/final/<scene>/frame_0001.png ...        RGB, 1024x436
    <root>/training/clean/<scene>/...                         (other pass, optional)
    <root>/training/camdata_left/<scene>/frame_0001.cam       intrinsics M (3x3) + extrinsics N (3x4)
    <root>/training/depth/<scene>/frame_0001.dpt              float32 depth along the camera z axis

Conventions:
    - .cam N is world-to-camera [R|t] with OpenCV axes (x right, y down, z forward); we store its
      inverse as c2w. No axis flip is needed (same convention MonST3R/CUT3R evaluation use).
    - .cam M is the pinhole K at the on-disk image resolution. It is stored per frame (Ks); K is
      frame 0's, and we warn if the focal length changes within the kept frames.
    - .dpt depth is in Sintel's scene units (not metres); 0 / non-finite = invalid.
"""
import os
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PIL import Image

from data.degraded import apply_condition, sequence_name
from data.subsample import evenly_spaced_indices, warn_if_short

TAG_FLOAT = 202021.25   # magic number at the start of every .cam / .dpt file


@dataclass
class SintelSequence:
    scene: str
    image_paths: List[str]
    c2w: np.ndarray                 # (N, 4, 4) camera-to-world, OpenCV axes
    K: np.ndarray                   # (3, 3) intrinsics of frame 0 at the image resolution on disk
    Ks: np.ndarray                  # (N, 3, 3) per-frame intrinsics (Sintel stores one per frame)
    width: int
    height: int
    frame_names: List[str]          # e.g. ["frame_0001", "frame_0003", ...]
    frame_indices: np.ndarray       # (N,) int indices into the full sorted sequence
    depth_paths: List[Optional[str]] = field(default_factory=list)
    pass_name: str = "final"
    split: str = "training"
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


def read_cam(path: str):
    """.cam -> (K (3, 3), w2c (3, 4)), both float64."""
    with open(path, "rb") as fh:
        tag = np.fromfile(fh, np.float32, 1)
        if tag.size == 0 or tag[0] != np.float32(TAG_FLOAT):
            raise ValueError(f"{path}: not a Sintel .cam file")
        M = np.fromfile(fh, np.float64, 9).reshape(3, 3)
        N = np.fromfile(fh, np.float64, 12).reshape(3, 4)
    return M, N


def read_dpt(path: str) -> np.ndarray:
    """.dpt -> (H, W) float32 raw depth."""
    with open(path, "rb") as fh:
        tag = np.fromfile(fh, np.float32, 1)
        if tag.size == 0 or tag[0] != np.float32(TAG_FLOAT):
            raise ValueError(f"{path}: not a Sintel .dpt file")
        w, h = (int(v) for v in np.fromfile(fh, np.int32, 2))
        d = np.fromfile(fh, np.float32, w * h)
    if d.size != w * h:
        raise ValueError(f"{path}: expected {w * h} depth values, got {d.size}")
    return d.reshape(h, w)


def list_scenes(root: str, pass_name: str = "final", split: str = "training") -> List[str]:
    d = os.path.join(root, split, pass_name)
    return sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))


def load_sequence(root: str, scene: str, pass_name: str = "final", split: str = "training",
                  max_frames: Optional[int] = 30, condition: Optional[str] = None,
                  degraded_root: Optional[str] = None) -> SintelSequence:
    """condition / degraded_root: a degraded variant (scripts/make_degraded.py). The frames, GT poses,
    intrinsics and depth are the clean sequence's; only image_paths point to
    <degraded_root>/<scene>/<condition>/<frame>.png (degraded_root = <cache_root>/degraded/sintel)."""
    img_dir = os.path.join(root, split, pass_name, scene)
    cam_dir = os.path.join(root, split, "camdata_left", scene)
    dpt_dir = os.path.join(root, split, "depth", scene)

    names = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    if not names:
        raise FileNotFoundError(f"no frames in {img_dir}")
    idx = evenly_spaced_indices(len(names), max_frames)
    names = [names[i] for i in idx]

    Ks, c2ws, depth_paths = [], [], []
    for n in names:
        M, N = read_cam(os.path.join(cam_dir, n + ".cam"))
        w2c = np.eye(4)
        w2c[:3, :4] = N
        Ks.append(M)
        c2ws.append(np.linalg.inv(w2c))
        dp = os.path.join(dpt_dir, n + ".dpt")
        depth_paths.append(dp if os.path.exists(dp) else None)
    Ks = np.stack(Ks)
    if not np.allclose(Ks, Ks[0]):
        warnings.warn(f"sintel/{scene}: intrinsics vary across frames; K is frame 0's, see Ks", stacklevel=2)

    image_paths = [os.path.join(img_dir, n + ".png") for n in names]
    width, height = Image.open(image_paths[0]).size
    warn_if_short(len(names), f"sintel/{scene}")

    seq = SintelSequence(
        scene=scene, image_paths=image_paths, c2w=np.stack(c2ws), K=Ks[0].copy(), Ks=Ks,
        width=int(width), height=int(height), frame_names=names, frame_indices=idx,
        depth_paths=depth_paths, pass_name=pass_name, split=split,
    )
    return apply_condition(seq, degraded_root, condition)


def load_gt_depth(path: str, out_hw: Optional[tuple] = None) -> np.ndarray:
    """Depth (H, W) float32 in Sintel units, 0 = invalid. Optionally resized (nearest) to out_hw=(H, W)."""
    d = read_dpt(path)
    d = np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)
    if out_hw is not None and d.shape != tuple(out_hw):
        d = np.asarray(Image.fromarray(d).resize((out_hw[1], out_hw[0]), Image.NEAREST))
    return d
