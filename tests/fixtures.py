"""
Tiny synthetic Sintel / TUM / RealX3D trees for the tests (no real data needed).

Usage:
    from tests.fixtures import make_sintel, make_tum, make_realx3d
"""
import json
import os

import numpy as np
from PIL import Image

from data.sintel import TAG_FLOAT


def rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def write_cam(path, K, w2c34):
    with open(path, "wb") as fh:
        np.array([TAG_FLOAT], np.float32).tofile(fh)
        np.asarray(K, np.float64).tofile(fh)
        np.asarray(w2c34, np.float64).tofile(fh)


def write_dpt(path, depth):
    h, w = depth.shape
    with open(path, "wb") as fh:
        np.array([TAG_FLOAT], np.float32).tofile(fh)
        np.array([w, h], np.int32).tofile(fh)
        depth.astype(np.float32).tofile(fh)


def make_sintel(root, scene="alley_2", n=50, wh=(64, 28), vary_K=False, seed=0):
    """Returns {frame_name: (K, w2c34)} of what was written."""
    rng = np.random.default_rng(seed)
    w, h = wh
    dirs = {k: os.path.join(root, "training", k, scene) for k in ("final", "camdata_left", "depth")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    written = {}
    for i in range(1, n + 1):
        name = f"frame_{i:04d}"
        f = 30.0 + (i if vary_K else 0)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        w2c = np.hstack([rand_rot(rng), rng.normal(size=(3, 1))])
        write_cam(os.path.join(dirs["camdata_left"], name + ".cam"), K, w2c)
        depth = rng.uniform(1, 10, size=(h, w)).astype(np.float32)
        depth[0, 0] = 0.0
        depth[0, 1] = np.inf
        write_dpt(os.path.join(dirs["depth"], name + ".dpt"), depth)
        Image.new("RGB", (w, h)).save(os.path.join(dirs["final"], name + ".png"))
        written[name] = (K, w2c, depth)
    return written


def make_tum(root, folder="rgbd_dataset_freiburg3_walking_xyz", n_rgb=200, seed=0, gt_gap=None):
    """30 Hz rgb, depth jittered by <10 ms, 100 Hz groundtruth. gt_gap=(t0, t1) drops gt there."""
    rng = np.random.default_rng(seed)
    d = os.path.join(root, folder)
    os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(d, "depth"), exist_ok=True)
    t0 = 1341846313.0
    rgb_t = t0 + np.arange(n_rgb) / 30.0
    dep_t = rgb_t + rng.uniform(-0.009, 0.009, n_rgb)
    gt_t = np.arange(t0 - 1, rgb_t[-1] + 1, 0.01)
    if gt_gap is not None:
        gt_t = gt_t[(gt_t < gt_gap[0]) | (gt_t > gt_gap[1])]
    with open(os.path.join(d, "rgb.txt"), "w") as fh:
        fh.write("# color images\n# file: 'x.bag'\n# timestamp filename\n")
        for t in rgb_t:
            fh.write(f"{t:.6f} rgb/{t:.6f}.png\n")
            Image.new("RGB", (64, 48)).save(os.path.join(d, "rgb", f"{t:.6f}.png"))
    with open(os.path.join(d, "depth.txt"), "w") as fh:
        fh.write("# depth maps\n")
        for t in dep_t:
            fh.write(f"{t:.6f} depth/{t:.6f}.png\n")
            Image.fromarray(np.full((48, 64), 10000, np.uint16)).save(os.path.join(d, "depth", f"{t:.6f}.png"))
    gt = {}
    with open(os.path.join(d, "groundtruth.txt"), "w") as fh:
        fh.write("# ground truth trajectory\n# timestamp tx ty tz qx qy qz qw\n")
        for t in gt_t:
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            p = np.concatenate([rng.normal(size=3), q])
            gt[round(t, 4)] = p
            fh.write(f"{t:.4f} " + " ".join(f"{v:.6f}" for v in p) + "\n")
    return rgb_t, dep_t, gt


def make_realx3d(root, condition="lowlight", scene="Akikaze", n=50):
    d = os.path.join(root, "data_4", condition, scene)
    os.makedirs(os.path.join(d, "train"), exist_ok=True)
    frames = [{"file_path": f"train/{i:04d}.JPG", "transform_matrix": np.eye(4).tolist()}
              for i in range(1, n + 1)]
    with open(os.path.join(d, "transforms_train.json"), "w") as fh:
        json.dump({"fl_x": 1, "fl_y": 1, "cx": 0, "cy": 0, "w": 8, "h": 8, "frames": frames}, fh)
    # data/realx3d.py takes GT poses from COLMAP + colmap2world (identity poses / transform here)
    os.makedirs(os.path.join(d, "sparse", "0"), exist_ok=True)
    with open(os.path.join(d, "sparse", "0", "images.txt"), "w") as fh:
        fh.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i in range(1, n + 1):
            fh.write(f"{i} 1 0 0 0 0 0 0 1 {i:04d}.JPG\n\n")      # image line, then its (empty) points line
    os.makedirs(os.path.join(root, "pointclouds", scene), exist_ok=True)
    np.save(os.path.join(root, "pointclouds", scene, "colmap2world.npy"), np.eye(4))
