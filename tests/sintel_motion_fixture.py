"""
Synthetic Sintel scene with known camera motion and one moving square (for the mask tests).

Usage:
    from tests.sintel_motion_fixture import make_sintel_motion
"""
import os

import numpy as np
from PIL import Image

from data.sintel import TAG_FLOAT
from tests.fixtures import write_cam, write_dpt

W, H, F, DEPTH, TX = 64, 28, 30.0, 5.0, 0.5
ROWS, COLS = slice(8, 20), slice(16, 32)      # the moving square, native pixels
OBJ_DU = 4.0                                    # its extra flow (px) on top of the rigid flow


def write_flo(path, flow):
    h, w, _ = flow.shape
    with open(path, "wb") as fh:
        np.array([TAG_FLOAT], np.float32).tofile(fh)
        np.array([w, h], np.int32).tofile(fh)
        flow.astype(np.float32).tofile(fh)


def make_sintel_motion(root, scene="alley_2", n=5, occlude=None, static_frames=(), obj_du=OBJ_DU, tx=TX):
    """Camera translates +tx along x per frame, constant depth -> analytic rigid flow -F*tx/DEPTH
    in u. Pixels in ROWS x COLS also move obj_du px (except in `static_frames`); obj_du = F*tx/DEPTH
    makes the square move WITH the camera (GT flow 0 there: co-moving). `occlude`:
    (rows, cols) slice pair written to occlusions/ for every frame. Returns frame names."""
    dirs = {k: os.path.join(root, "training", k, scene)
            for k in ("final", "camdata_left", "depth", "flow", "occlusions")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    names = [f"frame_{i:04d}" for i in range(1, n + 1)]
    for i, name in enumerate(names):
        w2c = np.hstack([np.eye(3), [[-tx * i], [0], [0]]])            # centre at (tx*i, 0, 0)
        write_cam(os.path.join(dirs["camdata_left"], name + ".cam"), K, w2c)
        write_dpt(os.path.join(dirs["depth"], name + ".dpt"), np.full((H, W), DEPTH, np.float32))
        Image.new("RGB", (W, H)).save(os.path.join(dirs["final"], name + ".png"))
        occ = np.zeros((H, W), np.uint8)
        if occlude is not None:
            occ[occlude] = 255
        Image.fromarray(occ).save(os.path.join(dirs["occlusions"], name + ".png"))
        if i == n - 1:
            continue                                                    # Sintel: no flow for the last frame
        flow = np.zeros((H, W, 2), np.float32)
        flow[..., 0] = -F * tx / DEPTH
        if i not in static_frames:
            flow[ROWS, COLS, 0] += obj_du
        write_flo(os.path.join(dirs["flow"], name + ".flo"), flow)
    return names
