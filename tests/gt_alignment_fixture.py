"""
Synthetic static scene with known GT for the convention check (scripts/check_dynamic_gt_alignment.py):
two textured planes (an infinite back wall at world z = WALL_Z and a rectangle at z = CARD_Z), ray-cast
from a camera that translates in x, y, z and rotates about all three axes. Written in Sintel and TUM
on-disk formats, either in the loaders' convention or deliberately wrong.

Usage:
    from tests.gt_alignment_fixture import make_sintel_scene, make_tum_scene
"""
import os

import numpy as np
from PIL import Image

from data.sintel_masks import rigid_flow
from tests.fixtures import write_cam, write_dpt
from tests.sintel_motion_fixture import write_flo

WALL_Z, CARD_Z = 8.0, 4.0
CARD_X, CARD_Y = (-1.5, 0.4), (-1.0, 0.7)
GL_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
SINTEL_WH, SINTEL_K = (320, 136), np.array([[270.0, 0, 160], [0, 270.0, 68], [0, 0, 1]])
TUM_T0 = 1341846313.0


def rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def c2w_at(k):
    """(4,4) camera-to-world, OpenCV axes, at (possibly fractional) frame k."""
    T = np.eye(4)
    T[:3, :3] = rot(0.012 * k, -0.018 * k, 0.01 * k)
    T[:3, 3] = [0.04 * k, -0.03 * k, 0.05 * k]
    return T


def texture(P):
    """(..., 3) world points -> (..., 3) smooth RGB in [0, 1]."""
    x, y = P[..., 0], P[..., 1]
    tau = 2 * np.pi
    r = 0.5 + 0.2 * np.sin(tau * x / 0.6) * np.cos(tau * y / 0.8) + 0.15 * np.sin(tau * (x + y) / 1.1)
    g = 0.5 + 0.2 * np.cos(tau * y / 0.5 + 1) + 0.15 * np.sin(tau * x / 0.9)
    b = 0.5 + 0.25 * np.sin(tau * (x - y) / 0.7) + 0.1 * (P[..., 2] < WALL_Z - 1)   # card a bit bluer
    return np.clip(np.stack([r, g, b], -1), 0, 1)


def render(K, c2w, wh):
    """-> image (H,W,3) uint8, z-depth (H,W) float32 for the two-plane scene."""
    w, h = wh
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ c2w[:3, :3].T   # (H,W,3), cam z = 1
    C = c2w[:3, 3]
    t_wall = (WALL_Z - C[2]) / d[..., 2]
    t_card = (CARD_Z - C[2]) / d[..., 2]
    hit = C + t_card[..., None] * d
    on_card = ((t_card > 0) & (hit[..., 0] > CARD_X[0]) & (hit[..., 0] < CARD_X[1])
               & (hit[..., 1] > CARD_Y[0]) & (hit[..., 1] < CARD_Y[1]))
    t = np.where(on_card, t_card, t_wall)
    assert (t > 0).all()
    img = texture(C + t[..., None] * d)
    return (img * 255).round().astype(np.uint8), t.astype(np.float32)


def make_sintel_scene(root, scene="alley_2", n=12, wrong="none", depth_kind="z"):
    """wrong: "none" (.cam holds w2c, as Sintel does) or "inverted" (.cam holds c2w).
    depth_kind: "z" (.dpt holds z-depth, as the loader assumes) or "ray" (distance along the ray).
    Returns names."""
    dirs = {k: os.path.join(root, "training", k, scene) for k in ("final", "camdata_left", "depth", "flow")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    names, depths = [f"frame_{i:04d}" for i in range(1, n + 1)], []
    for k, name in enumerate(names):
        img, depth = render(SINTEL_K, c2w_at(k), SINTEL_WH)
        depths.append(depth)
        Image.fromarray(img).save(os.path.join(dirs["final"], name + ".png"))
        if depth_kind == "ray":                                  # z * |K^-1 [u, v, 1]|
            w, h = SINTEL_WH
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(SINTEL_K).T
            write_dpt(os.path.join(dirs["depth"], name + ".dpt"), depth * np.linalg.norm(rays, axis=-1))
        else:
            write_dpt(os.path.join(dirs["depth"], name + ".dpt"), depth)
        stored = c2w_at(k) if wrong == "inverted" else np.linalg.inv(c2w_at(k))
        write_cam(os.path.join(dirs["camdata_left"], name + ".cam"), SINTEL_K, stored[:3])
    for k, name in enumerate(names[:-1]):                       # GT flow = rigid flow (static scene)
        flow, _ = rigid_flow(depths[k], SINTEL_K, c2w_at(k), SINTEL_K, np.linalg.inv(c2w_at(k + 1)))
        write_flo(os.path.join(dirs["flow"], name + ".flo"), flow)
    return names


def make_tum_scene(root, folder="rgbd_dataset_freiburg3_walking_xyz", n=12, wrong="none", depth_scale=5000.0):
    """30 Hz rgb + depth (depth 1 ms after rgb), 100 Hz groundtruth offset by 3 ms from the rgb clock.
    wrong: "none" (groundtruth = c2w, OpenCV axes) or "opengl" (c2w with OpenGL camera axes).
    depth_scale: PNG value per metre (TUM: 5000)."""
    from scipy.spatial.transform import Rotation
    from data.tum import FR3_K

    d = os.path.join(root, folder)
    os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(d, "depth"), exist_ok=True)
    rgb_t = TUM_T0 + np.arange(n) / 30.0
    with open(os.path.join(d, "rgb.txt"), "w") as fr, open(os.path.join(d, "depth.txt"), "w") as fd:
        fr.write("# color images\n# timestamp filename\n")
        fd.write("# depth maps\n# timestamp filename\n")
        for k, t in enumerate(rgb_t):
            img, depth = render(FR3_K, c2w_at(k), (640, 480))
            Image.fromarray(img).save(os.path.join(d, "rgb", f"{t:.6f}.png"))
            Image.fromarray((depth * depth_scale).round().astype(np.uint16)).save(
                os.path.join(d, "depth", f"{t + 0.001:.6f}.png"))
            fr.write(f"{t:.6f} rgb/{t:.6f}.png\n")
            fd.write(f"{t + 0.001:.6f} depth/{t + 0.001:.6f}.png\n")
    with open(os.path.join(d, "groundtruth.txt"), "w") as fh:
        fh.write("# ground truth trajectory\n# timestamp tx ty tz qx qy qz qw\n")
        for t in np.arange(TUM_T0 - 0.5 + 0.003, rgb_t[-1] + 0.5, 0.01):
            T = c2w_at((t - TUM_T0) * 30.0)
            if wrong == "opengl":
                T = T @ GL_FLIP
            q = Rotation.from_matrix(T[:3, :3]).as_quat()           # (qx, qy, qz, qw)
            fh.write(f"{t:.4f} " + " ".join(f"{x:.7f}" for x in (*T[:3, 3], *q)) + "\n")
    return rgb_t
