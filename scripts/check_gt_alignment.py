"""
Verify RealX3D conventions by projecting the laser-scan point cloud into GT depth maps.
Tests 4 hypotheses (OpenGL vs OpenCV poses x poses in COLMAP frame vs world frame) and reports
which one makes the projected points line up with the depth PNG, plus the depth PNG scale.

Usage (from repo root):
    python scripts/check_gt_alignment.py --root C:/path/to/RealX3D --condition lowlight --scene Akikaze
Paste the full output back.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--condition", required=True)
parser.add_argument("--scene", required=True)
parser.add_argument("--res", default="data_4")
parser.add_argument("--frames", type=int, default=3, help="how many frames to test per split")
args = parser.parse_args()

import open3d as o3d  # noqa: E402

gt_dir = os.path.join(args.root, "pointclouds", args.scene)
pts = np.asarray(o3d.io.read_point_cloud(os.path.join(gt_dir, "cull_pointcloud.ply")).points)
if len(pts) > 300_000:
    pts = pts[np.random.default_rng(0).choice(len(pts), 300_000, replace=False)]
c2w_colmap = np.load(os.path.join(gt_dir, "colmap2world.npy"))
print(f"GT points: {len(pts)}, bbox min {pts.min(0).round(3)} max {pts.max(0).round(3)}")
print("colmap2world scale (det^(1/3)):",
      round(float(np.cbrt(abs(np.linalg.det(c2w_colmap[:3, :3])))), 5))

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
scene_dir = os.path.join(args.root, args.res, args.condition, args.scene)


def test(c2w_raw, K, depth_png, opengl, colmap_frame):
    P = pts
    if colmap_frame:                       # bring scan points into the pose frame
        Minv = np.linalg.inv(c2w_colmap)
        P = P @ Minv[:3, :3].T + Minv[:3, 3]
    c2w = c2w_raw @ GL_TO_CV if opengl else c2w_raw
    w2c = np.linalg.inv(c2w)
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    front = z > 1e-6
    if front.sum() < 100:
        return dict(in_img=0.0, ratio=np.nan, spread=np.nan)
    uv = Pc[front] @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    H, W = depth_png.shape
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    in_img = front.mean() * inside.mean()
    if inside.sum() < 100:
        return dict(in_img=in_img, ratio=np.nan, spread=np.nan)
    d = depth_png[v[inside], u[inside]].astype(np.float64)
    zz = z[front][inside]
    ok = d > 0
    if ok.sum() < 100:
        return dict(in_img=in_img, ratio=np.nan, spread=np.nan)
    r = d[ok] / zz[ok]
    med = np.median(r)
    return dict(in_img=in_img, ratio=med, spread=np.median(np.abs(r / med - 1)))


for split in ("train", "val"):
    tf = os.path.join(scene_dir, f"transforms_{split}.json")
    if not os.path.exists(tf):
        continue
    with open(tf) as fh:
        meta = json.load(fh)
    frames = sorted(meta["frames"], key=lambda f: f["file_path"])[: args.frames]
    print("\n" + "=" * 72 + f"\nSPLIT: {split}\n" + "=" * 72)
    for f in frames:
        name = os.path.splitext(os.path.basename(f["file_path"]))[0]
        dp = os.path.join(gt_dir, "depth", name + ".png")
        if not os.path.exists(dp):
            print(f"  {name}: no depth map at {dp}")
            continue
        depth = np.asarray(Image.open(dp))
        H, W = depth.shape[:2]
        sx, sy = W / meta["w"], H / meta["h"]      # depth maps may be at a different resolution
        K = np.array([[meta["fl_x"] * sx, 0, meta["cx"] * sx],
                      [0, meta["fl_y"] * sy, meta["cy"] * sy], [0, 0, 1]])
        c2w_raw = np.array(f["transform_matrix"], dtype=np.float64)
        print(f"\n  frame {name}: depth png {W}x{H} {depth.dtype}, "
              f"images {int(meta['w'])}x{int(meta['h'])}")
        print(f"  {'poses':8s} {'frame':8s} {'in_image':>9s} {'png/z ratio':>12s} {'spread':>8s}")
        for opengl in (True, False):
            for colmap_frame in (True, False):
                r = test(c2w_raw, K, depth, opengl, colmap_frame)
                print(f"  {'OpenGL' if opengl else 'OpenCV':8s} {'COLMAP' if colmap_frame else 'world':8s} "
                      f"{r['in_img']:9.3f} {r['ratio']:12.3f} {r['spread']:8.3f}")

print("""
HOW TO READ THIS:
  The correct row has a high in_image fraction and the SMALLEST spread (ideally < 0.05).
  Its png/z ratio is DEPTH_SCALE (e.g. ~1000 => PNG stores millimetres, if the scan is in metres).
  If train and val agree, depth maps are shared across splits by frame name.
""")
