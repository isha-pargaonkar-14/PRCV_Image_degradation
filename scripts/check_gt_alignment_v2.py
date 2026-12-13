"""
Alignment check v2: use the ORIGINAL COLMAP poses (sparse/0) instead of transforms_*.json.

Test A - project the laser scan into GT depth maps using COLMAP poses, trying both directions
         of colmap2world. The right direction has a high in_image fraction and a small spread;
         its png/z ratio gives the depth PNG units.
Test B - relate transforms_*.json poses to COLMAP poses with a Sim(3) fit, and check whether the
         json rotations are OpenGL or OpenCV. Tells us exactly how the json was normalised.

Usage (from repo root, on a compute node):
    python scripts/check_gt_alignment_v2.py --root $WORK/RealX3D --condition lowlight --scene Chocolate
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None          # GT depth maps are ~33 MP

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--condition", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--res", default="data_4")
ap.add_argument("--frames", type=int, default=4)
args = ap.parse_args()

scene_dir = os.path.join(args.root, args.res, args.condition, args.scene)
gt_dir = os.path.join(args.root, "pointclouds", args.scene)


# ----------------------------------------------------------------------------- COLMAP readers
def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras_txt(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        t = line.split()
        cid, model, W, H, p = int(t[0]), t[1], float(t[2]), float(t[3]), list(map(float, t[4:]))
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = p[0]; cx, cy = p[1], p[2]
        else:                                   # PINHOLE, OPENCV, FULL_OPENCV, ...
            fx, fy, cx, cy = p[:4]
        cams[cid] = dict(model=model, W=W, H=H, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    return cams


def read_images_txt(path):
    lines = [l for l in open(path) if not l.startswith("#")]
    imgs = {}
    for i in range(0, len(lines) - 1, 2):
        t = lines[i].split()
        if len(t) < 10:
            continue
        q, tv = np.array(list(map(float, t[1:5]))), np.array(list(map(float, t[5:8])))
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = qvec2rotmat(q), tv
        imgs[os.path.splitext(os.path.basename(t[9]))[0]] = dict(w2c=w2c, cam=int(t[8]), name=t[9])
    return imgs


sparse = os.path.join(scene_dir, "sparse", "0")
cams = read_cameras_txt(os.path.join(sparse, "cameras.txt"))
imgs = read_images_txt(os.path.join(sparse, "images.txt"))
M = np.load(os.path.join(gt_dir, "colmap2world.npy"))
s_M = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))

print(f"COLMAP: {len(cams)} camera(s), {len(imgs)} images")
for cid, c in cams.items():
    print(f"  camera {cid}: {c['model']} {int(c['W'])}x{int(c['H'])}  fx={c['K'][0,0]:.1f}")
print(f"  first image names: {sorted(imgs)[:5]}")
print(f"colmap2world scale: {s_M:.5f}")

import open3d as o3d  # noqa: E402
pts = np.asarray(o3d.io.read_point_cloud(os.path.join(gt_dir, "cull_pointcloud.ply")).points)
if len(pts) > 300_000:
    pts = pts[np.random.default_rng(0).choice(len(pts), 300_000, replace=False)]


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


# ----------------------------------------------------------------------------- Test A
print("\n" + "=" * 76 + "\nTEST A: laser scan -> COLMAP camera -> GT depth map\n" + "=" * 76)
hyps = {"colmap2world maps COLMAP->laser": np.linalg.inv(M),
        "colmap2world maps laser->COLMAP": M}
depth_dir = os.path.join(gt_dir, "depth")
names = [n for n in sorted(imgs) if os.path.exists(os.path.join(depth_dir, n + ".png"))]
if not names:
    print("  No COLMAP image name matches a depth file name - paste this output as is.")
for n in names[: args.frames]:
    depth = np.asarray(Image.open(os.path.join(depth_dir, n + ".png")))
    H, W = depth.shape[:2]
    c = cams[imgs[n]["cam"]]
    K = c["K"].copy()
    K[0] *= W / c["W"]; K[1] *= H / c["H"]
    print(f"\n  frame {n}: depth {W}x{H}, COLMAP camera {int(c['W'])}x{int(c['H'])}")
    print(f"  {'hypothesis':34s} {'in_image':>9s} {'png/z_colmap':>13s} {'png/z_laser':>12s} {'spread':>8s}")
    for label, T in hyps.items():
        Pc = apply(imgs[n]["w2c"], apply(T, pts))
        z = Pc[:, 2]
        front = z > 1e-6
        uv = Pc[front] @ K.T
        uv = uv[:, :2] / uv[:, 2:3]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        frac = front.mean() * inside.mean() if front.any() else 0.0
        if inside.sum() < 100:
            print(f"  {label:34s} {frac:9.3f} {'nan':>13s} {'nan':>12s} {'nan':>8s}")
            continue
        d = depth[v[inside], u[inside]].astype(np.float64)
        zz = z[front][inside]
        ok = d > 0
        r = d[ok] / zz[ok]
        med = np.median(r)
        spread = np.median(np.abs(r / med - 1))
        # one COLMAP unit is s_M laser units under hyp 1, 1/s_M under hyp 2
        z_laser_ratio = med / s_M if T is hyps["colmap2world maps COLMAP->laser"] else med * s_M
        print(f"  {label:34s} {frac:9.3f} {med:13.3f} {z_laser_ratio:12.3f} {spread:8.3f}")

# ----------------------------------------------------------------------------- Test B
print("\n" + "=" * 76 + "\nTEST B: how transforms_train.json relates to COLMAP\n" + "=" * 76)
meta = json.load(open(os.path.join(scene_dir, "transforms_train.json")))
pairs = []
for f in meta["frames"]:
    n = os.path.splitext(os.path.basename(f["file_path"]))[0]
    if n in imgs:
        pairs.append((np.array(f["transform_matrix"]), np.linalg.inv(imgs[n]["w2c"])))
print(f"  matched {len(pairs)} json frames to COLMAP images by name")
if len(pairs) >= 3:
    Cj = np.array([p[0][:3, 3] for p in pairs])
    Cc = np.array([p[1][:3, 3] for p in pairs])
    mu_j, mu_c = Cj.mean(0), Cc.mean(0)
    U, D, Vt = np.linalg.svd((Cc - mu_c).T @ (Cj - mu_j) / len(Cj))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((Cj - mu_j) ** 2).sum(1).mean()
    t = mu_c - s * R @ mu_j
    resid = np.linalg.norm((s * (R @ Cj.T)).T + t - Cc, axis=1)
    extent = np.linalg.norm(Cc - mu_c, axis=1).mean()
    print(f"  Sim(3) json->COLMAP: scale={s:.5f}, centre residual RMSE={np.sqrt((resid**2).mean()):.5f} "
          f"(camera spread {extent:.3f}) -> {'GOOD FIT' if resid.max() < 0.02 * extent else 'poor fit'}")
    for label, F in (("json is OpenGL", np.diag([1.0, -1.0, -1.0])), ("json is OpenCV", np.eye(3))):
        errs = []
        for Tj, Tc in pairs:
            Rp = R @ Tj[:3, :3] @ F
            cos = (np.trace(Rp.T @ Tc[:3, :3]) - 1) / 2
            errs.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        print(f"  {label}: mean rotation error {np.mean(errs):7.3f} deg")

print("""
HOW TO READ THIS:
  Test A - the right hypothesis has in_image well above 0 (e.g. > 0.1) and spread < 0.05.
           png/z_laser ~ 1000 would mean the PNG stores millimetres of the laser frame.
  Test B - GOOD FIT + one convention near 0 deg means the json is just COLMAP re-centred/rescaled.
""")
