"""
Step 3: inspect the RealX3D download so we know exactly how to write the loader.
Usage:
    python inspect_realx3d.py --root path/to/RealX3D --res data_4
Paste the full printed output back into the chat.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True, help="Folder containing data_4/ and pointclouds/")
parser.add_argument("--res", default="data_4", help="data_4 (quarter res) or data (full res)")
args = parser.parse_args()

data_dir = os.path.join(args.root, args.res)
pc_dir = os.path.join(args.root, "pointclouds")
IMG_EXT = (".jpg", ".jpeg", ".png")


def count_images(d):
    if not os.path.isdir(d):
        return 0
    return sum(f.lower().endswith(IMG_EXT) for f in os.listdir(d))


# ---------- 1. Overview: conditions x scenes x frame counts ----------
print("=" * 70)
print(f"OVERVIEW of {data_dir}")
print("=" * 70)
conditions = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
for cond in conditions:
    scenes = sorted(os.listdir(os.path.join(data_dir, cond)))
    print(f"\n[{cond}]  {len(scenes)} scenes")
    for sc in scenes:
        sd = os.path.join(data_dir, cond, sc)
        n = {s: count_images(os.path.join(sd, s)) for s in ("train", "val", "test")}
        print(f"  {sc:14s} train={n['train']:3d} val={n['val']:3d} test={n['test']:3d}")

# ---------- 2. One scene in detail ----------
cond0 = conditions[0]
scene0 = sorted(os.listdir(os.path.join(data_dir, cond0)))[0]
sd = os.path.join(data_dir, cond0, scene0)
print("\n" + "=" * 70)
print(f"DETAIL: {cond0}/{scene0}")
print("=" * 70)
print("Contents:", sorted(os.listdir(sd)))

for split in ("train", "val", "test"):
    tf = os.path.join(sd, f"transforms_{split}.json")
    if not os.path.exists(tf):
        print(f"  transforms_{split}.json missing")
        continue
    meta = json.load(open(tf))
    frames = meta["frames"]
    print(f"\n  transforms_{split}.json: {len(frames)} frames")
    print(f"    intrinsics fl_x={meta.get('fl_x')} fl_y={meta.get('fl_y')} "
          f"cx={meta.get('cx')} cy={meta.get('cy')} w={meta.get('w')} h={meta.get('h')}")
    print(f"    first file_path: {frames[0]['file_path']}   keys: {list(frames[0].keys())}")
    T = np.array(frames[0]["transform_matrix"])
    print(f"    first transform_matrix:\n{np.round(T, 4)}")
    img_path = os.path.join(sd, frames[0]["file_path"])
    if os.path.exists(img_path):
        print(f"    actual image size (W,H): {Image.open(img_path).size}")

# ---------- 3. Are train and val the same viewpoints? (LQ/GT pairing check) ----------
print("\n" + "=" * 70)
print("PAIRING CHECK: do train/ and val/ share viewpoints?")
print("=" * 70)
try:
    tr = json.load(open(os.path.join(sd, "transforms_train.json")))["frames"]
    va = json.load(open(os.path.join(sd, "transforms_val.json")))["frames"]
    n = min(len(tr), len(va))
    pose_diff = [np.abs(np.array(tr[i]["transform_matrix"]) - np.array(va[i]["transform_matrix"])).max()
                 for i in range(n)]
    print(f"  max pose difference over first {n} pairs: {max(pose_diff):.6f} (0 => same viewpoints)")
    a = np.asarray(Image.open(os.path.join(sd, tr[0]["file_path"])).convert("L"), dtype=np.float32)
    b = np.asarray(Image.open(os.path.join(sd, va[0]["file_path"])).convert("L"), dtype=np.float32)
    if a.shape == b.shape:
        print(f"  frame0 mean brightness train={a.mean():.1f} val={b.mean():.1f}, "
              f"mean abs diff={np.abs(a - b).mean():.1f}")
except Exception as e:
    print("  pairing check failed:", e)

# ---------- 4. Same scene across conditions ----------
print("\n" + "=" * 70)
print(f"CROSS-CONDITION CHECK for scene '{scene0}'")
print("=" * 70)
for cond in conditions:
    p = os.path.join(data_dir, cond, scene0)
    print(f"  {cond:16s} {'present' if os.path.isdir(p) else '-'}")

# ---------- 5. Ground-truth geometry ----------
print("\n" + "=" * 70)
print(f"GROUND TRUTH: {pc_dir}/{scene0}")
print("=" * 70)
gd = os.path.join(pc_dir, scene0)
if os.path.isdir(gd):
    print("Contents:", sorted(os.listdir(gd)))
    c2w = os.path.join(gd, "colmap2world.npy")
    if os.path.exists(c2w):
        print("colmap2world:\n", np.round(np.load(c2w), 4))
    dd = os.path.join(gd, "depth")
    if os.path.isdir(dd):
        dfiles = sorted(os.listdir(dd))
        print(f"depth maps: {len(dfiles)} files, first {dfiles[:3]}")
        d = np.asarray(Image.open(os.path.join(dd, dfiles[0])))
        valid = d[d > 0]
        print(f"  depth dtype={d.dtype} shape={d.shape} "
              f"min(valid)={valid.min() if valid.size else 'n/a'} max={d.max()} "
              f"zero-fraction={np.mean(d == 0):.3f}")
else:
    print("  pointclouds folder for this scene not found")

scripts = os.path.join(args.root, "scripts")
if os.path.isdir(scripts):
    print("\nscripts/ contents:", sorted(os.listdir(scripts)))
