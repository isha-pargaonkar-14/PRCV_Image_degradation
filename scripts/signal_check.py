"""
Signal check: does degradation change VGGT4D's dynamic score on a STATIC scene?

Each row is one cached sequence given as condition:split
    (RealX3D: train = degraded capture, val = clean reference of the same views).
Columns per frame: [image | raw dynamic score | stage-1 mask | refined mask].
The dynamic score uses ONE colour scale across all rows, so rows are directly comparable
(VGGT4D's own threshold adapts per sequence and can hide a global shift).

Usage (from repo root):
    python scripts/signal_check.py --paths configs/paths_isha.yaml --scene Chocolate \
        --entries lowlight:val lowlight:train --frames 0 10 20
Output: <cache_root>/figures/signal_check_<scene>.png  (+ printed score statistics)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                      # no display on the cluster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--paths", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--entries", nargs="+", required=True, help="condition:split, e.g. lowlight:train")
ap.add_argument("--frames", nargs="+", type=int, default=[0, 10, 20])
ap.add_argument("--model", default="vggt4d")
ap.add_argument("--dataset", default="realx3d")
args = ap.parse_args()

with open(args.paths) as fh:
    cfg = yaml.safe_load(fh)
cache_dir = os.path.join(cfg["cache_root"], args.model, args.dataset)

data = {}
for e in args.entries:
    cond, split = e.split(":") if ":" in e else (e, "train")
    label = f"{cond} ({'degraded' if split == 'train' else 'clean' if split == 'val' else split})"
    p = os.path.join(cache_dir, f"{cond}__{args.scene}__{split}.npz")
    if not os.path.exists(p):
        print(f"missing: {p}")
        continue
    data[label] = np.load(p)
assert data, "No cached sequences found."

# ---- statistics: the numbers to quote ----
scores = {k: z["dynamic_score"].astype(np.float32) for k, z in data.items()}
all_scores = np.concatenate([s.ravel() for s in scores.values()])
vmin, vmax = np.percentile(all_scores, [1, 99])
clean = [s.ravel() for k, s in scores.items() if "clean" in k]
fixed_thr = np.percentile(np.concatenate(clean) if clean else all_scores, 90)
print(f"{'sequence':28s} {'score mean':>10s} {'score p90':>10s} {'>clean p90':>11s} "
      f"{'stage1 mask':>12s} {'refined mask':>13s} {'own thr':>8s}")
for label, z in data.items():
    s = scores[label]
    print(f"{label:28s} {s.mean():10.3f} {np.percentile(s, 90):10.3f} {np.mean(s > fixed_thr):11.3f} "
          f"{z['dyn_mask_stage1'].mean():12.3f} {z['dyn_mask_refined'].mean():13.3f} "
          f"{float(z['dyn_threshold']):8.3f}")
print("(>clean p90 = fraction of pixels above the CLEAN sequence's 90th-percentile score; "
      "~0.10 means no shift, higher means degradation pushes scores up)")

# ---- figure ----
panels = ["image", "dynamic score", "stage-1 mask", "refined mask"]
ncols = len(args.frames) * len(panels)
fig, axes = plt.subplots(len(data), ncols, figsize=(2.4 * ncols, 2.0 * len(data) + 0.6), squeeze=False)
im = None
for r, (label, z) in enumerate(data.items()):
    n = len(z["images"])
    for fi, f in enumerate(args.frames):
        f = min(f, n - 1)
        b = fi * len(panels)
        axes[r, b].imshow(z["images"][f].transpose(1, 2, 0))
        im = axes[r, b + 1].imshow(scores[label][f], cmap="magma", vmin=vmin, vmax=vmax)
        axes[r, b + 2].imshow(z["dyn_mask_stage1"][f], cmap="gray", vmin=0, vmax=1)
        axes[r, b + 3].imshow(z["dyn_mask_refined"][f], cmap="gray", vmin=0, vmax=1)
        if r == 0:
            for k, name in enumerate(panels):
                axes[0, b + k].set_title(f"f{f} {name}", fontsize=8)
    axes[r, 0].set_ylabel(label, fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.01, pad=0.01, label="dynamic score (shared scale)")
fig.suptitle(f"{args.scene}: VGGT4D dynamic score on a static scene (every flagged pixel is a false positive)",
             fontsize=10)

out_dir = os.path.join(cfg["cache_root"], "figures")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, f"signal_check_{args.scene}.png")
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved", out)
