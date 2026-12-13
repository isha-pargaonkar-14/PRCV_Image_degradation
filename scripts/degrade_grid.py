"""
Visual sanity check of degrade/: one image, rows = degradations, columns = severity 0..5, plus a last
row of patch-mode examples (patch outlined in red). Haze uses GT depth when the frame comes from a
dataset loader, else the vertical-gradient fallback (noted in the row label).

Usage (from repo root):
    python -m scripts.degrade_grid --paths configs/paths_<name>.yaml --image path/to/frame.png
    python -m scripts.degrade_grid --paths configs/paths_<name>.yaml --dataset sintel --scene alley_2 --frame 0
    python -m scripts.degrade_grid --paths configs/paths_<name>.yaml --dataset tum --scene fr3_walking_xyz
Output: <cache_root>/figures/degrade_grid_<tag>.png (or --out)
"""
import argparse
import os

import numpy as np


def load_frame(args, cfg):
    """(H,W,3) uint8 image, optional (H,W) depth, and a tag for the output name."""
    from PIL import Image
    if args.image:
        img = np.asarray(Image.open(args.image).convert("RGB"))
        return img, None, os.path.splitext(os.path.basename(args.image))[0]
    if args.dataset == "sintel":
        from data.sintel import load_gt_depth, load_sequence
        seq = load_sequence(cfg["sintel_root"], args.scene, max_frames=None)
    else:
        from data.tum import load_gt_depth, load_sequence
        seq = load_sequence(cfg["tum_root"], args.scene)
    img = np.asarray(Image.open(seq.image_paths[args.frame]).convert("RGB"))
    dp = seq.depth_paths[args.frame] if seq.depth_paths else None
    depth = load_gt_depth(dp, out_hw=img.shape[:2]) if dp else None
    return img, depth, f"{args.dataset}_{args.scene}_{seq.frame_names[args.frame]}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml (cache_root, dataset roots)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="any RGB image file")
    src.add_argument("--dataset", choices=("sintel", "tum"))
    ap.add_argument("--scene", help="with --dataset")
    ap.add_argument("--frame", type=int, default=0, help="with --dataset: index into the loaded sequence")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch_center", type=float, nargs=2, default=(0.5, 0.5), metavar=("CY", "CX"))
    ap.add_argument("--patch_size", type=float, nargs=2, default=(0.3, 0.3), metavar=("H", "W"))
    ap.add_argument("--patch_severity", type=int, default=4)
    ap.add_argument("--config", default=None, help="degradations yaml (default configs/degradations.yaml)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.dataset and not args.scene:
        ap.error("--dataset needs --scene")

    import matplotlib
    matplotlib.use("Agg")                  # no display needed on the cluster
    import matplotlib.pyplot as plt
    import yaml

    from degrade import DEGRADATIONS, MAX_SEVERITY, degrade_sequence, patch_box, severity_params

    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    img, depth, tag = load_frame(args, cfg)
    depths = None if depth is None else [depth]
    H, W = img.shape[:2]

    patch_names = ("motion_blur", "defocus_blur", "low_light", "haze", "gaussian_noise", "jpeg")
    ncols = max(MAX_SEVERITY + 1, len(patch_names))
    nrows = len(DEGRADATIONS) + 1
    aspect = H / W
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * aspect * nrows + 0.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for r, name in enumerate(DEGRADATIONS):
        for s in range(MAX_SEVERITY + 1):
            out, _ = degrade_sequence([img], name, s, seed=args.seed, depths=depths, config=args.config)
            ax = axes[r, s]
            ax.imshow(out[0])
            p = {} if s == 0 else severity_params(name, s, args.config)
            p.pop("angle_range", None)
            p.pop("gain", None)                       # shown in the row label
            kv = [f"{k}={v:g}" for k, v in p.items()]
            ax.set_title(f"s{s} " + " ".join(kv[:2]) + ("\n" + " ".join(kv[2:]) if kv[2:] else ""), fontsize=6)
        label = name + (" (gradient depth)" if name == "haze" and depth is None else "")
        if name == "low_light":
            label += " (gain on)" if severity_params(name, 1, args.config).get("gain", True) else " (gain off)"
        axes[r, 0].text(-0.05, 0.5, label, transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=8)

    y0, y1, x0, x1 = patch_box((H, W), args.patch_center, args.patch_size)
    for c, name in enumerate(patch_names):
        out, mask = degrade_sequence([img], name, args.patch_severity, mode="patch", seed=args.seed,
                                     depths=depths, patch_center=args.patch_center,
                                     patch_size=args.patch_size, config=args.config)
        ax = axes[-1, c]
        ax.imshow(out[0])
        ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="red", lw=0.8))
        ax.set_title(f"patch {name} s{args.patch_severity} ({mask[0].mean():.0%} px)", fontsize=6)
    axes[-1, 0].text(-0.05, 0.5, "patch mode", transform=axes[-1, 0].transAxes, rotation=90,
                     ha="right", va="center", fontsize=8)

    fig.suptitle(f"{tag}  {W}x{H}  seed={args.seed}", fontsize=9)
    fig.tight_layout()
    out_path = args.out or os.path.join(cfg["cache_root"], "figures", f"degrade_grid_{tag}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
