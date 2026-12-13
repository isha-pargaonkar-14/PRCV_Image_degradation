"""
Feed degradation-corrected motion masks back into VGGT4D's masked attention (its stage 2) and cache the
resulting poses and depth, so the downstream effect of the correction can be measured.

For every VGGT4D cache (run/cache_vggt4d.py, cache_vggt4d_degraded.py, cache_static_synth.py), two stage-2 runs
on the SAME input (the cache's `images`, VGGT's grid):
    vggt4d_rerun   mask = VGGT4D's own stage-1 mask (dyn_mask_stage1)              -> the baseline
    vggt4d_da      mask = correct_mask(dyn_mask_stage1, degradation score, tau)     -> degradation-aware
(--mask_dir instead takes the mask from <mask_dir>/<dataset>/<sequence>.npz field "mask", e.g. Preeta's fused
masks; --tag names the output folder vggt4d_<tag>). The baseline is re-run rather than read from the original
cache so both use identical inputs (uint8 images) and the same depth head output (stage 2).

Fields written (same names as run/cache_vggt4d.py, so eval/run_realx3d_eval.py and eval/run_dynamic_eval.py
read them with --model vggt4d_rerun / vggt4d_da):
    extrinsic (stage-2 poses with this mask), extrinsic_stage1 (the original cache's unmasked poses), intrinsic,
    depth, depth_conf, world_points, world_points_conf, cam2world, mask_used (S,H,W) uint8, flagged_frac,
    mask_source, degscore_variant, degscore_tau, plus every GT / metadata field of the source cache
    (gt_*, frame_names, frame_indices, condition, scene, split, dataset, source_condition, degrade_params, ...).

Usage (from repo root, GPU node; after scripts/fit_degscore.py):
    python -m run.cache_vggt4d_corrected --paths configs/paths_isha.yaml --datasets realx3d realx3d_synth sintel tum
    python -m run.cache_vggt4d_corrected --paths configs/paths_isha.yaml --datasets sintel --variant=-blur --tag da_noblur
    python -m run.cache_vggt4d_corrected --paths configs/paths_isha.yaml --mask_dir /path/fused --tag fused
    python -m run.cache_vggt4d_corrected --paths configs/paths_isha.yaml --dry_run       # counts, no model
    sbatch run/cache_vggt4d_corrected.sbatch configs/paths_isha.yaml
--partitions (default heldout train) and --scenes / --conditions narrow the jobs; --shard i --n_shards N runs every
N-th of them from i (interleaved over the datasets, so the shards take similar time; one per array task). Existing outputs are skipped
unless --overwrite; the baseline is shared by every --tag.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import yaml

from degscore.data import DATASETS, correct_mask, cue_path, load_cues, split_dataset
from run.npz_io import savez_atomic

PRED_KEYS = {"extrinsic", "extrinsic_stage1", "intrinsic", "depth", "depth_conf", "world_points",
             "world_points_conf", "cam2world", "images", "dynamic_score", "dyn_score_token", "dyn_threshold",
             "dyn_mask_stage1", "dyn_mask_refined", "dyn_map_raw", "runtime_s", "cache_version"}
SPEC = "vggt4d:dyn_mask_stage1"
CACHE_VERSION = 1


def meta_fields(z):
    """GT / metadata fields of a source cache (everything that is not a prediction or a per-layer stat)."""
    return {k: z[k] for k in z.files
            if k not in PRED_KEYS and not k.startswith(("layer_", "term_"))}


def jobs(cfg, args):
    from data.degraded import split_sequence_name
    from data.splits import partition
    root = cfg["cache_root"]
    out = []
    for ds in args.datasets:
        for p in sorted(glob.glob(os.path.join(root, "vggt4d", ds, "*.npz"))):
            name = os.path.splitext(os.path.basename(p))[0]
            if ds == "realx3d":
                parts = name.split("__")
                scene, cond = (parts[1], parts[0]) if len(parts) == 3 else (name, "")
            elif "__" in name:
                scene, cond = split_sequence_name(name)
            else:
                scene, cond = name, ""
            if args.scenes and scene not in args.scenes:
                continue
            if args.conditions and cond not in args.conditions:
                continue
            if args.partitions and partition(split_dataset(ds), scene) not in args.partitions:
                continue
            out.append((ds, name, p))
    return out


def mask_for(cfg, args, ds, name, z, scorer, tau):
    """-> (corrected mask (S,H,W) bool, source string)."""
    base = z["dyn_mask_stage1"].astype(bool)
    if args.mask_dir:
        p = os.path.join(args.mask_dir, ds, name + ".npz")
        with np.load(p, allow_pickle=False) as m:
            mask = m["mask"].astype(bool)
        if mask.shape != base.shape:
            raise ValueError(f"{p}: mask {mask.shape} vs {base.shape}")
        return mask, f"file:{p}"
    deg = scorer.score(load_cues(cue_path(cfg["cache_root"], ds, name)))
    return correct_mask(base, deg, tau), f"degscore:{args.variant}@{tau:g}"


def run_stage2(model, images_u8, mask, device, fallback):
    """VGGT4D's masked pass (run/cache_vggt4d.py stage 2) -> prediction fields. If the masked pass returns no
    depth, the source cache's (stage-1) depth is used and depth_from says so."""
    import torch
    from run.cache_vggt4d import drop_batch, to_np, unproject
    from vggt4d.utils.model_utils import inference
    images = torch.from_numpy(images_u8.astype(np.float32) / 255.0).to(device)
    n = images.shape[0]
    with torch.no_grad():
        pred, _, _, _ = inference(model, images, torch.from_numpy(mask).to(device))
    intrinsic = drop_batch(to_np(pred["intrinsic"]), n).astype(np.float32)
    extr = drop_batch(to_np(pred["extrinsic"]), n)[:, :3, :4].astype(np.float32)
    if "depth" in pred and "depth_conf" in pred:
        depth, conf, depth_from = drop_batch(to_np(pred["depth"]), n), drop_batch(to_np(pred["depth_conf"]), n),             "stage2"
    else:
        depth, conf, depth_from = fallback["depth"], fallback["depth_conf"], "source_cache"
    depth = depth[..., 0] if depth.ndim == 4 else depth
    conf = conf[..., 0] if conf.ndim == 4 else conf
    out = {"extrinsic": extr, "intrinsic": intrinsic, "depth": depth.astype(np.float32),
           "depth_conf": conf.astype(np.float32), "depth_from": depth_from,
           "world_points": unproject(depth, extr, intrinsic).astype(np.float16)}
    if "cam2world" in pred:
        out["cam2world"] = drop_batch(to_np(pred["cam2world"]), n).astype(np.float32)
    out["world_points_conf"] = out["depth_conf"]
    del images
    torch.cuda.empty_cache()
    return out


def build_parser():
    ap = argparse.ArgumentParser(description="VGGT4D stage 2 with degradation-corrected motion masks.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--partitions", nargs="*", default=["heldout", "train"])
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None, help="cache `condition` names, e.g. dynamic__haze_3")
    ap.add_argument("--variant", default=None, help="degscore variant (default: the model file's default)")
    ap.add_argument("--tau", type=float, default=None, help="override the tuned threshold")
    ap.add_argument("--mask_dir", default=None, help="take corrected masks from files instead")
    ap.add_argument("--tag", default="da", help="output folder vggt4d_<tag>")
    ap.add_argument("--no_baseline", action="store_true", help="skip the vggt4d_rerun baseline")
    ap.add_argument("--shard", type=int, default=0, help="this process's share of the sequences (0-based)")
    ap.add_argument("--n_shards", type=int, default=1,
                    help="split the sequences into this many interleaved shards (one per array task)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit(f"--shard {args.shard} not in [0, --n_shards {args.n_shards})")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    scorer, tau = None, None
    if not args.mask_dir:
        from degscore.scorer import load_model
        doc = load_model(root)
        args.variant = args.variant or doc["default"]
        scorer = doc["scorers"][args.variant]
        tau = args.tau if args.tau is not None else doc.get("tau", {}).get(args.variant, {}).get(SPEC)
        if tau is None:
            raise SystemExit(f"no tuned tau for {args.variant} / {SPEC} (scripts.fit_degscore) - or pass --tau")
    todo = jobs(cfg, args)[args.shard::args.n_shards]     # interleaved: every shard mixes the datasets
    out_dirs = {"base": "vggt4d_rerun", "corr": f"vggt4d_{args.tag}"}
    print(f"{len(todo)} VGGT4D caches" + (f" (shard {args.shard}/{args.n_shards})" if args.n_shards > 1 else "")
          + f"; corrected -> {out_dirs['corr']}"
          + ("" if args.no_baseline else f", baseline -> {out_dirs['base']}")
          + ("" if args.mask_dir else f"; degscore {args.variant} tau={tau:g}"))
    model = device = None
    n_bad = 0
    for ds, name, src in todo:
        outs = {k: os.path.join(root, d, ds, name + ".npz") for k, d in out_dirs.items()
                if not (k == "base" and args.no_baseline)}
        outs = {k: p for k, p in outs.items() if args.overwrite or not os.path.exists(p)}
        if not outs:
            continue
        try:
            with np.load(src, allow_pickle=False) as z:
                meta = meta_fields(z)
                images = z["images"]
                base = z["dyn_mask_stage1"].astype(bool)
                stage1 = z["extrinsic_stage1"] if "extrinsic_stage1" in z.files else z["extrinsic"]
                fallback = {"depth": z["depth"], "depth_conf": z["depth_conf"]}
                corr, how = mask_for(cfg, args, ds, name, z, scorer, tau)
        except (KeyError, ValueError, FileNotFoundError) as e:
            n_bad += 1
            print(f"{ds:14s} {name:50s} PROBLEM: {e}")
            continue
        if args.dry_run:
            print(f"{ds:14s} {name:50s} flagged {base.mean():.3f} -> {corr.mean():.3f}  ({how})")
            continue
        if model is None:
            from run import cache_vggt4d as v4
            v4.setup_vggt4d(cfg["vggt4d_root"])
            import torch
            device = torch.device("cuda")
            model = v4.load_model(cfg["vggt4d_ckpt"], device)
        for k, p in outs.items():
            mask = base if k == "base" else corr
            t0 = time.time()
            try:
                pred = run_stage2(model, images, mask, device, fallback)
            except Exception as e:                     # torch.cuda.OutOfMemoryError: report, go on
                if type(e).__name__ != "OutOfMemoryError":
                    raise
                n_bad += 1
                print(f"OOM on {name}")
                continue
            os.makedirs(os.path.dirname(p), exist_ok=True)
            savez_atomic(p, **meta, **pred, extrinsic_stage1=stage1, mask_used=mask.astype(np.uint8),
                                flagged_frac=float(mask.mean()),
                                mask_source="vggt4d:dyn_mask_stage1" if k == "base" else how,
                                degscore_variant="" if k == "base" or args.mask_dir else args.variant,
                                degscore_tau=np.float32(np.nan if k == "base" or tau is None else tau),
                                runtime_s=time.time() - t0, cache_version=CACHE_VERSION)
            print(f"{ds:14s} {name:50s} {k:4s} flagged {mask.mean():.3f}  {time.time() - t0:5.1f}s -> {p}")
    if n_bad:
        raise SystemExit(f"{n_bad} sequence(s) failed")


if __name__ == "__main__":
    main()
