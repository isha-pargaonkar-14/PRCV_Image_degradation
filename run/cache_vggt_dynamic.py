"""
Run VGGT once per Sintel / TUM RGB-D sequence and cache everything to disk.
Inference is Isha's run/cache_vggt.py (get_model, run_vggt, CACHE_VERSION) - imported, not copied -
so the .npz fields are the same as the RealX3D cache, plus a few dataset-specific extras.

Usage (from repo root):
    python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --datasets sintel tum
    python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --datasets tum --scenes fr3_walking_xyz
    python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --datasets sintel --dry_run  # no GPU
    python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --condition dynamic__haze_3   # degraded
Output: <cache_root>/vggt/{sintel,tum}/<scene>.npz
        <cache_root>/vggt/{sintel,tum}/<scene>__<condition>.npz  with --condition (data/degraded.py): images from
        <cache_root>/degraded/<dataset>/<scene>/<condition>/ (scripts/make_degraded.py), same frames and GT as
        the clean cache; condition = the degraded condition, plus degrade_params (params.json as a string).
        Degraded caches are lite by default (run/lite_cache.py: extrinsic, intrinsic, depth / depth_conf as
        float16 + the GT fields; no world_points / images); --no_lite keeps every field

Fields (S frames, H x W = VGGT resolution):
    from run_vggt  : extrinsic (S,3,4) w2c, intrinsic (S,3,3), depth / depth_conf (S,H,W),
                     world_points (S,H,W,3) f16, world_points_conf (S,H,W), images (S,3,H,W) uint8
    same as RealX3D: gt_c2w (S,4,4) OpenCV, gt_K (3,3) + gt_wh (2,) at on-disk resolution,
                     frame_names (S,), condition ("dynamic" or the degraded condition), scene, split,
                     runtime_s, cache_version
    extras         : dataset, frame_indices (S,); degraded: degrade_params (JSON string);
                     sintel: pass_name, gt_K_per_frame (S,3,3);  tum: timestamps (S,) f64, stride, max_dt
"""
import argparse
import json
import os
import time

import numpy as np
import yaml

from data.degraded import degraded_root as degraded_root_of, is_degraded, sequence_name
from run.lite_cache import add_lite_args, lite_fields, use_lite
from data.tum import DEFAULT_NUM_FRAMES as TUM_NUM_FRAMES, DEFAULT_STRIDE as TUM_STRIDE
from run.npz_io import savez_atomic

DATASETS = ("sintel", "tum")


def list_dataset_scenes(dataset, root, args):
    if dataset == "sintel":
        from data.sintel import list_scenes
        return list_scenes(root, pass_name=args.sintel_pass)
    from data.tum import list_scenes
    return list_scenes(root)


def load_dataset_sequence(dataset, root, scene, args, degraded_root=None):
    """Clean sequence, or the degraded variant args.condition (needs degraded_root =
    <cache_root>/degraded/<dataset>). Isha's run/cache_vggt4d.py calls it without either: clean."""
    cond = getattr(args, "condition", None)
    kw = dict(condition=cond, degraded_root=degraded_root) if is_degraded(cond) else {}
    if dataset == "sintel":
        from data.sintel import load_sequence
        return load_sequence(root, scene, pass_name=args.sintel_pass, max_frames=args.max_frames, **kw)
    from data.tum import load_sequence
    return load_sequence(root, scene, num_frames=args.tum_num_frames, stride=args.tum_stride,
                         start=args.tum_start, max_dt=args.tum_max_dt, **kw)


def degrade_params_field(seq):
    """{"degrade_params": params.json as a string} for a degraded sequence, {} for a clean one."""
    d = getattr(seq, "degraded_dir", None)
    if not d:
        return {}
    with open(os.path.join(d, "params.json")) as fh:
        return {"degrade_params": json.dumps(json.load(fh), sort_keys=True)}


def gt_fields(seq, dataset, args):
    """GT + metadata stored next to the prediction (same keys as run/cache_vggt.py, plus extras)."""
    out = dict(
        gt_c2w=seq.c2w, gt_K=seq.K, gt_wh=np.array([seq.width, seq.height]),
        frame_names=np.array(seq.frame_names), condition=seq.condition, scene=seq.scene,
        split=seq.split, dataset=dataset, frame_indices=np.asarray(seq.frame_indices, np.int64),
    )
    if dataset == "sintel":
        out.update(pass_name=seq.pass_name, gt_K_per_frame=seq.Ks)
    else:
        out.update(timestamps=seq.timestamps, stride=seq.stride, max_dt=args.tum_max_dt)
    out.update(degrade_params_field(seq))
    return out


def write_cache(out_path, pred, seq, dataset, args, runtime_s, cache_version, lite=False):
    if lite:
        pred = lite_fields("vggt", pred)
    savez_atomic(out_path, **pred, **gt_fields(seq, dataset, args),
                        runtime_s=runtime_s, cache_version=cache_version)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with sintel_root / tum_root")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--scenes", nargs="*", default=None, help="restrict to these scene ids")
    ap.add_argument("--max_frames", type=int, default=30, help="Sintel: evenly spaced frames")
    ap.add_argument("--sintel_pass", default="final")
    ap.add_argument("--tum_num_frames", type=int, default=TUM_NUM_FRAMES, help="TUM: contiguous window length")
    ap.add_argument("--tum_stride", type=int, default=TUM_STRIDE,
                    help=f"TUM: step between window frames (default {TUM_STRIDE}, ~10 s for 30 frames)")
    ap.add_argument("--tum_start", type=int, default=0, help="TUM: first associated frame of the window")
    ap.add_argument("--tum_max_dt", type=float, default=0.02, help="TUM: max timestamp gap (s)")
    ap.add_argument("--condition", default=None,
                    help="degraded condition, e.g. dynamic__haze_3 (frames from scripts/make_degraded.py); "
                         "writes <scene>__<condition>.npz. Default: clean")
    add_lite_args(ap)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="load sequences and print, no model/GPU")
    return ap


def load_jobs(cfg, args):
    """-> [(dataset, scene)] for --datasets / --scenes."""
    jobs = []
    for ds in args.datasets:
        key = f"{ds}_root"
        if not cfg.get(key):
            raise KeyError(f"{args.paths} has no '{key}' (see README: Dynamic-scene datasets)")
        for s in list_dataset_scenes(ds, cfg[key], args):
            if args.scenes is None or s in args.scenes:
                jobs.append((ds, s))
    return jobs


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)

    lite = use_lite(args)
    jobs = load_jobs(cfg, args)
    print(f"{len(jobs)} sequences to process" + (f" [{args.condition}]" if is_degraded(args.condition) else "")
          + (" (lite caches)" if lite else ""))

    model, n_bad = None, 0
    for ds, scene in jobs:
        try:
            seq = load_dataset_sequence(ds, cfg[f"{ds}_root"], scene, args,
                                        degraded_root=degraded_root_of(cfg["cache_root"], ds))
        except (FileNotFoundError, ValueError) as e:
            if not is_degraded(args.condition):
                raise
            done = os.path.join(cfg["cache_root"], "vggt", ds, sequence_name(scene, args.condition) + ".npz")
            if os.path.exists(done) and not args.overwrite and not args.dry_run:
                continue                           # cached already (frames may have been deleted since)
            n_bad += 1                             # degraded frames missing: report, do the other scenes
            print(f"{ds:6s} {scene:22s} PROBLEM: {e}")
            continue
        out_dir = os.path.join(cfg["cache_root"], "vggt", ds)
        out_path = os.path.join(out_dir, seq.name + ".npz")
        if args.dry_run:
            print(f"{ds:6s} {scene:22s} {len(seq):3d} frames  {seq.frame_names[0]} .. "
                  f"{seq.frame_names[-1]}  {seq.width}x{seq.height}  -> {out_path}")
            continue
        if os.path.exists(out_path) and not args.overwrite:
            continue

        if model is None:                         # heavy imports only when we really run VGGT
            import torch
            from run.cache_vggt import CACHE_VERSION, get_model, run_vggt
            device = "cuda"
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            model = get_model(device)

        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        pred = run_vggt(model, seq.image_paths, device, dtype)
        write_cache(out_path, pred, seq, ds, args, time.time() - t0, CACHE_VERSION, lite=lite)
        print(f"{ds:6s} {scene:22s} {len(seq):3d} frames  {time.time() - t0:.1f}s -> {out_path}")
        torch.cuda.empty_cache()
    if n_bad:
        raise SystemExit(f"{n_bad} sequence(s) without degraded frames (see PROBLEM lines)")


if __name__ == "__main__":
    main()
