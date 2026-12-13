"""
Run VGGT4D on the degraded Sintel / TUM conditions (scripts/make_degraded.py). The model and every cached
field come from Isha's run/cache_vggt4d.py (setup_vggt4d, load_model, run_vggt4d, cache_is_current,
CACHE_VERSION), imported, not copied, so the files are in her v2 format. Only the sequence loop is new: it
loads the degraded frames through run/cache_vggt_dynamic.py, as the VGGT and Easi3R caches do. Her script
still makes the clean caches (python -m run.cache_vggt4d --dataset sintel / tum).

Usage (from repo root, on a GPU node; its own process, never together with run.cache_vggt):
    python -m run.cache_vggt4d_degraded --paths configs/paths_<name>.yaml --condition dynamic__haze_3
    python -m run.cache_vggt4d_degraded --paths configs/paths_<name>.yaml --condition dynamic__haze_3 \
        --datasets sintel --scenes alley_2 --dry_run
Config keys: vggt4d_root, vggt4d_ckpt, cache_root, sintel_root / tum_root.
Output: <cache_root>/vggt4d/<dataset>/<scene>__<condition>.npz  (fields: run/cache_vggt4d.py, plus the GT fields
        of run/cache_vggt_dynamic.py gt_fields: condition = the degraded condition, degrade_params, ...).
Lite by default (run/lite_cache.py): poses (extrinsic, extrinsic_stage1), intrinsic, depth / depth_conf as
float16, dynamic_score, dyn_score_token, dyn_threshold, dyn_mask_stage1 / dyn_mask_refined, the five term_*
(vggt4d_global), images (uint8, the degraded pixels run/cache_degscore.py needs) and the GT fields; no
world_points, layer_* stats, dyn_map_raw or cam2world. --no_lite writes every field.
Existing caches are skipped (unless --overwrite) when they are current: a full cache when cache_is_current
says so (v2 with layer stats); with lite also a v2 lite cache with the term_* fields (lite_is_current).
Subsampling flags default to the ones Isha's script uses for Sintel / TUM (VGGT defaults), so the frames
equal those of the clean VGGT4D / VGGT caches; the degraded folder's params.json is checked against them.
"""
import argparse
import os
import time

import numpy as np
import yaml

from data.degraded import degraded_root, is_degraded, sequence_name
from run.lite_cache import is_lite, lite_fields, use_lite
from run.npz_io import savez_atomic


def lite_is_current(path, args):
    """A lite cache that has what a lite run would write (v2, + term_* unless --no_layer_stats)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return (is_lite(z) and int(z["cache_version"]) >= 2
                    and (args.no_layer_stats or "term_mean1" in z.files))
    except Exception:                        # unreadable / truncated -> recompute
        return False


def is_current(path, args, lite, v4):
    """Full runs need a full current cache; lite runs accept a full one too (a superset)."""
    if lite and lite_is_current(path, args):
        return True
    try:
        with np.load(path, allow_pickle=False) as z:
            if is_lite(z):                   # never let a lite file stand in for a full one
                return False
    except Exception:
        return False
    return v4.cache_is_current(path, args)


def build_parser():
    from run.cache_vggt_dynamic import build_parser as dyn_parser
    ap = dyn_parser()                       # --paths --datasets --scenes --condition + the subsampling flags
    ap.description = "VGGT4D on degraded Sintel / TUM conditions"
    ap.add_argument("--no_layer_stats", action="store_true", help="as run/cache_vggt4d.py")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not is_degraded(args.condition):
        raise SystemExit("--condition <degraded condition> is required; clean caches: python -m run.cache_vggt4d")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    from run import cache_vggt4d as v4
    from run.cache_vggt_dynamic import gt_fields, load_dataset_sequence, load_jobs

    lite = use_lite(args)
    jobs = load_jobs(cfg, args)
    print(f"{len(jobs)} sequences to process [{args.condition}]" + (" (lite caches)" if lite else ""))
    model, device, n_bad = None, None, 0
    for ds, scene in jobs:
        try:
            seq = load_dataset_sequence(ds, cfg[f"{ds}_root"], scene, args,
                                        degraded_root=degraded_root(cfg["cache_root"], ds))
        except (FileNotFoundError, ValueError) as e:
            done = os.path.join(cfg["cache_root"], "vggt4d", ds, sequence_name(scene, args.condition) + ".npz")
            if os.path.exists(done) and not args.overwrite and not args.dry_run and is_current(done, args, lite, v4):
                continue                     # cached already (frames may have been deleted since)
            n_bad += 1
            print(f"{ds:6s} {scene:22s} PROBLEM: {e}")
            continue
        out_dir = os.path.join(cfg["cache_root"], "vggt4d", ds)
        out_path = os.path.join(out_dir, seq.name + ".npz")
        if args.dry_run:
            print(f"{ds:6s} {scene:22s} {len(seq):3d} frames  {seq.image_paths[0]}  -> {out_path}")
            continue
        if os.path.exists(out_path) and not args.overwrite and is_current(out_path, args, lite, v4):
            continue

        if model is None:                    # VGGT4D's own vggt package first on sys.path, then torch
            for k in ("vggt4d_root", "vggt4d_ckpt"):
                if not cfg.get(k):
                    raise KeyError(f"{args.paths} is missing '{k}' (see run/cache_vggt4d.py)")
            v4.setup_vggt4d(cfg["vggt4d_root"])
            import torch
            device = torch.device("cuda")
            model = v4.load_model(cfg["vggt4d_ckpt"], device)

        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        try:
            pred = v4.run_vggt4d(model, seq.image_paths, device, layer_stats=not args.no_layer_stats)
        except Exception as e:               # torch.cuda.OutOfMemoryError, as in run/cache_vggt4d.py
            if type(e).__name__ != "OutOfMemoryError":
                raise
            n_bad += 1
            print(f"OOM on {seq.name} ({len(seq)} frames)")
            continue
        flagged = float(np.mean(pred["dyn_mask_stage1"]))
        if lite:
            pred = lite_fields("vggt4d", pred)
        savez_atomic(out_path, **pred, **gt_fields(seq, ds, args), runtime_s=time.time() - t0,
                            cache_version=v4.CACHE_VERSION)
        print(f"{seq.name:45s} {len(seq):3d} frames  {time.time() - t0:6.1f}s  "
              f"flagged={flagged:.3f}  -> {out_path}")
    if n_bad and not args.dry_run:
        raise SystemExit(f"{n_bad} sequence(s) failed (see PROBLEM / OOM lines)")


if __name__ == "__main__":
    main()
