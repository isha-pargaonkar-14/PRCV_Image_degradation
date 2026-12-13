r"""
Compute the image-level degradation cues (degscore/cues.py) for every cached sequence. CPU only: the images
(VGGT's grid) and VGGT's depth confidence come from the VGGT4D cache of the sequence (else the VGGT cache).

Usage (from repo root):
    python -m run.cache_degscore --paths configs/paths_isha.yaml                       # every dataset
    python -m run.cache_degscore --paths configs/paths_isha.yaml --datasets realx3d realx3d_synth
    python -m run.cache_degscore --paths configs/paths_isha.yaml --shard 0 --n_shards 8   # 1/8 of the work
    sbatch --array=0-7 --wrap "python -m run.cache_degscore --paths configs/paths_isha.yaml \
        --shard \$SLURM_ARRAY_TASK_ID --n_shards 8"                                      # (CPU partition)
Output: <cache_root>/degscore/<dataset>/<sequence>.npz (degscore/data.py), the same names as the caches.
Existing files are skipped unless --overwrite or they were made with another --window.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import yaml

from degscore.cues import CUES, DEFAULT_WINDOW, compute_cues
from degscore.data import CUE_PREFIX, CUES_VERSION, DATASETS, cue_path

SOURCE_MODELS = ("vggt4d", "vggt")


def source_caches(cache_root, dataset, models):
    """{sequence name: cache path}, the first model in `models` that has the sequence."""
    out = {}
    for m in reversed(models):
        for p in sorted(glob.glob(os.path.join(cache_root, m, dataset, "*.npz"))):
            out[os.path.splitext(os.path.basename(p))[0]] = p
    return dict(sorted(out.items()))


def is_current(path, window):
    try:
        with np.load(path, allow_pickle=False) as z:
            return int(z["cues_version"]) == CUES_VERSION and int(z["window"]) == window
    except Exception:
        return False


def cues_for_cache(src, window, cues=CUES):
    with np.load(src, allow_pickle=False) as z:
        if "images" not in z.files:
            raise KeyError(f"{os.path.basename(src)} has no images")
        conf = z["depth_conf"] if "depth_conf" in z.files else None
        out = compute_cues(z["images"], conf, window=window, cues=cues)
        names = z["frame_names"] if "frame_names" in z.files else np.array([])
    return out, names


def main(argv=None):
    ap = argparse.ArgumentParser(description="Image-level degradation cues for every cached sequence (CPU).")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--source_models", nargs="+", default=list(SOURCE_MODELS))
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--scenes", nargs="*", default=None, help="only sequences whose name contains one of these")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    jobs = [(ds, n, p) for ds in args.datasets for n, p in source_caches(root, ds, args.source_models).items()
            if args.scenes is None or any(s in n for s in args.scenes)]
    jobs = jobs[args.shard::args.n_shards]
    print(f"{len(jobs)} sequences (shard {args.shard}/{args.n_shards})")
    n_done = n_bad = 0
    for ds, name, src in jobs:
        out = cue_path(root, ds, name)
        if not args.overwrite and is_current(out, args.window):
            continue
        t0 = time.time()
        try:
            cues, names = cues_for_cache(src, args.window)
        except (KeyError, ValueError, OSError) as e:
            n_bad += 1
            print(f"{ds:14s} {name:50s} PROBLEM: {e}")
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **{CUE_PREFIX + k: v.astype(np.float16) for k, v in cues.items()},
                            frame_names=names, source_cache=os.path.relpath(src, root), window=args.window,
                            cues_version=CUES_VERSION)
        os.replace(tmp, out)
        n_done += 1
        print(f"{ds:14s} {name:50s} {len(next(iter(cues.values()))):3d} frames {sorted(cues)} "
              f"{time.time() - t0:5.1f}s")
    print(f"\n{n_done} written, {n_bad} failed")
    return n_bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
