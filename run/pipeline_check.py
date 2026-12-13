"""
Pre-flight check and status report for run/pipeline.sh: are the config keys and data folders there, and how
much of each stage's output already exists? Runs on the login node in seconds (counts files, reads nothing big).

Usage (from repo root):
    python -m run.pipeline_check --paths configs/paths_isha.yaml            # report; exit 2 if a run would fail
    python -m run.pipeline_check --paths configs/paths_isha.yaml --quiet    # only problems
Exit code: 0 = ok, 2 = a blocking problem (missing key / folder, e.g. no Sintel or TUM in this config).
"""
import argparse
import glob
import os
import sys

import yaml

REQUIRED = {"realx3d_root": "RealX3D data", "cache_root": "where every cache / result goes",
            "vggt4d_root": "the cloned VGGT4D repo", "vggt4d_ckpt": "VGGT4D checkpoint",
            "sintel_root": "MPI Sintel (Preeta's Sintel path)", "tum_root": "TUM RGB-D (Preeta's TUM path)"}
COUNTS = [  # (label, glob relative to cache_root)
    ("VGGT     realx3d", "vggt/realx3d/*.npz"), ("VGGT4D   realx3d", "vggt4d/realx3d/*.npz"),
    ("Easi3R   realx3d", "easi3r/realx3d/*.npz"),
    ("VGGT     sintel", "vggt/sintel/*.npz"), ("VGGT4D   sintel", "vggt4d/sintel/*.npz"),
    ("Easi3R   sintel", "easi3r/sintel/*.npz"), ("VGGT     tum", "vggt/tum/*.npz"),
    ("VGGT4D   tum", "vggt4d/tum/*.npz"), ("Easi3R   tum", "easi3r/tum/*.npz"),
    ("synthetic static (vggt4d)", "vggt4d/realx3d_synth/*.npz"), ("synthetic static (vggt)", "vggt/realx3d_synth/*.npz"),
    ("synthetic static (easi3r)", "easi3r/realx3d_synth/*.npz"),
    ("degraded Sintel/TUM (vggt4d)", "vggt4d/*/*__dynamic__*.npz"),
    ("degscore cue files", "degscore/*/*.npz"), ("VGGT4D corrected (vggt4d_da)", "vggt4d_da/*/*.npz"),
    ("results CSVs", "results/**/*.csv"), ("degscore model", "results/degscore_model.json"),
    ("thresholds.json", "results/thresholds.json"),
]


def split_frozen():
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs",
                           "splits.yaml")) as fh:
        s = yaml.safe_load(fh) or {}
    r = s.get("realx3d") or {}
    return bool(r.get("train") or r.get("heldout"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-flight check for run/pipeline.sh")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if not os.path.exists(args.paths):
        print(f"PROBLEM: no config {args.paths}")
        return 2
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh) or {}
    problems, notes, bad = [], [], set()
    for k, what in REQUIRED.items():
        v = cfg.get(k)
        if not v:
            problems.append(f"{args.paths} has no '{k}' ({what})")
            bad.add(k)
        elif k != "cache_root" and not os.path.exists(v):
            problems.append(f"{k} = {v} does not exist")
            bad.add(k)
    if bad & {"sintel_root", "tum_root"}:
        problems.append("Week 4 fits and tunes on Sintel / TUM caches under THIS cache_root. Either add "
                        "sintel_root / tum_root (Preeta's paths) so the pipeline caches them here, or point "
                        "cache_root at the folder you share with Preeta.")
    if not split_frozen():
        notes.append("configs/splits.yaml has no RealX3D lists yet: the stable hash rule is used (same result "
                     "every run). The pipeline's 'splits' step writes the frozen lists to "
                     "logs/splits_frozen.yaml - paste them into configs/splits.yaml and commit.")
    root = cfg.get("cache_root")
    if not args.quiet and root:
        print(f"cache_root = {root}")
        for label, pat in COUNTS:
            files = glob.glob(os.path.join(root, pat), recursive=True)
            n_deg = sum("__dynamic__" in os.path.basename(f) for f in files)
            extra = f"  ({n_deg} of them degraded)" if n_deg and "__dynamic__" not in pat else ""
            print(f"  {label:32s} {len(files):6d}{extra}")
    for n in notes:
        print(f"NOTE: {n}")
    for p in problems:
        print(f"PROBLEM: {p}")
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
