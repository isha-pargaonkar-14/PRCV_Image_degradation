"""
Write synthetic degraded copies of the CLEAN RealX3D captures (static scenes), one folder per (scene, condition),
for the Week 2 severity sweep and the temporal / local-patch experiments (data/static_synth.py).

Usage (from repo root):
    python -m scripts.make_degraded_static --list_conditions --studies sweep temporal patch     # 54 names
    python -m scripts.make_degraded_static --paths configs/paths_isha.yaml --studies sweep --dry_run
    python -m scripts.make_degraded_static --paths configs/paths_isha.yaml --studies sweep temporal patch
    python -m scripts.make_degraded_static --paths configs/paths_isha.yaml --conditions static__haze_3__patch
    mkdir -p logs && sbatch --array=0-53 run/cache_static_synth_array.sbatch configs/paths_isha.yaml vggt4d

Studies (data/static_synth.py STUDIES; --types / --severities narrow them):
    sweep     6 types x severities 1..5, whole sequence                    static__<type>_<s>
    temporal  6 types x severities 3, 5, frame --frame (10) only            static__<type>_<s>__frame10
    patch     6 types x severities 3, 5, centre patch (--patch_center 0.5 0.5, --patch_size 0.25 0.25) on
              every frame                                                    static__<type>_<s>__patch
The temporal study is read against the sweep's whole-sequence conditions at the same severities.

Frames: the scene's clean capture (split val) of the source condition (data/static_synth.pick_source_condition;
--source_conditions changes the priority), subsampled like the caches (--max_frames 30, data/realx3d.py), and
checked against the clean reference cache <cache_root>/<--ref_model>/realx3d/<source>__<scene>__val.npz
(--no_ref_check to skip). haze uses the laser-scan GT depth of the same frames (resized to the image; frames
without one count as invalid = far; no depth at all -> the vertical-gradient fallback, haze_depth="fallback").

Output (data/degraded.py layout, written by scripts/make_degraded.py write_folder: temporary folder + rename):
    <cache_root>/degraded/realx3d_synth/<scene>/<condition>/<frame>.png    native (data_4) resolution
    .../<condition>/degrade_mask.npz   frame / patch modes: mask (S,H,W), mask_vggt (S,H',W') at VGGT's resolution
    .../<condition>/params.json        condition parameters + source_condition, source_split, frame_names, ...
    <cache_root>/degraded/conditions/<condition>.json
Existing folders (params.json present) are skipped unless --overwrite.
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

from data import static_synth as ss
from data.degraded import PARAMS_FILE, condition_dir


# ----------------------------------------------------------------------------- conditions
def add_condition_args(ap):
    """Condition-selection flags (shared with run/cache_static_synth.py)."""
    ap.add_argument("--studies", nargs="+", default=["sweep"], choices=tuple(ss.STUDIES))
    ap.add_argument("--types", nargs="+", default=list(ss.TYPES), help="degrade.DEGRADATIONS names")
    ap.add_argument("--severities", nargs="+", type=int, default=None, help="default: each study's own")
    ap.add_argument("--frame", type=int, default=None, help="temporal study frame (default 10)")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="condition names instead of the studies, e.g. static__haze_3 static__jpeg_5__frame10")


def conditions_from_args(args):
    if args.conditions:
        return [ss.parse_static_condition(c) for c in args.conditions]
    out, seen = [], set()
    for st in args.studies:
        for c in ss.study_conditions(st, args.types, args.severities, args.frame):
            if c["condition"] not in seen:
                seen.add(c["condition"])
                out.append(c)
    return out


def condition_record(c, args, config_path):
    from scripts.make_degraded import condition_record as dyn_record
    rec = dyn_record(c, args, config_path)
    rec["base"] = ss.BASE
    if c["type"] == "haze":
        rec["haze_depth"] = "laser_gt"
    return rec


# ----------------------------------------------------------------------------- sequences
def frame_indices(root, cond, scene, split, res, max_frames):
    """Positions of load_sequence's frames in the sorted transforms list (the same linspace rule)."""
    with open(os.path.join(root, res, cond, scene, f"transforms_{split}.json")) as fh:
        n = len(json.load(fh)["frames"])
    if max_frames is not None and n > max_frames:
        return [int(i) for i in np.linspace(0, n - 1, max_frames).round().astype(int)]
    return list(range(n))


def load_clean(cfg, scene, args):
    """-> (seq, source_condition, ref_path or None). Raises if there is no usable clean capture."""
    from data.realx3d import load_sequence
    root = cfg["realx3d_root"]
    src = ss.pick_source_condition(root, scene, args.res, None if args.no_ref_check else cfg["cache_root"],
                                   args.ref_model, tuple(args.source_conditions))
    if src is None:
        raise FileNotFoundError(f"no clean ({ss.SOURCE_SPLIT}) capture of {scene}"
                                + ("" if args.no_ref_check else
                                   f" with a {args.ref_model} reference cache (cache the clean captures first, "
                                   "or --no_ref_check)"))
    seq = load_sequence(root, src, scene, ss.SOURCE_SPLIT, args.res, max_frames=args.max_frames)
    seq.frame_indices = frame_indices(root, src, scene, ss.SOURCE_SPLIT, args.res, args.max_frames)
    ref = None
    if not args.no_ref_check:
        from scripts.make_degraded import reference_frames
        ref = ss.clean_ref_path(cfg["cache_root"], args.ref_model, src, scene)
        names = reference_frames(ref)["frame_names"]
        if names != list(seq.frame_names):
            raise ValueError(f"{scene}: the loader's {len(seq)} frames differ from {ref} ({len(names)} frames); "
                             "pass the --max_frames the clean caches were made with")
    return seq, src, ref


def read_depths(seq, hw):
    """GT depth per frame at the image size (H, W), metres, 0 = invalid; None if no frame has one."""
    from data.realx3d import load_gt_depth
    if not any(seq.depth_paths):
        return None
    return [load_gt_depth(p, out_hw=hw) if p else np.zeros(hw, np.float32) for p in seq.depth_paths]


def degrade_one(images, c, depths, args, config_path):
    from degrade import degrade_sequence
    return degrade_sequence(images, c["type"], c["severity"], mode=c["mode"], seed=args.seed,
                            depths=depths if c["type"] == "haze" else None, frame=c["frame"],
                            patch_center=tuple(args.patch_center), patch_size=tuple(args.patch_size),
                            per_frame=args.per_frame, config=config_path)


def list_scenes(cfg, args):
    scenes = ss.static_scenes(cfg["realx3d_root"], args.res)
    return [s for s in scenes if args.scenes is None or s in args.scenes]


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Synthetic degraded copies of the clean RealX3D captures.")
    ap.add_argument("--paths", help="configs/paths_<name>.yaml (cache_root, realx3d_root)")
    add_condition_args(ap)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--source_conditions", nargs="+", default=list(ss.SOURCE_PRIORITY),
                    help="priority of the RealX3D conditions whose clean capture is degraded")
    ap.add_argument("--patch_center", nargs=2, type=float, default=list(ss.DEFAULT_PATCH_CENTER), metavar=("CY", "CX"))
    ap.add_argument("--patch_size", nargs=2, type=float, default=list(ss.DEFAULT_PATCH_SIZE), metavar=("H", "W"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per_frame", default=None, type=lambda s: {"true": True, "false": False}[s.lower()],
                    help="true / false: override the config's per_frame (default: config)")
    ap.add_argument("--degrade_config", default=None, help="degradations yaml (default configs/degradations.yaml)")
    ap.add_argument("--ref_model", default="vggt4d", help="frames must equal this model's clean cache")
    ap.add_argument("--no_ref_check", action="store_true")
    ap.add_argument("--res", default="data_4")
    ap.add_argument("--max_frames", type=int, default=30)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="print the jobs, write nothing")
    ap.add_argument("--list_conditions", action="store_true", help="print the condition names, one per line")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    from degrade.pipeline import DEFAULT_CONFIG
    from scripts.make_degraded import read_images, write_condition_record, write_folder
    config_path = os.path.abspath(args.degrade_config or DEFAULT_CONFIG)
    conds = conditions_from_args(args)
    if args.list_conditions:
        print("\n".join(c["condition"] for c in conds))
        return conds
    if not args.paths:
        raise SystemExit("--paths is required")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    for k in ("realx3d_root", "cache_root"):
        if not cfg.get(k):
            raise KeyError(f"{args.paths} has no '{k}'")
    scenes = list_scenes(cfg, args)
    print(f"{len(conds)} conditions x {len(scenes)} scenes")
    records = {c["condition"]: condition_record(c, args, config_path) for c in conds}
    if not args.dry_run:
        for rec in records.values():
            write_condition_record(cfg["cache_root"], rec)

    n_done = n_skip = n_bad = 0
    for scene in scenes:
        todo = [c for c in conds if args.overwrite or not os.path.exists(
            os.path.join(condition_dir(cfg["cache_root"], ss.DATASET, scene, c["condition"]), PARAMS_FILE))]
        n_skip += len(conds) - len(todo)
        if not todo:
            continue
        try:
            seq, src, ref = load_clean(cfg, scene, args)
            bad = [c for c in todo if c["frame"] is not None and not -len(seq) <= c["frame"] < len(seq)]
            if bad:
                raise IndexError(f"{len(seq)} frames: no frame {bad[0]['frame']} for {bad[0]['condition']}")
        except Exception as e:
            n_bad += len(todo)
            print(f"{scene:22s} PROBLEM: {e}")
            continue
        if args.dry_run:
            print(f"{scene:22s} source {src:16s} {len(seq):3d} frames, {len(todo)} conditions to write")
            continue
        images = read_images(seq.image_paths)
        depths = read_depths(seq, images[0].shape[:2]) if any(c["type"] == "haze" for c in todo) else None
        for c in todo:
            frames, mask = degrade_one(images, c, depths, args, config_path)
            rec = dict(records[c["condition"]], source_condition=src, source_split=ss.SOURCE_SPLIT)
            if c["type"] == "haze" and depths is None:
                rec["haze_depth"] = "fallback"
            target = condition_dir(cfg["cache_root"], ss.DATASET, scene, c["condition"])
            write_folder(target, frames, mask, seq, ss.DATASET, rec, ref, (seq.width, seq.height))
            n_done += 1
            print(f"{scene:22s} {c['condition']:34s} {len(frames):3d} frames -> {target}")
    print(f"\n{n_done} written, {n_skip} already there, {n_bad} failed")
    if n_bad and not args.dry_run:
        sys.exit(1)


if __name__ == "__main__":
    main()
