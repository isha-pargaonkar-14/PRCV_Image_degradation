"""
Cache VGGT, VGGT4D or Easi3R on the synthetic degraded static RealX3D scenes (scripts/make_degraded_static.py).

Usage (from repo root, on a GPU node; one model per process - VGGT4D ships its own vggt package):
    python -m run.cache_static_synth --paths configs/paths_isha.yaml --model vggt4d --studies sweep
    python -m run.cache_static_synth --paths configs/paths_isha.yaml --model vggt   --conditions static__haze_3
    python -m run.cache_static_synth --paths configs/paths_isha.yaml --model easi3r --studies temporal patch
    python -m run.cache_static_synth --paths configs/paths_isha.yaml --model vggt4d --studies sweep --dry_run
Condition flags are those of scripts/make_degraded_static.py (--studies / --types / --severities / --frame /
--conditions). The degraded frames must exist (run that script first, or use run/cache_static_synth_array.sbatch,
which does both).

Output: <cache_root>/<model>/realx3d_synth/<scene>__<condition>.npz with the same fields as the model's clean
RealX3D caches (run/cache_vggt.py, run/cache_vggt4d.py, run/cache_easi3r.py), and
    condition = the synthetic condition ("static__haze_3"), scene, split = "val", dataset = "realx3d_synth",
    source_condition (the RealX3D condition whose clean capture was degraded), degrade_params (params.json),
    gt_c2w / gt_K / gt_wh / frame_names of the clean capture (the GT does not change).
The clean reference of every file is <cache_root>/<model>/realx3d/<source_condition>__<scene>__val.npz.
Existing caches are skipped unless --overwrite (VGGT4D: also re-made if they lack the per-layer stats).
"""
import argparse
import json
import os
import time

import numpy as np
import yaml

from data import static_synth as ss
from data.degraded import condition_dir, degraded_image_paths, read_params
from run.npz_io import savez_atomic
from scripts.make_degraded_static import add_condition_args, conditions_from_args, frame_indices

MODELS = ("vggt", "vggt4d", "easi3r")


# ----------------------------------------------------------------------------- jobs
def load_job(cfg, scene, condition, args):
    """-> (seq pointing at the degraded PNGs, gt dict). Raises FileNotFoundError / ValueError if the degraded
    folder is missing or was made for other frames."""
    from data.realx3d import load_sequence
    cond_dir = condition_dir(cfg["cache_root"], ss.DATASET, scene, condition)
    src = read_params(cond_dir)["source_condition"]          # FileNotFoundError if the folder is missing
    seq = load_sequence(cfg["realx3d_root"], src, scene, ss.SOURCE_SPLIT, args.res, max_frames=args.max_frames)
    seq.frame_indices = frame_indices(cfg["realx3d_root"], src, scene, ss.SOURCE_SPLIT, args.res, args.max_frames)
    paths, params = degraded_image_paths(cond_dir, seq.frame_names, seq.frame_indices)
    if params.get("condition") != condition:
        raise ValueError(f"{cond_dir}: params.json is for {params.get('condition')!r}")
    seq.image_paths = paths
    seq.degraded_dir = cond_dir
    gt = dict(gt_c2w=seq.c2w, gt_K=seq.K, gt_wh=np.array([seq.width, seq.height]),
              frame_names=np.array(seq.frame_names), frame_indices=np.asarray(seq.frame_indices, np.int64),
              condition=condition, scene=scene, split=ss.SOURCE_SPLIT, dataset=ss.DATASET,
              source_condition=src, degrade_params=json.dumps(params, sort_keys=True))
    return seq, gt


def list_jobs(cfg, args):
    from scripts.make_degraded_static import list_scenes
    conds = conditions_from_args(args)
    return [(s, c["condition"]) for c in conds for s in list_scenes(cfg, args)]


# ----------------------------------------------------------------------------- models
class Runner:
    """Loads the model on first use; run(seq, gt) -> dict of cache fields."""

    def __init__(self, model, cfg, args):
        self.model, self.cfg, self.args, self.net = model, cfg, args, None

    def cache_version(self):
        if self.model == "vggt4d":
            from run.cache_vggt4d import CACHE_VERSION
        elif self.model == "easi3r":
            from run.cache_easi3r import CACHE_VERSION
        else:
            from run.cache_vggt import CACHE_VERSION
        return CACHE_VERSION

    def is_current(self, path):
        if not os.path.exists(path) or self.args.overwrite:
            return False
        if self.model == "vggt4d":
            from run.cache_vggt4d import cache_is_current
            return cache_is_current(path, self.args)
        return True

    def load(self):
        if self.net is not None:
            return
        cfg = self.cfg
        if self.model == "vggt4d":
            from run import cache_vggt4d as v4
            for k in ("vggt4d_root", "vggt4d_ckpt"):
                if not cfg.get(k):
                    raise KeyError(f"paths config is missing '{k}' (see run/cache_vggt4d.py)")
            v4.setup_vggt4d(cfg["vggt4d_root"])
            import torch
            self.device = torch.device("cuda")
            self.net = v4.load_model(cfg["vggt4d_ckpt"], self.device)
        elif self.model == "vggt":
            import torch
            from run.cache_vggt import get_model
            self.device = "cuda"
            self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            self.net = get_model(self.device)
        else:
            from run import easi3r_model as e3
            repo = self.args.easi3r_root or cfg.get("easi3r_root") or e3.default_repo()
            self.repo = repo
            self.weights = self.args.weights or e3.CHECKPOINTS[self.args.backbone]
            self.net = e3.load_model(repo, self.weights, self.args.device)
            self.commit = e3.repo_commit(repo)

    def run(self, seq, gt):
        self.load()
        if self.model == "vggt4d":
            from run.cache_vggt4d import run_vggt4d
            return run_vggt4d(self.net, seq.image_paths, self.device, layer_stats=not self.args.no_layer_stats)
        if self.model == "vggt":
            from run.cache_vggt import run_vggt
            return run_vggt(self.net, seq.image_paths, self.device, self.dtype)
        return self.run_easi3r(seq, gt["source_condition"])

    def run_easi3r(self, seq, source_condition):
        """Easi3R's fields exactly as run/cache_easi3r.py stores them, on VGGT's grid of the clean reference."""
        from run import cache_easi3r as ce
        from run import easi3r_model as e3
        rp = ss.clean_ref_path(self.cfg["cache_root"], self.args.ref_model, source_condition, seq.scene)
        ref = ce.read_reference(rp)
        if ref["frame_names"] != list(seq.frame_names):
            raise ce.FrameMismatchError(f"{seq.scene}: frames differ from {rp}")
        wh = ce.native_size(seq.image_paths)
        if ce.vggt_hw(wh) != ref["hw"]:
            raise ValueError(f"{seq.scene}: a {wh} image gives VGGT resolution {ce.vggt_hw(wh)}, {rp} is {ref['hw']}")
        out = e3.run_easi3r(self.net, seq.image_paths, self.repo, device=self.args.device,
                            sam2_refine=self.args.sam2_refine)
        if [os.path.abspath(p) for p in out["instances"]] != [os.path.abspath(p) for p in seq.image_paths]:
            raise ce.FrameMismatchError(f"{seq.scene}: Easi3R returned frames in a different order")
        fields = {f: ce.score_to_vggt(out[k], wh, ref["hw"]) for f, k in ce.SCORE_KEYS.items()}
        for name in e3.TERMS:
            t = ce.score_to_vggt(out["terms"][name], wh, ref["hw"], clip=False)
            ce.check_fp16(ce.term_field(name), t)
            fields[ce.term_field(name)] = t.astype(np.float16)
        norm = {**ce.SCORE_NORMALIZATION, **{ce.term_field(n): "none" for n in e3.TERMS}}
        fields.update(
            dynamic_mask_easi3r=ce.mask_to_vggt(out["mask"], wh, ref["hw"]),
            score_fields=np.array(list(norm)), score_normalization=np.array(list(norm.values())),
            easi3r_threshold=np.float32(out["threshold"]), sam2_refine=bool(self.args.sam2_refine),
            easi3r_commit=self.commit, backbone=self.args.backbone, weights=os.path.basename(self.weights),
            scene_graph=out["scene_graph"], n_pairs=int(out["n_pairs"]), easi3r_hw=np.array(out["image_hw"]),
            native_wh=np.array(wh), ref_model=self.args.ref_model)
        return fields


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Cache a model on the synthetic degraded static RealX3D scenes.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", required=True, choices=MODELS)
    add_condition_args(ap)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--res", default="data_4")
    ap.add_argument("--max_frames", type=int, default=30)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="check the degraded folders, print, load no model")
    ap.add_argument("--no_layer_stats", action="store_true", help="vggt4d: as run/cache_vggt4d.py")
    # Easi3R (as run/cache_easi3r.py)
    ap.add_argument("--ref_model", default="vggt", help="easi3r: VGGT grid + frames of this model's clean cache")
    ap.add_argument("--easi3r_root", default=None)
    ap.add_argument("--backbone", default="dust3r", choices=("dust3r", "monst3r"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--sam2_refine", action="store_true")
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    jobs = list_jobs(cfg, args)
    runner = Runner(args.model, cfg, args)
    out_dir = os.path.join(cfg["cache_root"], args.model, ss.DATASET)
    print(f"{len(jobs)} sequences [{args.model}]")
    n_bad = 0
    for scene, cond in jobs:
        out_path = ss.synth_cache_path(cfg["cache_root"], args.model, scene, cond)
        if not args.dry_run and runner.is_current(out_path):
            continue
        try:
            seq, gt = load_job(cfg, scene, cond, args)
        except (FileNotFoundError, ValueError, KeyError) as e:
            n_bad += 1
            print(f"{scene:22s} {cond:34s} PROBLEM: {e}")
            continue
        if args.dry_run:
            print(f"{scene:22s} {cond:34s} {len(seq):3d} frames  source {gt['source_condition']}  -> {out_path}")
            continue
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        try:
            pred = runner.run(seq, gt)
        except Exception as e:                           # torch.cuda.OutOfMemoryError: report, do the others
            if type(e).__name__ != "OutOfMemoryError":
                raise
            n_bad += 1
            print(f"OOM on {scene} {cond} ({len(seq)} frames)")
            continue
        savez_atomic(out_path, **pred, **gt, runtime_s=time.time() - t0,
                            cache_version=runner.cache_version())
        flag = pred.get("dyn_mask_stage1", pred.get("dynamic_mask_easi3r"))
        print(f"{scene:22s} {cond:34s} {len(seq):3d} frames  {time.time() - t0:6.1f}s"
              + (f"  flagged={np.mean(flag):.3f}" if flag is not None else "") + f"  -> {out_path}")
    if n_bad:
        raise SystemExit(f"{n_bad} sequence(s) failed (see PROBLEM / OOM lines)")


if __name__ == "__main__":
    main()
