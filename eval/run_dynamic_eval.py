"""
Evaluate cached VGGT / VGGT4D predictions on Sintel and TUM RGB-D (the dynamic-scene counterpart of
eval/run_realx3d_eval.py): pose, depth, and for Sintel a static / dynamic-pixel depth breakdown.

Usage (from repo root):
    python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt
    python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt4d --datasets sintel
    python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --datasets tum --max_depth 5
    python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt4d --condition dynamic__haze_3
Output: <cache_root>/results/dynamic_<dataset>_<model>.csv  (one row per sequence)
    --condition <c> (degraded caches, data/degraded.py): reads only <scene>__<c>.npz and writes
    <cache_root>/results/<c>/dynamic_<dataset>_<model>.csv. GT depth / masks are the clean sequence's (looked
    up by scene + frame_names). Without it only the clean caches (no "__" in the name) are read.

Per sequence (all poses camera-to-world, OpenCV axes):
    pose  : eval.pose.pose_metrics(w2c_to_c2w(extrinsic), gt_c2w) -> ATE, RPE_*, RRA@15, RTA@15, AUC@30,
            sim3_scale; VGGT4D caches also get stage1_* from extrinsic_stage1 (poses before masking)
    depth : GT depth from data.sintel / data.tum for the cached frame_names, resized with
            vggt_like_resize, pixels with GT >= max_depth dropped, ONE median scale per sequence
            -> depth_AbsRel, depth_delta<1.25, depth_RMSE, depth_valid_frac
    motion: (Sintel) GT dynamic masks (<cache_root>/gt_masks/sintel/<scene>.npz if it matches the cache,
            else data.sintel_masks.gt_dynamic_masks) -> dyn_frac, depth_{static,dynamic}_{AbsRel,delta<1.25},
            using the same median scale as depth_AbsRel
    path  : gt_path_length (sum of GT camera-centre steps over the cached frames, GT units),
            gt_rot_total_deg (sum of GT frame-to-frame rotation angles), ate_rel = ATE / gt_path_length
            (stage1_ate_rel for VGGT4D), pose_degenerate = gt_path_length < --min_path_length OR
            gt_rot_total_deg < --min_rot_deg. A (nearly) still camera makes the Sim(3) alignment of camera
            centres degenerate (ATE ~ 0, AUC@30 ~ 1 or ~ 0.5): exclude those sequences from pose statistics.
    static-fit depth (Sintel): the median scale fitted on GT-static pixels only (a large moving character
            can't pull the scale) -> depth_staticfit_{AbsRel,delta<1.25,static_AbsRel,static_delta<1.25,
            dynamic_AbsRel,dynamic_delta<1.25}, plus depth_scale_all / depth_scale_staticfit (the two median
            scales) and depth_scale_ratio = staticfit / all (1 = the dynamic pixels don't move the scale)
    These newer columns come after all the older ones (only partition / unseen_type stay last).
Missing cache fields / GT are reported in the `status` column (and printed), never fatal; a sequence
that can't be read at all gets a row with only `scene` and `status` (plus the split columns).
Every row ends with `partition` ("train" | "heldout", data.splits) and `unseen_type` (held-out degradation
type), as in eval/run_mask_eval.py. Deterministic: no random sampling.
"""
import argparse
import os

import numpy as np
import yaml

from data.degraded import cache_files, is_degraded, results_dir, split_sequence_name
from eval.depth import align_depth, depth_metrics
from eval.pose import pose_metrics, w2c_to_c2w
from eval.run_mask_eval import split_columns, write_csv

DATASETS = ("sintel", "tum")
MODELS = ("vggt", "vggt4d", "vggt4d_rerun", "vggt4d_da")   # + vggt4d_<tag> (run/cache_vggt4d_corrected.py)
# GT depth cap per dataset (GT units). Sintel is in scene units with very far sky values: 70 follows
# the MonST3R-style video-depth protocol (0 < d_GT < 70). TUM is metres: 10 m ~ the Kinect's useful range.
DEFAULT_MAX_DEPTH = {"sintel": 70.0, "tum": 10.0}
# Degenerate-pose thresholds over the cached frames. Path length is in GT units (Sintel scene units, TUM metres);
# check the printed gt_path_length / gt_rot_total_deg on real data and adjust (--min_path_length, --min_rot_deg).
DEFAULT_MIN_PATH_LENGTH = {"sintel": 0.1, "tum": 0.1}
# Rotation test off by default: a camera that translates without rotating (common in Sintel) has a perfectly
# well-defined ATE. Set --min_rot_deg > 0 to also flag cameras that barely rotate.
DEFAULT_MIN_ROT_DEG = 0.0


# ----------------------------------------------------------------------------- GT loading
def gt_depth_paths(dataset, cfg, z):
    """Cached frame_names -> GT depth paths, via the dataset loader over ALL frames (so the lookup doesn't
    depend on the subsampling flags used at caching time). Raises if a frame has no depth."""
    scene = str(z["scene"])
    names = [str(n) for n in z["frame_names"]]
    if dataset == "sintel":
        from data.sintel import load_sequence
        pass_name = str(z["pass_name"]) if "pass_name" in z.files else "final"
        seq = load_sequence(cfg["sintel_root"], scene, pass_name=pass_name, max_frames=None)
    else:
        from data.tum import load_sequence
        max_dt = float(z["max_dt"]) if "max_dt" in z.files else 0.02
        seq = load_sequence(cfg["tum_root"], scene, num_frames=None, stride=1, start=0, max_dt=max_dt)
    lookup = dict(zip(seq.frame_names, seq.depth_paths))
    missing = [n for n in names if lookup.get(n) is None]
    if missing:
        raise FileNotFoundError(f"no GT depth for {len(missing)} cached frames (first: {missing[0]})")
    return [lookup[n] for n in names]


def load_gt_depth_stack(dataset, cfg, z, out_hw):
    """(S, H, W) float32 GT depth at VGGT's resolution, 0 = invalid."""
    from eval.run_realx3d_eval import vggt_like_resize     # lazy: pulls in scipy via eval.geometry
    if dataset == "sintel":
        from data.sintel import load_gt_depth
    else:
        from data.tum import load_gt_depth
    return np.stack([vggt_like_resize(load_gt_depth(p), out_hw) for p in gt_depth_paths(dataset, cfg, z)])


def sintel_gt_masks(cfg, z, out_hw, args):
    """-> dynamic (S,H,W) bool, valid (S,H,W) bool, source str. Uses the precomputed
    <cache_root>/gt_masks/sintel/<scene>.npz when its frames and resolution match the cache."""
    scene = str(z["scene"])
    names = [str(n) for n in z["frame_names"]]
    pre = os.path.join(cfg["cache_root"], "gt_masks", "sintel", scene + ".npz")
    if os.path.exists(pre):
        m = np.load(pre, allow_pickle=False)
        if [str(n) for n in m["frame_names"]] == names and m["dynamic"].shape[1:] == tuple(out_hw):
            return m["dynamic"].astype(bool), m["valid"].astype(bool), "gt_masks_npz"
        print(f"  {scene}: {pre} doesn't match the cache's frames / resolution, recomputing")
    from data.sintel_masks import gt_dynamic_masks
    dyn, valid = gt_dynamic_masks(cfg["sintel_root"], scene, names, out_hw,
                                  epe_thresh=args.epe_thresh, use_occlusions=not args.no_occlusions)
    return dyn, valid, "computed"


# ----------------------------------------------------------------------------- metrics
def depth_eval_mask(pred, gt, max_depth):
    """(S,H,W) bool: the pixels eval.depth.depth_metrics scores (kept identical to its mask)."""
    mask = (gt > 0) & np.isfinite(pred) & (pred > 0)
    if max_depth is not None:
        mask &= gt < max_depth
    return mask


def split_depth_metrics(pred, gt, dynamic, valid, max_depth):
    """
    AbsRel / delta<1.25 on GT-static and GT-dynamic pixels, after ONE median scale fitted on all scored
    pixels (the same scale as depth_metrics). pred, gt (S,H,W) float; dynamic, valid (S,H,W) bool
    (valid = where the GT motion label is defined). Undefined values are NaN.
    """
    mask = depth_eval_mask(pred, gt, max_depth)
    out = {}
    pa = align_depth(pred, gt, mask) if mask.any() else pred
    for name, sel in (("static", mask & valid & ~dynamic), ("dynamic", mask & valid & dynamic)):
        n = int(sel.sum())
        out[f"depth_{name}_n"] = n
        if n == 0:
            out[f"depth_{name}_AbsRel"] = out[f"depth_{name}_delta<1.25"] = float("nan")
            continue
        p, g = pa[sel], gt[sel]
        out[f"depth_{name}_AbsRel"] = float(np.mean(np.abs(p - g) / g))
        out[f"depth_{name}_delta<1.25"] = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return out


def gt_path_stats(c2w):
    """(S,4,4) GT c2w -> {gt_path_length: sum of camera-centre steps, gt_rot_total_deg: sum of the
    frame-to-frame rotation angles}."""
    from eval.pose import rot_angle_deg
    c = c2w[:, :3, 3]
    steps = np.linalg.norm(np.diff(c, axis=0), axis=1)
    rots = [rot_angle_deg(c2w[i, :3, :3].T @ c2w[i + 1, :3, :3]) for i in range(len(c2w) - 1)]
    return {"gt_path_length": float(steps.sum()), "gt_rot_total_deg": float(np.sum(rots))}


def is_pose_degenerate(path_length, rot_total_deg, min_path_length, min_rot_deg):
    """True when the GT camera barely moves: path < min_path_length or total rotation < min_rot_deg."""
    return bool(path_length < min_path_length or rot_total_deg < min_rot_deg)


def median_scale(pred, gt, mask):
    """The scale eval.depth.align_depth(mode="median") applies: median(gt) / median(pred) over mask."""
    return float(np.median(gt[mask]) / np.median(pred[mask]))


def staticfit_depth_metrics(pred, gt, dynamic, valid, max_depth):
    """
    Depth metrics with the median scale fitted on GT-static pixels only (mask & valid & ~dynamic), so a large
    moving object can't pull the scale. AbsRel / delta<1.25 on all scored pixels, GT-static and GT-dynamic
    pixels, plus both median scales. pred, gt (S,H,W); dynamic, valid (S,H,W) bool. Undefined -> NaN.
    """
    nan = float("nan")
    mask = depth_eval_mask(pred, gt, max_depth)
    fit = mask & valid & ~dynamic
    out = {"depth_scale_all": median_scale(pred, gt, mask) if mask.any() else nan,
           "depth_scale_staticfit": median_scale(pred, gt, fit) if fit.any() else nan}
    out["depth_scale_ratio"] = out["depth_scale_staticfit"] / out["depth_scale_all"]
    pa = pred * out["depth_scale_staticfit"] if fit.any() else None
    for name, sel in (("", mask), ("static_", mask & valid & ~dynamic), ("dynamic_", mask & valid & dynamic)):
        if pa is None or not sel.any():
            out[f"depth_staticfit_{name}AbsRel"] = out[f"depth_staticfit_{name}delta<1.25"] = nan
            continue
        p, g = pa[sel], gt[sel]
        out[f"depth_staticfit_{name}AbsRel"] = float(np.mean(np.abs(p - g) / g))
        out[f"depth_staticfit_{name}delta<1.25"] = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return out


def missing(z, *keys):
    return [k for k in keys if k not in z.files]


# ----------------------------------------------------------------------------- one sequence
def evaluate_one(npz_path, dataset, cfg, args):
    """-> one row dict. Each block (pose / stage1 / depth / motion) fails on its own: the reason goes in
    row['status'] and the other blocks still run."""
    z = np.load(npz_path, allow_pickle=False)
    scene = str(z["scene"]) if "scene" in z.files else \
        split_sequence_name(os.path.splitext(os.path.basename(npz_path))[0])[0]
    max_depth = args.max_depth if args.max_depth is not None else DEFAULT_MAX_DEPTH[dataset]
    max_depth = None if max_depth <= 0 else max_depth
    row = {"dataset": dataset, "model": args.model, "scene": scene,
           "condition": str(z["condition"]) if "condition" in z.files else "",
           "n_frames": len(z["frame_names"]) if "frame_names" in z.files else 0,
           "runtime_s": float(z["runtime_s"]) if "runtime_s" in z.files else float("nan"),
           "max_depth": float("nan") if max_depth is None else max_depth}
    problems = []

    def block(name, fn):
        try:
            fn()
        except Exception as e:                     # report, keep going with the other blocks
            problems.append(f"{name}: {e}")

    # ---- pose ----
    def pose():
        if missing(z, "extrinsic", "gt_c2w"):
            raise KeyError(f"missing {missing(z, 'extrinsic', 'gt_c2w')}")
        row.update(pose_metrics(w2c_to_c2w(z["extrinsic"]), z["gt_c2w"]))    # (S,4,4) c2w each
    block("pose", pose)

    def pose_stage1():                             # VGGT4D: did the motion mask help the poses?
        if missing(z, "extrinsic_stage1", "gt_c2w"):
            raise KeyError(f"missing {missing(z, 'extrinsic_stage1', 'gt_c2w')}")
        row.update({f"stage1_{k}": v for k, v in
                    pose_metrics(w2c_to_c2w(z["extrinsic_stage1"]), z["gt_c2w"]).items()})
    if args.model.startswith("vggt4d"):
        block("stage1", pose_stage1)

    # ---- depth ----
    state = {}

    def depth():
        if missing(z, "depth", "frame_names"):
            raise KeyError(f"missing {missing(z, 'depth', 'frame_names')}")
        pred = np.asarray(z["depth"], np.float32)                          # (S, H, W); f16 in lite caches
        if pred.ndim == 4:                                                 # (S, H, W, 1) just in case
            pred = pred[..., 0]
        gt = load_gt_depth_stack(dataset, cfg, z, pred.shape[1:])          # (S, H, W)
        if not (gt > 0).any():
            raise ValueError("GT depth is empty")
        state["pred"], state["gt"] = pred, gt
        row.update({f"depth_{k}": v for k, v in depth_metrics(pred, gt, max_depth=max_depth).items()})
    block("depth", depth)

    # ---- motion breakdown (Sintel) ----
    def motion():
        if "frame_names" not in z.files:
            raise KeyError("missing ['frame_names']")
        out_hw = state["pred"].shape[1:] if "pred" in state else z["depth"].shape[1:3]
        dyn, valid, src = sintel_gt_masks(cfg, z, out_hw, args)            # (S, H, W) bool each
        state["dyn"], state["valid"] = dyn, valid
        row["gt_mask_source"] = src
        row["dyn_frac"] = float(dyn[valid].mean()) if valid.any() else float("nan")
        row["gt_mask_valid_frac"] = float(valid.mean())
        if "pred" not in state:
            raise ValueError("no depth to split (see depth status)")
        row.update(split_depth_metrics(state["pred"], state["gt"], dyn, valid, max_depth))
    if dataset == "sintel":
        block("motion", motion)

    row["status"] = ""                             # placeholder: keeps status where it always was
    # ---- newer columns: always after the ones above ----
    min_path = args.min_path_length if args.min_path_length is not None else DEFAULT_MIN_PATH_LENGTH[dataset]

    def pose_path():                               # is the GT camera moving enough for ATE / AUC to mean much?
        if missing(z, "gt_c2w"):
            raise KeyError("missing ['gt_c2w']")
        st = gt_path_stats(np.asarray(z["gt_c2w"], np.float64))
        row.update(st)
        L = st["gt_path_length"]
        for pre in ("", "stage1_"):
            if f"{pre}ATE" in row:
                row[f"{pre}ate_rel"] = row[f"{pre}ATE"] / L if L > 0 else float("nan")
        row["pose_degenerate"] = is_pose_degenerate(L, st["gt_rot_total_deg"], min_path, args.min_rot_deg)
        row["min_path_length"], row["min_rot_deg"] = min_path, args.min_rot_deg
    block("pose_path", pose_path)

    def staticfit():
        if "pred" not in state or "dyn" not in state:
            raise ValueError("needs depth and GT motion masks (see depth / motion status)")
        row.update(staticfit_depth_metrics(state["pred"], state["gt"], state["dyn"], state["valid"], max_depth))
    if dataset == "sintel":
        block("staticfit", staticfit)

    row["status"] = "ok" if not problems else "; ".join(problems)
    row.update(split_columns(dataset, scene, row["condition"]))
    return row


# ----------------------------------------------------------------------------- CLI
def model_name(m):
    """--model: one of MODELS, or a vggt4d_<tag> folder of run/cache_vggt4d_corrected.py."""
    if m in MODELS or m.startswith("vggt4d_"):
        return m
    raise argparse.ArgumentTypeError(f"invalid model {m!r} (choose from {', '.join(MODELS)} or vggt4d_<tag>)")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with sintel_root / tum_root / cache_root")
    ap.add_argument("--model", default="vggt", type=model_name,
                    help=f"reads <cache_root>/<model>/<dataset>/*.npz; {', '.join(MODELS)} or vggt4d_<tag>")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--max_depth", type=float, default=None,
                    help=f"drop GT depth >= this (GT units) for every dataset run; <= 0 = no cap. "
                         f"Default per dataset: {DEFAULT_MAX_DEPTH}")
    ap.add_argument("--epe_thresh", type=float, default=None,
                    help="sintel GT masks, only when computed here (default data.sintel_masks.DEFAULT_EPE_THRESH)")
    ap.add_argument("--no_occlusions", action="store_true", help="sintel GT masks: keep occluded pixels")
    ap.add_argument("--min_path_length", type=float, default=None,
                    help=f"pose_degenerate below this GT camera path length (GT units, cached frames). "
                         f"Default per dataset: {DEFAULT_MIN_PATH_LENGTH}")
    ap.add_argument("--min_rot_deg", type=float, default=DEFAULT_MIN_ROT_DEG,
                    help="pose_degenerate below this total GT rotation (deg, sum over consecutive cached frames); "
                         "default 0 = off")
    ap.add_argument("--condition", default=None,
                    help="degraded condition (e.g. dynamic__haze_3): read <scene>__<condition>.npz, write to "
                         "<cache_root>/results/<condition>/. Default: clean caches")
    return ap


def fmt(r, k):
    v = r.get(k, float("nan"))
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)

    out_dir = results_dir(cfg["cache_root"], args.condition)
    for ds in args.datasets:
        files = cache_files(cfg["cache_root"], args.model, ds, args.condition)
        print(f"{ds}: {len(files)} cached sequences" + (f" [{args.condition}]" if is_degraded(args.condition) else ""))
        rows = []
        for f in files:
            try:
                r = evaluate_one(f, ds, cfg, args)
            except Exception as e:                 # unreadable cache: still one row, never fatal
                scene, cond = split_sequence_name(os.path.splitext(os.path.basename(f))[0])
                r = {"dataset": ds, "model": args.model, "scene": scene, "condition": cond or "",
                     "status": f"FAILED: {e}"}
                r.update(split_columns(ds, scene, cond or ""))
            rows.append(r)
            print(f"  {r['scene']:22s} ATE={fmt(r, 'ATE')} AUC@30={fmt(r, 'AUC@30')} "
                  f"AbsRel={fmt(r, 'depth_AbsRel')} static={fmt(r, 'depth_static_AbsRel')} "
                  f"dynamic={fmt(r, 'depth_dynamic_AbsRel')} dyn_frac={fmt(r, 'dyn_frac')} "
                  f"path={fmt(r, 'gt_path_length')} rot={fmt(r, 'gt_rot_total_deg')}"
                  + ("  [pose degenerate]" if r.get("pose_degenerate") else "")
                  + ("" if r["status"] == "ok" else f"  [{r['status']}]"))
        os.makedirs(out_dir, exist_ok=True)
        out_csv = os.path.join(out_dir, f"dynamic_{ds}_{args.model}.csv")
        write_csv(rows, out_csv)
        print(f"Wrote {len(rows)} rows to {out_csv}\n")


if __name__ == "__main__":
    main()
