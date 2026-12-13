"""
GT dynamic masks for MPI Sintel: a pixel is dynamic if GT optical flow disagrees with the rigid
flow that GT depth + GT camera motion would induce (endpoint error > epe_thresh, in pixels at
Sintel's on-disk resolution). Masks are then resized to VGGT's resolution with the same
resize + centre-crop rule as eval/run_realx3d_eval.py:vggt_like_resize (nearest-neighbour).

Co-moving pixels (objects moving WITH the camera): GT-dynamic pixels whose actual GT flow is small
(|flow| < comoving_flow_thresh, default 1 px) while the camera-only rigid flow is large
(|rigid flow| > comoving_rigid_thresh, default 2 px), both in native Sintel pixels like epe_thresh.
They stay almost still in the image although the background moves, so they look static to a model that
judges motion by image displacement.

Usage:
    from data.sintel_masks import gt_dynamic_masks, gt_motion_masks, motion_stats
    dyn, valid = gt_dynamic_masks(cfg["sintel_root"], "alley_2", frame_names, out_hw=(224, 518))
    m = gt_motion_masks(cfg["sintel_root"], "alley_2", frame_names, out_hw=(224, 518))   # + "comoving"
    stats = motion_stats(m["dynamic"], m["valid"], m["comoving"])     # per-scene / per-frame fractions
    python -m data.sintel_masks --paths configs/paths_<name>.yaml --model vggt   # writes .npz per scene
    python -m data.sintel_masks --paths configs/paths_<name>.yaml --comoving_flow_thresh 0.5 --comoving_rigid_thresh 3
Output (CLI):
    <cache_root>/gt_masks/sintel/<scene>.npz with dynamic, valid, comoving (S,H,W) bool,
        frame_names (S,), epe_thresh, use_occlusions, comoving_flow_thresh, comoving_rigid_thresh,
        dyn_frac_per_frame, comoving_frac_per_frame, largest_comp_frac_per_frame (S,) f64 (NaN = no valid px)
    <cache_root>/results/motion_stats_sintel.csv   one row per scene (scripts/motion_analysis.py reads it):
        dyn_frac            GT-dynamic / valid pixels, pooled over frames (same as eval/run_dynamic_eval.py)
        comoving_frac       co-moving / valid pixels, pooled
        comoving_of_dyn     co-moving / GT-dynamic pixels, pooled
        largest_comp_frac   largest 8-connected GT-dynamic component / frame area (H*W), mean over frames
                            with valid pixels; largest_comp_frac_max = its max over those frames
        n_frames, n_frames_valid, thresholds, partition, unseen_type

Extra layout needed on top of data/sintel.py's (all from MPI-Sintel-complete.zip):
    <root>/training/flow/<scene>/frame_0001.flo          forward flow frame_0001 -> frame_0002
    <root>/training/occlusions/<scene>/frame_0001.png    (optional) 255 = occluded in next frame
    <root>/training/invalid/<scene>/frame_0001.png       (optional) 255 = flow invalid

Notes:
    - Flow always goes to the next frame of the *full* sequence, so the rigid flow uses that
      frame's .cam even when it was dropped by subsampling.
    - The last frame of a scene has no forward flow: it gets valid = False everywhere, so its
      per-frame metrics are NaN and it does not contribute to pooled counts.
    - valid also excludes invalid GT depth, points behind the next camera, and (by default)
      occluded / invalid-flow pixels, where flow and rigid flow can't be compared.
"""
import argparse
import os

import numpy as np
from PIL import Image

from data.sintel import TAG_FLOAT, load_gt_depth, read_cam

DEFAULT_EPE_THRESH = 1.0   # px at Sintel's native 1024x436; check on real data before trusting
DEFAULT_COMOVING_FLOW_THRESH = 1.0    # px, native: |GT flow| below this = (almost) still in the image ...
DEFAULT_COMOVING_RIGID_THRESH = 2.0   # px, native: ... while the camera alone would move it more than this


def read_flo(path: str) -> np.ndarray:
    """.flo -> (H, W, 2) float32 flow (du, dv) in pixels."""
    with open(path, "rb") as fh:
        tag = np.fromfile(fh, np.float32, 1)
        if tag.size == 0 or tag[0] != np.float32(TAG_FLOAT):
            raise ValueError(f"{path}: not a .flo file")
        w, h = (int(v) for v in np.fromfile(fh, np.int32, 2))
        f = np.fromfile(fh, np.float32, w * h * 2)
    if f.size != w * h * 2:
        raise ValueError(f"{path}: expected {w * h * 2} flow values, got {f.size}")
    return f.reshape(h, w, 2)


def _scene_dir(root, split, kind, scene):
    return os.path.join(root, split, kind, scene)


def _read_mask_png(path):
    """Optional binary PNG -> (H, W) bool, or None if the file isn't there."""
    if not os.path.exists(path):
        return None
    return np.asarray(Image.open(path).convert("L")) > 127


def rigid_flow(depth, K0, c2w0, K1, w2c1):
    """
    Flow a static scene would have from frame 0 to frame 1.
    depth (H,W) z-depth of frame 0 (0 = invalid), K0/K1 (3,3), c2w0/w2c1 (4,4) OpenCV axes.
    Returns flow (H,W,2) float64 and ok (H,W) bool (valid depth, in front of camera 1).
    """
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pix = np.stack([u, v, np.ones_like(u)], -1)                       # (H, W, 3)
    Xc0 = (pix @ np.linalg.inv(K0).T) * depth[..., None]              # (H, W, 3) camera-0 points
    M = w2c1 @ c2w0                                                   # camera 0 -> camera 1
    Xc1 = Xc0 @ M[:3, :3].T + M[:3, 3]
    z1 = Xc1[..., 2]
    ok = (depth > 0) & (z1 > 1e-6)
    p1 = Xc1 @ K1.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv1 = p1[..., :2] / np.where(ok, z1, 1.0)[..., None]
    flow = uv1 - pix[..., :2]
    flow[~ok] = 0
    return flow, ok


def native_dynamic_mask(flow, rflow, ok, epe_thresh=DEFAULT_EPE_THRESH):
    """flow, rflow (H,W,2), ok (H,W) bool -> dynamic (H,W) bool, valid (H,W) bool."""
    epe = np.linalg.norm(flow - rflow, axis=-1)
    valid = ok & np.isfinite(epe)
    return valid & (epe > epe_thresh), valid


def native_comoving_mask(flow, rflow, dynamic, flow_thresh=DEFAULT_COMOVING_FLOW_THRESH,
                         rigid_thresh=DEFAULT_COMOVING_RIGID_THRESH):
    """Objects moving with the camera. flow, rflow (H,W,2); dynamic (H,W) bool (already & valid)
    -> (H,W) bool: dynamic & |flow| < flow_thresh & |rflow| > rigid_thresh."""
    small = np.linalg.norm(flow, axis=-1) < flow_thresh
    large_rigid = np.linalg.norm(rflow, axis=-1) > rigid_thresh
    return dynamic & small & large_rigid


def frame_motion_masks(root, scene, name, next_name, split="training", epe_thresh=DEFAULT_EPE_THRESH,
                       use_occlusions=True, comoving_flow_thresh=DEFAULT_COMOVING_FLOW_THRESH,
                       comoving_rigid_thresh=DEFAULT_COMOVING_RIGID_THRESH):
    """GT dynamic, valid and co-moving masks (H,W) bool at native resolution for one frame.
    next_name=None (last frame of the scene) -> all False (all-invalid)."""
    depth = load_gt_depth(os.path.join(_scene_dir(root, split, "depth", scene), name + ".dpt"))
    if next_name is None:
        z = np.zeros(depth.shape, bool)
        return z, z.copy(), z.copy()
    cam = _scene_dir(root, split, "camdata_left", scene)
    K0, N0 = read_cam(os.path.join(cam, name + ".cam"))
    K1, N1 = read_cam(os.path.join(cam, next_name + ".cam"))
    w2c0, w2c1 = np.eye(4), np.eye(4)
    w2c0[:3], w2c1[:3] = N0, N1
    rflow, ok = rigid_flow(depth, K0, np.linalg.inv(w2c0), K1, w2c1)
    flow = read_flo(os.path.join(_scene_dir(root, split, "flow", scene), name + ".flo"))
    if flow.shape[:2] != depth.shape:
        raise ValueError(f"sintel/{scene}/{name}: flow {flow.shape[:2]} vs depth {depth.shape}")
    if use_occlusions:
        for kind in ("occlusions", "invalid"):
            m = _read_mask_png(os.path.join(_scene_dir(root, split, kind, scene), name + ".png"))
            if m is not None:
                ok &= ~m
    dyn, valid = native_dynamic_mask(flow, rflow, ok, epe_thresh)
    como = native_comoving_mask(flow, rflow, dyn, comoving_flow_thresh, comoving_rigid_thresh)
    return dyn, valid, como


def frame_dynamic_mask(root, scene, name, next_name, split="training",
                       epe_thresh=DEFAULT_EPE_THRESH, use_occlusions=True):
    """GT dynamic + valid masks (H,W) bool at native resolution for one frame. next_name=None
    (last frame of the scene) -> all-invalid."""
    dyn, valid, _ = frame_motion_masks(root, scene, name, next_name, split, epe_thresh, use_occlusions)
    return dyn, valid


def to_vggt_res(mask, out_hw):
    """(H,W) bool at native resolution -> (h,w) bool at VGGT's, via Isha's vggt_like_resize."""
    from eval.run_realx3d_eval import vggt_like_resize     # lazy: that module pulls in scipy
    return vggt_like_resize(mask.astype(np.uint8), out_hw) > 0


def gt_motion_masks(root, scene, frame_names, out_hw, split="training", epe_thresh=DEFAULT_EPE_THRESH,
                    use_occlusions=True, comoving_flow_thresh=DEFAULT_COMOVING_FLOW_THRESH,
                    comoving_rigid_thresh=DEFAULT_COMOVING_RIGID_THRESH):
    """
    frame_names: the (S,) frames of the cached sequence (e.g. the cache's frame_names).
    out_hw: (H, W) at VGGT's resolution (the cache's depth.shape[1:]).
    Returns {"dynamic", "valid", "comoving"}: (S,H,W) bool each, comoving a subset of dynamic.
    """
    all_names = sorted(os.path.splitext(f)[0] for f in
                       os.listdir(_scene_dir(root, split, "camdata_left", scene)) if f.endswith(".cam"))
    nxt = {a: b for a, b in zip(all_names, all_names[1:])}
    out = {"dynamic": [], "valid": [], "comoving": []}
    for n in frame_names:
        masks = frame_motion_masks(root, scene, n, nxt.get(n), split, epe_thresh, use_occlusions,
                                   comoving_flow_thresh, comoving_rigid_thresh)
        for k, m in zip(("dynamic", "valid", "comoving"), masks):
            out[k].append(to_vggt_res(m, out_hw))
    out = {k: np.stack(v) for k, v in out.items()}
    out["comoving"] &= out["dynamic"]          # nearest resizes keep this, but make it explicit
    return out


def gt_dynamic_masks(root, scene, frame_names, out_hw, split="training",
                     epe_thresh=DEFAULT_EPE_THRESH, use_occlusions=True):
    """
    frame_names: the (S,) frames of the cached sequence (e.g. the cache's frame_names).
    out_hw: (H, W) at VGGT's resolution (the cache's depth.shape[1:]).
    Returns dynamic (S,H,W) bool, valid (S,H,W) bool.
    """
    m = gt_motion_masks(root, scene, frame_names, out_hw, split, epe_thresh, use_occlusions)
    return m["dynamic"], m["valid"]


def largest_component_frac(mask):
    """(H,W) bool -> area of the largest 8-connected True component / (H*W); 0 if empty."""
    from scipy import ndimage                  # lazy
    if not mask.any():
        return 0.0
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    return float(np.bincount(lab.ravel())[1:].max() / mask.size)


def motion_stats(dynamic, valid, comoving):
    """
    dynamic, valid, comoving (S,H,W) bool -> (scene dict, per-frame dict of (S,) arrays).
    Per frame: dyn_frac, comoving_frac (over valid px), largest_comp_frac (over the frame); NaN where
    the frame has no valid pixel (e.g. the last frame). Scene: pooled fractions over all frames, and the
    mean / max of largest_comp_frac over frames with valid pixels. See the module docstring.
    """
    dynamic, comoving = dynamic & valid, comoving & valid
    S = len(valid)
    nv = valid.reshape(S, -1).sum(1)
    has = nv > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        per = {"dyn_frac": np.where(has, dynamic.reshape(S, -1).sum(1) / nv, np.nan),
               "comoving_frac": np.where(has, comoving.reshape(S, -1).sum(1) / nv, np.nan)}
    per["largest_comp_frac"] = np.array([largest_component_frac(d) if h else np.nan
                                         for d, h in zip(dynamic, has)])
    n_valid, n_dyn = int(valid.sum()), int(dynamic.sum())
    nan = float("nan")
    lc = per["largest_comp_frac"][has]
    scene = {"n_frames": S, "n_frames_valid": int(has.sum()),
             "dyn_frac": n_dyn / n_valid if n_valid else nan,
             "comoving_frac": int(comoving.sum()) / n_valid if n_valid else nan,
             "comoving_of_dyn": int(comoving.sum()) / n_dyn if n_dyn else nan,
             "largest_comp_frac": float(lc.mean()) if lc.size else nan,
             "largest_comp_frac_max": float(lc.max()) if lc.size else nan}
    return scene, per


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with sintel_root, cache_root")
    ap.add_argument("--model", default="vggt", help="frames + resolution come from <cache_root>/<model>/sintel")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--epe_thresh", type=float, default=DEFAULT_EPE_THRESH)
    ap.add_argument("--no_occlusions", action="store_true", help="keep occluded / invalid-flow pixels")
    ap.add_argument("--comoving_flow_thresh", type=float, default=DEFAULT_COMOVING_FLOW_THRESH,
                    help="co-moving: |GT flow| below this (native px)")
    ap.add_argument("--comoving_rigid_thresh", type=float, default=DEFAULT_COMOVING_RIGID_THRESH,
                    help="co-moving: |camera-only rigid flow| above this (native px)")
    args = ap.parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    from eval.run_mask_eval import split_columns, write_csv     # lazy: only the CLI needs them

    out_dir = os.path.join(cfg["cache_root"], "gt_masks", "sintel")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    from data.degraded import cache_files                          # clean caches: GT is the same for degraded ones
    for f in cache_files(cfg["cache_root"], args.model, "sintel"):
        z = np.load(f, allow_pickle=False)
        scene = str(z["scene"])
        if args.scenes is not None and scene not in args.scenes:
            continue
        names = [str(n) for n in z["frame_names"]]
        depth = z["depth"]
        out_hw = depth.shape[1:3]
        m = gt_motion_masks(cfg["sintel_root"], scene, names, out_hw, epe_thresh=args.epe_thresh,
                            use_occlusions=not args.no_occlusions,
                            comoving_flow_thresh=args.comoving_flow_thresh,
                            comoving_rigid_thresh=args.comoving_rigid_thresh)
        stats, per = motion_stats(m["dynamic"], m["valid"], m["comoving"])
        np.savez_compressed(os.path.join(out_dir, scene + ".npz"), **m,
                            frame_names=np.array(names), epe_thresh=args.epe_thresh,
                            use_occlusions=not args.no_occlusions,
                            comoving_flow_thresh=args.comoving_flow_thresh,
                            comoving_rigid_thresh=args.comoving_rigid_thresh,
                            **{k + "_per_frame": v for k, v in per.items()})
        rows.append({"dataset": "sintel", "scene": scene, **stats, "epe_thresh": args.epe_thresh,
                     "comoving_flow_thresh": args.comoving_flow_thresh,
                     "comoving_rigid_thresh": args.comoving_rigid_thresh, "mask_model": args.model,
                     **split_columns("sintel", scene, str(z["condition"]) if "condition" in z.files else "")})
        print(f"{scene:22s} {len(names):3d} frames  dynamic {100 * stats['dyn_frac']:5.1f}% of valid  "
              f"co-moving {100 * stats['comoving_frac']:5.1f}%  largest comp {100 * stats['largest_comp_frac']:5.1f}%"
              f"  valid {100 * m['valid'].mean():5.1f}%")
    if rows:
        import csv
        res_dir = os.path.join(cfg["cache_root"], "results")
        os.makedirs(res_dir, exist_ok=True)
        out_csv = os.path.join(res_dir, "motion_stats_sintel.csv")
        if args.scenes is not None and os.path.exists(out_csv):     # keep the other scenes' rows
            done = {r["scene"] for r in rows}
            with open(out_csv) as fh:
                rows = [r for r in csv.DictReader(fh) if r["scene"] not in done] + rows
            rows.sort(key=lambda r: r["scene"])
        write_csv(rows, out_csv)
        print(f"Wrote {len(rows)} scenes to {out_csv}")


if __name__ == "__main__":
    main()
