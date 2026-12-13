"""
Evaluate every cached VGGT prediction for RealX3D and write one results table.

Usage (from repo root):
    python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml
    python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --no_geometry   # faster
    python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt4d --dataset realx3d_synth
Output: <cache_root>/results/<dataset>_<model>.csv  (one row per sequence), e.g. realx3d_vggt.csv
--dataset realx3d_synth evaluates the synthetic degraded static scenes (data/static_synth.py); their rows also
carry source_condition, synth_type, synth_severity and synth_mode, and their GT is the clean capture's.
"""
import argparse
import csv
import glob
import os

import numpy as np
import yaml
from PIL import Image

from data import realx3d
from eval.depth import depth_metrics
from eval.geometry import filter_by_confidence, geometry_metrics, transform_points
from eval.pose import pose_metrics, sim3_matrix, umeyama, w2c_to_c2w

VGGT_WIDTH = 518   # VGGT's default "crop" preprocessing resizes width to 518


def vggt_like_resize(gt_depth, out_hw):
    """
    Resize a GT depth map exactly the way VGGT's load_and_preprocess_images (mode="crop")
    resized the RGB image: width -> 518, height scaled and rounded to a multiple of 14,
    then centre-cropped to 518 if taller. Nearest-neighbour so depth values aren't blended.
    """
    H, W = gt_depth.shape
    new_h = int(round(H * (VGGT_WIDTH / W) / 14) * 14)
    d = np.asarray(Image.fromarray(gt_depth).resize((VGGT_WIDTH, new_h), Image.NEAREST))
    if new_h > VGGT_WIDTH:
        top = (new_h - VGGT_WIDTH) // 2
        d = d[top:top + VGGT_WIDTH]
    if d.shape != tuple(out_hw):   # safety net; should not trigger
        d = np.asarray(Image.fromarray(d).resize((out_hw[1], out_hw[0]), Image.NEAREST))
    return d


def load_gt_depth_stack(root, scene, frame_names, out_hw):
    """(N, H, W) GT depth matched to VGGT's resolution; frames without a depth map are all-zero."""
    out = []
    for n in frame_names:
        p = os.path.join(root, "pointclouds", scene, "depth", f"{n}.png")
        if os.path.exists(p):
            out.append(vggt_like_resize(realx3d.load_gt_depth(p), out_hw))
        else:
            out.append(np.zeros(out_hw, np.float32))
    return np.stack(out)


def pose_frame_to_world(root, scene):
    if not realx3d.POSES_IN_COLMAP_FRAME:
        return np.eye(4)
    p = os.path.join(root, "pointclouds", scene, "colmap2world.npy")
    return np.load(p) if os.path.exists(p) else np.eye(4)


def evaluate_one(npz_path, root, args, gt_cloud_cache):
    z = np.load(npz_path, allow_pickle=False)
    scene, cond, split = str(z["scene"]), str(z["condition"]), str(z["split"])
    frame_names = [str(n) for n in z["frame_names"]]
    row = {"condition": cond, "scene": scene, "split": split, "n_frames": len(frame_names),
           "runtime_s": float(z["runtime_s"])}
    if "source_condition" in z.files:                        # synthetic static scenes (data/static_synth.py)
        from data.static_synth import parse_static_condition
        c = parse_static_condition(cond)
        row.update(source_condition=str(z["source_condition"]), synth_type=c["type"],
                   synth_severity=c["severity"], synth_mode=c["mode"])

    # ---- pose ----
    c2w_pred = w2c_to_c2w(z["extrinsic"])
    c2w_gt = z["gt_c2w"]
    row.update(pose_metrics(c2w_pred, c2w_gt))

    # ---- depth ----
    pred_depth = z["depth"]
    gt_depth = load_gt_depth_stack(root, scene, frame_names, pred_depth.shape[1:])
    if (gt_depth > 0).any():
        row.update({f"depth_{k}": v for k, v in depth_metrics(pred_depth, gt_depth).items()})

    # ---- geometry ----
    if not args.no_geometry:
        if scene not in gt_cloud_cache:
            gt_cloud_cache[scene] = realx3d.load_gt_pointcloud(root, scene, max_points=args.max_points)
        gt_pts = gt_cloud_cache[scene]
        pred_pts = filter_by_confidence(z["world_points"], z["world_points_conf"],
                                        keep_percent=args.conf_keep, max_points=args.max_points)
        # VGGT frame -> GT pose frame (Sim(3) from camera centres) -> laser-scan frame
        s, R, t = umeyama(c2w_pred[:, :3, 3], c2w_gt[:, :3, 3])
        M = pose_frame_to_world(root, scene) @ sim3_matrix(s, R, t)
        pred_world = transform_points(pred_pts, M)
        row.update({f"geom_{k}": v for k, v in
                    geometry_metrics(pred_world, gt_pts, threshold=args.fscore_thresh).items()})

    # ---- motion mask (VGGT4D caches) - in a static scene every flagged pixel is a false positive ----
    if "dynamic_score" in z.files:
        row["is_static_scene"] = cond != "dynamic"
        row["dyn_score_mean"] = float(np.mean(z["dynamic_score"]))
        if "dyn_mask_stage1" in z.files:                     # VGGT4D's own adaptive threshold
            row["flagged_frac_stage1"] = float(z["dyn_mask_stage1"].mean())
            row["flagged_frac_refined"] = float(z["dyn_mask_refined"].mean())
            row["dyn_threshold"] = float(z["dyn_threshold"])
        else:
            row["flagged_frac_fixed"] = float(np.mean(z["dynamic_score"] > args.dyn_thresh))
        if "extrinsic_stage1" in z.files:                    # did masking help or hurt the poses?
            row.update({f"stage1_{k}": v for k, v in
                        pose_metrics(w2c_to_c2w(z["extrinsic_stage1"]), c2w_gt).items()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt")
    ap.add_argument("--dataset", default="realx3d", choices=("realx3d", "realx3d_synth"))
    ap.add_argument("--no_geometry", action="store_true")
    ap.add_argument("--conf_keep", type=float, default=50.0, help="keep top X%% most confident points")
    ap.add_argument("--max_points", type=int, default=300_000)
    ap.add_argument("--fscore_thresh", type=float, default=0.05, help="in GT units (0.05 = 5cm if metres)")
    ap.add_argument("--dyn_thresh", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["realx3d_root"]
    files = sorted(glob.glob(os.path.join(cfg["cache_root"], args.model, args.dataset, "*.npz")))
    print(f"{len(files)} cached sequences")

    rows, gt_cloud_cache = [], {}
    for f in files:
        try:
            rows.append(evaluate_one(f, root, args, gt_cloud_cache))
            r = rows[-1]
            print(f"{r['condition']:30s} {r['scene']:14s} ATE={r['ATE']:.4f} "
                  f"AUC@30={r['AUC@30']:.3f} AbsRel={r.get('depth_AbsRel', float('nan')):.3f} "
                  f"Chamfer={r.get('geom_Chamfer', float('nan')):.4f}")
        except Exception as e:                     # one bad sequence shouldn't kill the run
            print(f"FAILED {os.path.basename(f)}: {e}")

    out_dir = os.path.join(cfg["cache_root"], "results")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{args.dataset}_{args.model}.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))      # union of columns, in order
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
