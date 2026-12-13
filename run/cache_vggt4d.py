"""
Run VGGT4D once per sequence and cache the RAW dynamic score (not just the final mask).

Mirrors VGGT4D's demo_vggt4d.py stage by stage, but keeps every intermediate we need:
    dyn_score_token   (S, h_tok, w_tok)  normalised dynamic map at token resolution (after clustering)
    dynamic_score     (S, H, W)          same, bilinearly upsampled to image resolution  <- main signal
    dyn_threshold     scalar             VGGT4D's adaptive multi-Otsu threshold
    dyn_mask_stage1   (S, H, W) uint8    dynamic_score > threshold (used to refine poses)
    dyn_mask_refined  (S, H, W) uint8    VGGT4D's final refined mask (what its demo saves)
    dyn_map_raw       (...)              extract_dyn_map output before clustering, if it is a tensor
    layer_{qq,kk,qk}_{mean,std}  (S, L, h_tok, w_tok) f16   per-GLOBAL-LAYER attention statistics, raw
                                                            (run/vggt4d_layers.py; for the layer-wise study)
    term_{mean1,var1,mean2,mean3,var3}  (S, h_tok, w_tok) f32  VGGT4D's five terms before its min-max
plus the usual prediction fields so eval/run_realx3d_eval.py works with --model vggt4d:
    extrinsic (S,3,4) w2c = VGGT4D's stage-2 (mask-refined) poses; extrinsic_stage1 = before refinement
    intrinsic, depth, depth_conf, world_points, world_points_conf, images, and the GT fields.

Usage (from repo root, on a GPU node):
    python -m run.cache_vggt4d --paths configs/paths_isha.yaml --dataset realx3d --conditions lowlight --scenes Akikaze
    python -m run.cache_vggt4d --paths configs/paths_isha.yaml --dataset realx3d
    python -m run.cache_vggt4d --paths configs/paths_preeta.yaml --dataset sintel
Config keys needed (in configs/paths_<name>.yaml):
    vggt4d_root: /path/to/VGGT4D                       (the cloned repo)
    vggt4d_ckpt: /path/to/VGGT4D/ckpts/model_tracker_fixed_e20.pt
Output: <cache_root>/vggt4d/<dataset>/<sequence>.npz

NOTE: run this in its own process, never in the same Python session as run.cache_vggt.
VGGT4D ships its own copy of the `vggt` package, which we put first on sys.path here.
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

from run.npz_io import savez_atomic

CACHE_VERSION = 2          # 2: + layer_* per-layer stats and term_* raw VGGT4D terms


# ----------------------------------------------------------------------------- helpers
def to_np(x):
    """torch tensor / numpy / list -> numpy (float32 for floats)."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy() if x.is_floating_point() else x.detach().cpu().numpy()
    x = np.asarray(x)
    return x.astype(np.float32) if np.issubdtype(x.dtype, np.floating) else x


def drop_batch(x, n_frames):
    """(1, S, ...) -> (S, ...) when VGGT4D keeps a leading batch dim."""
    if x.ndim >= 2 and x.shape[0] == 1 and x.shape[1] == n_frames:
        return x[0]
    return x


def setup_vggt4d(vggt4d_root):
    """Put VGGT4D (and its bundled vggt package) first on the import path."""
    vggt4d_root = os.path.abspath(vggt4d_root)
    if not os.path.isdir(os.path.join(vggt4d_root, "vggt4d")):
        raise FileNotFoundError(f"vggt4d_root={vggt4d_root} does not contain the vggt4d/ package")
    sys.path.insert(0, vggt4d_root)


def load_model(ckpt, device):
    import torch
    from vggt4d.models.vggt4d import VGGTFor4D
    model = VGGTFor4D()
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"))
    return model.eval().to(device)


def unproject(depth, w2c, K):
    """depth (S,H,W), w2c (S,3,4), K (S,3,3) -> world points (S,H,W,3), OpenCV convention."""
    S, H, W = depth.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    out = np.empty((S, H, W, 3), np.float32)
    for i in range(S):
        cam = (pix @ np.linalg.inv(K[i]).T) * depth[i].reshape(-1, 1)
        R, t = w2c[i][:3, :3], w2c[i][:3, 3]
        out[i] = ((cam - t) @ R).reshape(H, W, 3)          # R^T (x_cam - t)
    return out


# ----------------------------------------------------------------------------- VGGT4D pipeline
def run_vggt4d(model, image_paths, device, layer_stats=True):
    """Same three stages as demo_vggt4d.process_scene, returning every intermediate as numpy."""
    import torch
    import torch.nn.functional as F
    from einops import rearrange
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt4d.masks.dynamic_mask import (adaptive_multiotsu_variance,
                                           cluster_attention_maps, extract_dyn_map)
    from vggt4d.masks.refine_dyn_mask import RefineDynMask
    from vggt4d.utils.model_utils import inference, organize_qk_dict

    out = {}
    images = load_and_preprocess_images([str(p) for p in image_paths]).to(device)
    n_img, _, h_img, w_img = images.shape
    h_tok, w_tok = h_img // 14, w_img // 14

    # ---- stage 1: geometry + dynamic map ----
    predictions1, qk_dict, enc_feat, agg_tokens_list = inference(model, images)
    del agg_tokens_list
    qk_dict = organize_qk_dict(qk_dict, n_img)
    if layer_stats:                                       # before qk_dict is freed
        from run.vggt4d_layers import layer_attention_stats, vggt4d_terms
        q, k = qk_dict["global_tok_q"], qk_dict["global_tok_k"]
        out.update({key: v.astype(np.float16) for key, v in
                    layer_attention_stats(q, k, h_tok, w_tok, device=device).items()})
        out.update(vggt4d_terms(q, k, h_tok, w_tok, device=device))
        torch.cuda.empty_cache()
    dyn_maps = extract_dyn_map(qk_dict, images)
    del qk_dict
    if hasattr(dyn_maps, "detach"):                       # keep the pre-clustering map if it's a tensor
        out["dyn_map_raw"] = to_np(dyn_maps).astype(np.float16)

    feat_map = rearrange(enc_feat, "n_img (h w) c -> n_img h w c", h=h_tok, w=w_tok)
    norm_dyn_map, _ = cluster_attention_maps(feat_map, dyn_maps)
    del enc_feat, feat_map, dyn_maps

    upsampled = F.interpolate(rearrange(norm_dyn_map, "n h w -> n 1 h w"), size=(h_img, w_img),
                              mode="bilinear", align_corners=False)
    upsampled = rearrange(upsampled, "n 1 h w -> n h w")
    thres = adaptive_multiotsu_variance(upsampled.cpu().numpy())
    dyn_masks = upsampled > thres

    out["dyn_score_token"] = to_np(norm_dyn_map).astype(np.float16)
    out["dynamic_score"] = to_np(upsampled).astype(np.float16)
    out["dyn_threshold"] = np.float32(np.asarray(thres).squeeze())
    out["dyn_mask_stage1"] = to_np(dyn_masks).astype(np.uint8)
    torch.cuda.empty_cache()

    # ---- stage 2: re-run with the mask to refine poses ----
    predictions2, _, _, _ = inference(model, images, dyn_masks.to(device))
    torch.cuda.empty_cache()

    intrinsic = drop_batch(to_np(predictions1["intrinsic"]), n_img)
    depth = drop_batch(to_np(predictions1["depth"]), n_img)
    depth_conf = drop_batch(to_np(predictions1["depth_conf"]), n_img)
    cam2world2 = drop_batch(to_np(predictions2["cam2world"]), n_img)
    extr1 = drop_batch(to_np(predictions1["extrinsic"]), n_img)[:, :3, :4]
    extr2 = drop_batch(to_np(predictions2["extrinsic"]), n_img)[:, :3, :4]

    # ---- stage 3: refine the dynamic mask (exactly as the demo calls it) ----
    refiner = RefineDynMask(images, torch.tensor(predictions1["depth"]).to(device),
                            dyn_masks.to(device),
                            torch.tensor(predictions2["cam2world"]).float().to(device),
                            torch.tensor(predictions1["intrinsic"]).to(device),
                            device)
    refined = refiner.refine_masks()
    del refiner
    out["dyn_mask_refined"] = drop_batch(to_np(refined), n_img).astype(np.uint8)

    # ---- geometry fields in the same format as run/cache_vggt.py ----
    depth_hw1 = depth if depth.ndim == 4 else depth[..., None]           # (S, H, W, 1)
    world_points = unproject(depth_hw1[..., 0], extr2, intrinsic)
    out.update({
        "extrinsic": extr2.astype(np.float32),            # VGGT4D's final (mask-refined) poses
        "extrinsic_stage1": extr1.astype(np.float32),     # poses before using the mask
        "cam2world": cam2world2.astype(np.float32),
        "intrinsic": intrinsic.astype(np.float32),
        "depth": depth_hw1[..., 0].astype(np.float32),
        "depth_conf": (depth_conf[..., 0] if depth_conf.ndim == 4 else depth_conf).astype(np.float32),
        "world_points": np.asarray(world_points, np.float32).astype(np.float16),
        "images": (images.cpu().numpy() * 255).astype(np.uint8),
    })
    out["world_points_conf"] = out["depth_conf"]
    return out


# ----------------------------------------------------------------------------- datasets
def realx3d_jobs(cfg, args):
    from data.realx3d import list_conditions, list_scenes, load_sequence
    root = cfg["realx3d_root"]
    for c in (args.conditions or list_conditions(root, args.res)):
        for s in list_scenes(root, c, args.res):
            if args.scenes is None or s in args.scenes:
                seq = load_sequence(root, c, s, args.split, args.res, max_frames=args.max_frames)
                gt = dict(gt_c2w=seq.c2w, gt_K=seq.K, gt_wh=np.array([seq.width, seq.height]),
                          frame_names=np.array(seq.frame_names), condition=c, scene=s,
                          split=args.split, dataset="realx3d")
                yield seq, gt


def dynamic_jobs(cfg, args):
    """Sintel / TUM through Preeta's loaders, with her defaults (same frames as her VGGT cache)."""
    from run.cache_vggt_dynamic import (build_parser, gt_fields, list_dataset_scenes,
                                        load_dataset_sequence)
    dargs = build_parser().parse_args(["--paths", args.paths, "--max_frames", str(args.max_frames)])
    root = cfg[f"{args.dataset}_root"]
    for s in list_dataset_scenes(args.dataset, root, dargs):
        if args.scenes is None or s in args.scenes:
            seq = load_dataset_sequence(args.dataset, root, s, dargs)
            yield seq, gt_fields(seq, args.dataset, dargs)


# ----------------------------------------------------------------------------- main
def cache_is_current(path, args):
    """An existing cache is kept unless it predates the per-layer stats (and we want them)."""
    if args.no_layer_stats:
        return True
    try:
        with np.load(path) as z:
            return int(z["cache_version"]) >= 2 and "layer_qq_mean" in z.files
    except Exception:                                    # unreadable / truncated -> recompute
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--dataset", choices=["realx3d", "sintel", "tum"], default="realx3d")
    ap.add_argument("--res", default="data_4")
    ap.add_argument("--split", default="train")
    ap.add_argument("--conditions", nargs="*", default=None, help="RealX3D only")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max_frames", type=int, default=30)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_layer_stats", action="store_true",
                    help="skip the per-layer attention statistics (faster, smaller caches)")
    args = ap.parse_args()

    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    for k in ("vggt4d_root", "vggt4d_ckpt", "cache_root"):
        if not cfg.get(k):
            raise KeyError(f"{args.paths} is missing '{k}' (see this script's docstring)")

    setup_vggt4d(cfg["vggt4d_root"])
    import torch
    device = torch.device("cuda")
    model = load_model(cfg["vggt4d_ckpt"], device)

    out_dir = os.path.join(cfg["cache_root"], "vggt4d", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    jobs = realx3d_jobs(cfg, args) if args.dataset == "realx3d" else dynamic_jobs(cfg, args)

    for seq, gt in jobs:
        out_path = os.path.join(out_dir, seq.name + ".npz")
        if os.path.exists(out_path) and not args.overwrite and cache_is_current(out_path, args):
            continue
        t0 = time.time()
        try:
            pred = run_vggt4d(model, seq.image_paths, device, layer_stats=not args.no_layer_stats)
        except torch.cuda.OutOfMemoryError:
            print(f"OOM on {seq.name} ({len(seq)} frames) - try --max_frames 20")
            torch.cuda.empty_cache()
            continue
        savez_atomic(out_path, **pred, **gt, runtime_s=time.time() - t0,
                            cache_version=CACHE_VERSION)
        print(f"{seq.name:45s} {len(seq):3d} frames  {time.time() - t0:6.1f}s  "
              f"flagged={pred['dyn_mask_stage1'].mean():.3f}  -> {out_path}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
