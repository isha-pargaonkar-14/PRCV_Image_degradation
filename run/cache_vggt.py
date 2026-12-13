"""
Run VGGT once per RealX3D sequence and cache everything to disk.

Usage (from repo root):
    python -m run.cache_vggt --paths configs/paths_isha.yaml --conditions lowlight smoke --scenes Akikaze
    python -m run.cache_vggt --paths configs/paths_isha.yaml            # everything
Output: <cache_root>/vggt/realx3d/<condition>__<scene>__<split>.npz
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml
from tqdm import tqdm

from data.realx3d import list_conditions, list_scenes, load_sequence
from run.npz_io import savez_atomic

CACHE_VERSION = 1


def get_model(device):
    from vggt.models.vggt import VGGT
    return VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()


@torch.no_grad()
def run_vggt(model, image_paths, device, dtype):
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = load_and_preprocess_images(image_paths).to(device)       # (S, 3, H, W), width 518
    with torch.autocast("cuda", dtype=dtype):
        preds = model(images)
    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])

    def np32(x):
        return x[0].float().cpu().numpy()

    return {
        "extrinsic": np32(extri),                                       # (S, 3, 4) w2c, OpenCV
        "intrinsic": np32(intri),                                       # (S, 3, 3) at pred resolution
        "depth": np32(preds["depth"])[..., 0],                          # (S, H, W)
        "depth_conf": np32(preds["depth_conf"]),                        # (S, H, W)
        "world_points": np32(preds["world_points"]).astype(np.float16), # (S, H, W, 3)
        "world_points_conf": np32(preds["world_points_conf"]),          # (S, H, W)
        "images": (images.cpu().numpy() * 255).astype(np.uint8),        # (S, 3, H, W) what VGGT saw
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--res", default="data_4")
    ap.add_argument("--split", default="train")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max_frames", type=int, default=30)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["realx3d_root"]
    out_dir = os.path.join(cfg["cache_root"], "vggt", "realx3d")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = get_model(device)

    jobs = []
    for c in (args.conditions or list_conditions(root, args.res)):
        for s in list_scenes(root, c, args.res):
            if args.scenes is None or s in args.scenes:
                jobs.append((c, s))
    print(f"{len(jobs)} sequences to process")

    for cond, scene in tqdm(jobs):
        seq = load_sequence(root, cond, scene, args.split, args.res, max_frames=args.max_frames)
        out_path = os.path.join(out_dir, seq.name + ".npz")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        t0 = time.time()
        pred = run_vggt(model, seq.image_paths, device, dtype)
        savez_atomic(
            out_path,
            **pred,
            # GT and metadata travel with the prediction so eval never re-reads the dataset
            gt_c2w=seq.c2w, gt_K=seq.K, gt_wh=np.array([seq.width, seq.height]),
            frame_names=np.array(seq.frame_names), condition=cond, scene=scene, split=args.split,
            runtime_s=time.time() - t0, cache_version=CACHE_VERSION,
            # VGGT4D dynamic scores are added in a separate pass once we've read its code
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
