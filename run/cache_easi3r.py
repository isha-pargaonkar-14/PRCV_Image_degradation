"""
Run Easi3R's training-free dynamic-mask extraction on exactly the frames of the existing VGGT caches and
save its masks at VGGT's resolution, so Easi3R and VGGT4D masks are compared on identical frames + pixels.

Usage (from repo root):
    python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset sintel --dry_run    # no torch
    python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset sintel
    python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset tum
    python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset realx3d --conditions lowlight
    python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset sintel --condition dynamic__haze_3
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --dataset sintel
Output: <cache_root>/easi3r/<dataset>/<sequence>.npz   (same <sequence> names as <cache_root>/vggt/<dataset>/)
        --condition (Sintel / TUM, data/degraded.py): <sequence> = <scene>__<condition>, images from
        <cache_root>/degraded/<dataset>/<scene>/<condition>/ (scripts/make_degraded.py). Frames and resolution
        are checked against the CLEAN reference cache <ref_model>/<dataset>/<scene>.npz (the degraded frames are
        the same frames), so Easi3R does not wait for the degraded VGGT cache. Degraded caches are lite by
        default (run/lite_cache.py: no dynamic_score_raw; the other fields below stay); --no_lite keeps it.

Frames: each sequence is loaded with the usual loader + subsampling (same flags as run/cache_vggt.py /
run/cache_vggt_dynamic.py), then checked against frame_names (and frame_indices, where stored) of the
reference cache <cache_root>/<--ref_model>/<dataset>/<sequence>.npz. Any difference is an error.

Fields (S frames, H x W = the reference cache's resolution, i.e. VGGT's):
    dynamic_score       (S,H,W) f32 [0,1]  Easi3R's cluster-refined attention dynamic map (the map its own
                                           mask thresholds); what eval/run_mask_eval.py reads by default
    dynamic_score_raw   (S,H,W) f32 [0,1]  attention product before Easi3R's KMeans clustering
    dynamic_score_unnorm (S,H,W) f32 [0,1] dynamic_score_raw before Easi3R's per-frame min-max: comparable
                                           across the frames of a sequence (static frames stay low)
    easi3r_term_<name>  (S,H,W) f16        Easi3R's four attention terms before any scaling, <name> in
                                           run.easi3r_model.TERMS (cross_att_k_{i,j}_{mean,var}; "_var" is a
                                           std across pairs). run.easi3r_model.combine_terms on them gives
                                           dynamic_score_unnorm back (up to resampling); pass another
                                           normalize= to try other normalisations without the GPU
    score_fields (7,), score_normalization (7,)  normalisation of each score field: "per_frame_minmax"
                                           (dynamic_score, dynamic_score_raw), "per_sequence_factors"
                                           (dynamic_score_unnorm) or "none" (the four easi3r_term_*);
                                           see README: Easi3R / Normalisation
    dynamic_mask_easi3r (S,H,W) bool       Easi3R's own final binary mask
    easi3r_threshold    ()      f32        its adaptive multi-Otsu threshold on the score
    sam2_refine         ()      bool       SAM2 segmentation refinement used (default False)
    frame_names (S,), [frame_indices (S,)], condition (the sequence's), [degrade_params (degraded only)],
    scene, dataset, split, runtime_s, easi3r_commit,
    backbone, weights, scene_graph, n_pairs, easi3r_hw (2,), native_wh (2,), ref_model, cache_version
Resampling: Easi3R's 512-px centre crop is undone (rows / cols it cropped away are edge-padded), the map is
resized to the native image, then resized + cropped to VGGT's grid with eval/run_realx3d_eval.py's
vggt_like_resize rule (scores bilinear, the binary mask nearest via vggt_like_resize itself).
"""
import argparse
import os
import time
import warnings

import numpy as np
import yaml
from PIL import Image

from data.degraded import CLEAN_CONDITION, degraded_root, is_degraded, sequence_name
from data.tum import DEFAULT_NUM_FRAMES as TUM_NUM_FRAMES, DEFAULT_STRIDE as TUM_STRIDE
from run.lite_cache import add_lite_args, keeps as lite_keeps, use_lite
from run.easi3r_model import EASI3R_SIZE      # light module: torch / Easi3R are imported inside its functions
from run.npz_io import savez_atomic

DATASETS = ("sintel", "tum", "realx3d")
CACHE_VERSION = 3          # 2: + dynamic_score_unnorm, score_fields / score_normalization; 3: + easi3r_term_*
SCORE_KEYS = {"dynamic_score": "score", "dynamic_score_raw": "score_raw",       # npz field -> run_easi3r key
              "dynamic_score_unnorm": "score_unnorm"}
SCORE_NORMALIZATION = {                                                           # stored in every file
    "dynamic_score": "per_frame_minmax",            # Easi3R min-max normalises each frame to [0,1]
    "dynamic_score_raw": "per_frame_minmax",
    "dynamic_score_unnorm": "per_sequence_factors",  # no per-frame step; its 4 factors are min-max
}                                                    # normalised over the whole sequence
TERM_PREFIX = "easi3r_term_"                         # + run.easi3r_model.TERMS names, float16, normalisation "none"
FP16_TINY = float(np.finfo(np.float16).tiny)         # smallest normal float16 (6.1e-5)


def term_field(name):
    return TERM_PREFIX + name


def check_fp16(field, x, max_subnormal=0.01):
    """Warn if a float32 term loses precision as float16 (overflow, or many nonzero values below the
    smallest normal float16, where precision drops)."""
    a = np.abs(x)
    if a.max() > np.finfo(np.float16).max:
        warnings.warn(f"{field}: values up to {a.max():.3g} overflow float16", stacklevel=2)
    tiny = float(((a > 0) & (a < FP16_TINY)).mean())
    if tiny > max_subnormal:
        warnings.warn(f"{field}: {tiny:.1%} of values are below float16's smallest normal ({FP16_TINY:.1e}) "
                      "and keep only a few significant bits", stacklevel=2)
PATCH = 14                 # VGGT patch size (vggt_like_resize rounds the height to a multiple of it)
MAX_CROP_FRAC = 0.05       # warn if Easi3R's crop throws away more than this fraction of rows / cols


class FrameMismatchError(RuntimeError):
    pass


# ---------------------------------------------------------------- jobs + sequences (existing loaders)
def list_jobs(dataset, cfg, args):
    """-> list of job keys: scene id (sintel / tum) or (condition, scene) (realx3d)."""
    root = cfg.get(f"{dataset}_root")
    if not root:
        raise KeyError(f"{args.paths} has no '{dataset}_root'")
    if dataset == "realx3d":
        from data.realx3d import list_conditions, list_scenes
        return [(c, s) for c in (args.conditions or list_conditions(root, args.res))
                for s in list_scenes(root, c, args.res) if args.scenes is None or s in args.scenes]
    from run.cache_vggt_dynamic import list_dataset_scenes
    return [s for s in list_dataset_scenes(dataset, root, args) if args.scenes is None or s in args.scenes]


def load_seq(dataset, cfg, job, args):
    root = cfg[f"{dataset}_root"]
    if dataset == "realx3d":
        from data.realx3d import load_sequence
        return load_sequence(root, job[0], job[1], args.split, args.res, max_frames=args.max_frames)
    from run.cache_vggt_dynamic import load_dataset_sequence
    droot = degraded_root(cfg["cache_root"], dataset) if is_degraded(getattr(args, "condition", None)) else None
    return load_dataset_sequence(dataset, root, job, args, degraded_root=droot)


# ---------------------------------------------------------------- reference cache + frame matching
def ref_path(cfg, ref_model, dataset, seq):
    """Reference cache: the sequence's own name; for a degraded condition the clean scene's cache."""
    name = seq.scene if getattr(seq, "degraded_dir", None) else seq.name
    return os.path.join(cfg["cache_root"], ref_model, dataset, name + ".npz")


def ref_condition(seq):
    """The condition the reference cache must have: the sequence's, or "dynamic" for a degraded variant."""
    return CLEAN_CONDITION if getattr(seq, "degraded_dir", None) else seq.condition


def read_reference(path):
    """-> dict(frame_names list, frame_indices (S,) or None, hw (H, W), condition str)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no reference cache {path}: run VGGT on this sequence first "
                                "(Easi3R must use the same frames)")
    z = np.load(path, allow_pickle=False)
    for k in ("depth", "dynamic_score", "images"):                # images: (S,3,H,W)
        if k in z.files:
            hw = tuple(int(v) for v in z[k].shape[-2:])
            break
    else:
        raise KeyError(f"{path}: no depth / dynamic_score / images to read VGGT's resolution from")
    return {"frame_names": [str(n) for n in z["frame_names"]],
            "frame_indices": np.asarray(z["frame_indices"]) if "frame_indices" in z.files else None,
            "hw": hw, "condition": str(z["condition"])}


def check_frames(seq, ref, path):
    """Raise FrameMismatchError unless seq has exactly the reference cache's frames (and condition)."""
    names = list(seq.frame_names)
    if names != ref["frame_names"]:
        i = next((k for k, (a, b) in enumerate(zip(names, ref["frame_names"])) if a != b),
                 min(len(names), len(ref["frame_names"])))
        hint = ""
        if ref["frame_indices"] is not None and len(ref["frame_indices"]) > 1:
            fi = ref["frame_indices"]
            hint = (f"\n  reference frame_indices start at {fi[0]} with step {fi[1] - fi[0]} "
                    f"({len(fi)} frames): pass the same subsampling flags VGGT was cached with "
                    "(e.g. --tum_start / --tum_stride / --tum_num_frames / --max_frames)")
        raise FrameMismatchError(
            f"{seq.name}: frames differ from {path}\n  loader : {len(names)} frames, first difference at "
            f"{i}: {names[i] if i < len(names) else '<end>'}\n  cache  : {len(ref['frame_names'])} frames, "
            f"{ref['frame_names'][i] if i < len(ref['frame_names']) else '<end>'}{hint}")
    fi = getattr(seq, "frame_indices", None)
    if ref["frame_indices"] is not None and fi is not None and not np.array_equal(np.asarray(fi), ref["frame_indices"]):
        raise FrameMismatchError(f"{seq.name}: frame_names match but frame_indices differ from {path}")
    if ref_condition(seq) != ref["condition"]:
        raise FrameMismatchError(f"{seq.name}: condition '{ref_condition(seq)}' vs '{ref['condition']}' in {path}")


def native_size(image_paths):
    """(W, H) shared by all frames; refuses EXIF-rotated images (Easi3R applies EXIF orientation, VGGT doesn't)."""
    sizes = set()
    for p in image_paths:
        with Image.open(p) as im:
            if im.getexif().get(0x0112, 1) not in (0, 1):
                raise ValueError(f"{p}: EXIF orientation set; Easi3R and VGGT would see different images")
            sizes.add(im.size)
    if len(sizes) != 1:
        raise ValueError(f"frames have different sizes: {sorted(sizes)}")
    return sizes.pop()


# ---------------------------------------------------------------- resampling
def easi3r_geometry(native_wh, size=EASI3R_SIZE):
    """Easi3R's load_images(size=512, crop=True) (dust3r/utils/image.py:crop_img) as numbers:
    -> resized (W_r, H_r), crop box (left, top, right, bottom) in the resized image."""
    W1, H1 = native_wh
    S = max(W1, H1)
    W, H = (int(round(x * size / S)) for x in (W1, H1))
    cx, cy = W // 2, H // 2
    halfw, halfh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
    if W == H:                                       # square_ok=False: square images are cropped to 4:3
        halfh = 3 * halfw / 4
    box = tuple(int(round(v)) for v in (cx - halfw, cy - halfh, cx + halfw, cy + halfh))   # as PIL's crop
    return (W, H), box


def vggt_hw(native_wh):
    """(H, W) VGGT's load_and_preprocess_images (mode="crop") produces - vggt_like_resize's rule."""
    from eval.run_realx3d_eval import VGGT_WIDTH
    W, H = native_wh
    new_h = int(round(H * (VGGT_WIDTH / W) / PATCH) * PATCH)
    return min(new_h, VGGT_WIDTH), VGGT_WIDTH


def vggt_like_resize_float(x, out_hw, resample=Image.BILINEAR):
    """eval/run_realx3d_eval.py:vggt_like_resize with a choice of filter, for float maps (its own is
    nearest-neighbour). Same width->518, height->multiple of 14, centre-crop rule; raises instead of
    silently resizing if the result isn't out_hw."""
    from eval.run_realx3d_eval import VGGT_WIDTH
    H, W = x.shape
    new_h = int(round(H * (VGGT_WIDTH / W) / PATCH) * PATCH)
    d = np.asarray(Image.fromarray(x).resize((VGGT_WIDTH, new_h), resample))
    if new_h > VGGT_WIDTH:
        top = (new_h - VGGT_WIDTH) // 2
        d = d[top:top + VGGT_WIDTH]
    if d.shape != tuple(out_hw):
        raise ValueError(f"resized to {d.shape}, expected VGGT's {tuple(out_hw)}")
    return d


def uncrop_to_native(x, native_wh, resample):
    """(h_e, w_e) map on Easi3R's cropped grid -> (H, W) on the native image grid."""
    (W_r, H_r), (l, t, r, b) = easi3r_geometry(native_wh)
    if x.shape != (b - t, r - l):
        raise ValueError(f"Easi3R map is {x.shape}, expected {(b - t, r - l)} for a {native_wh} image")
    x = np.pad(x, ((t, H_r - b), (l, W_r - r)), mode="edge")                # (H_r, W_r)
    return np.asarray(Image.fromarray(x).resize(tuple(native_wh), resample))


def score_to_vggt(score, native_wh, out_hw, clip=True):
    """(S,h_e,w_e) float on Easi3R's grid -> (S,H,W) f32 on VGGT's (bilinear), clipped to [0,1] if clip."""
    out = np.stack([vggt_like_resize_float(uncrop_to_native(s.astype(np.float32), native_wh, Image.BILINEAR),
                                           out_hw, Image.BILINEAR) for s in score]).astype(np.float32)
    return np.clip(out, 0, 1) if clip else out


def mask_to_vggt(mask, native_wh, out_hw):
    """(S,h_e,w_e) bool on Easi3R's grid -> (S,H,W) bool on VGGT's (nearest, via vggt_like_resize)."""
    from eval.run_realx3d_eval import vggt_like_resize
    out = []
    for m in mask:
        m_vggt = vggt_like_resize(uncrop_to_native(m.astype(np.uint8), native_wh, Image.NEAREST), out_hw) > 0
        if m_vggt.shape != tuple(out_hw):
            raise ValueError(f"mask resized to {m_vggt.shape}, expected {tuple(out_hw)}")
        out.append(m_vggt)
    return np.stack(out)


def to_vggt_res(score, mask, native_wh, out_hw):
    """score (S,h_e,w_e) float, mask (S,h_e,w_e) bool on Easi3R's grid -> (S,H,W) f32 [0,1], (S,H,W) bool."""
    return score_to_vggt(score, native_wh, out_hw), mask_to_vggt(mask, native_wh, out_hw)


def crop_warning(name, native_wh):
    (W_r, H_r), (l, t, r, b) = easi3r_geometry(native_wh)
    frac = max(1 - (r - l) / W_r, 1 - (b - t) / H_r)
    if frac > MAX_CROP_FRAC:
        warnings.warn(f"{name}: Easi3R's crop drops {frac:.0%} of the image; those pixels get edge-padded "
                      "scores", stacklevel=2)


# ---------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml (cache_root, <dataset>_root, "
                                                   "optional easi3r_root)")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--scenes", nargs="*", default=None, help="restrict to these scene ids")
    ap.add_argument("--ref_model", default="vggt", help="frames + resolution come from "
                                                        "<cache_root>/<ref_model>/<dataset>/<seq>.npz")
    # subsampling: same flags + defaults as run/cache_vggt.py and run/cache_vggt_dynamic.py
    ap.add_argument("--max_frames", type=int, default=30, help="Sintel / RealX3D: evenly spaced frames")
    ap.add_argument("--sintel_pass", default="final")
    ap.add_argument("--tum_num_frames", type=int, default=TUM_NUM_FRAMES)
    ap.add_argument("--tum_stride", type=int, default=TUM_STRIDE)
    ap.add_argument("--tum_start", type=int, default=0)
    ap.add_argument("--tum_max_dt", type=float, default=0.02)
    ap.add_argument("--res", default="data_4", help="RealX3D resolution folder")
    ap.add_argument("--split", default="train", help="RealX3D split: train = degraded, val = clean reference")
    ap.add_argument("--conditions", nargs="*", default=None, help="RealX3D conditions")
    ap.add_argument("--condition", default=None,
                    help="Sintel / TUM degraded condition, e.g. dynamic__haze_3 (scripts/make_degraded.py); "
                         "writes <scene>__<condition>.npz. Default: clean")
    # Easi3R
    ap.add_argument("--easi3r_root", default=None, help="Easi3R checkout (default: paths config "
                                                        "'easi3r_root', else ../Easi3R)")
    ap.add_argument("--backbone", default="dust3r", choices=("dust3r", "monst3r"),
                    help="dust3r = fully training-free (default); monst3r = fine-tuned on dynamic data")
    ap.add_argument("--weights", default=None, help="checkpoint path (default: the backbone's file in "
                                                    "<easi3r_root>/checkpoints/)")
    ap.add_argument("--sam2_refine", action="store_true", help="Easi3R's SAM2 mask refinement (off by "
                                                               "default, for a fair comparison with VGGT4D)")
    ap.add_argument("--device", default="cuda")
    add_lite_args(ap)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="load sequences, check frames against the "
                                                           "reference cache, print; no torch / Easi3R")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    from run import easi3r_model as e3
    from run.cache_vggt_dynamic import degrade_params_field
    repo = args.easi3r_root or cfg.get("easi3r_root") or e3.default_repo()
    weights = args.weights or e3.CHECKPOINTS[args.backbone]
    out_dir = os.path.join(cfg["cache_root"], "easi3r", args.dataset)
    if is_degraded(args.condition) and args.dataset == "realx3d":
        raise SystemExit("--condition is for sintel / tum (RealX3D has its own --conditions)")

    lite = use_lite(args)
    jobs = list_jobs(args.dataset, cfg, args)
    print(f"{len(jobs)} sequences to process" + (f" [{args.condition}]" if is_degraded(args.condition) else "")
          + (" (lite caches)" if lite else ""))
    model, commit, n_bad = None, None, 0
    for job in jobs:
        try:
            seq = load_seq(args.dataset, cfg, job, args)
        except (FileNotFoundError, ValueError) as e:
            if not is_degraded(args.condition):
                raise
            done = os.path.join(out_dir, sequence_name(job, args.condition) + ".npz")
            if os.path.exists(done) and not args.overwrite and not args.dry_run:
                continue                                 # cached already (frames may have been deleted since)
            n_bad += 1                                   # degraded frames missing: report, do the others
            print(f"{args.dataset:7s} {job} PROBLEM: {e}")
            continue
        rp = ref_path(cfg, args.ref_model, args.dataset, seq)
        out_path = os.path.join(out_dir, seq.name + ".npz")

        if args.dry_run:
            try:
                ref = read_reference(rp)
                check_frames(seq, ref, rp)
                wh = native_size(seq.image_paths)
                _, (l, t, r, b) = easi3r_geometry(wh)
                status = f"frames OK  {wh[0]}x{wh[1]} -> easi3r {r - l}x{b - t} -> vggt {ref['hw'][1]}x{ref['hw'][0]}"
            except (FileNotFoundError, FrameMismatchError, KeyError, ValueError) as e:
                n_bad += 1
                status = f"PROBLEM: {e}"
            print(f"{args.dataset:7s} {seq.name:28s} {len(seq):3d} frames  {e3.count_pairs(len(seq)):4d} pairs  "
                  f"{status}  -> {out_path}")
            continue
        if os.path.exists(out_path) and not args.overwrite:
            continue

        ref = read_reference(rp)                     # fail loudly: missing cache / different frames
        check_frames(seq, ref, rp)
        wh = native_size(seq.image_paths)
        if vggt_hw(wh) != ref["hw"]:
            raise ValueError(f"{seq.name}: a {wh} image gives VGGT resolution {vggt_hw(wh)}, "
                             f"but {rp} is {ref['hw']}")
        crop_warning(seq.name, wh)

        if model is None:
            model = e3.load_model(repo, weights, args.device)
            commit = e3.repo_commit(repo)
        t0 = time.time()
        out = e3.run_easi3r(model, seq.image_paths, repo, device=args.device, sam2_refine=args.sam2_refine)
        runtime = time.time() - t0
        if [os.path.abspath(p) for p in out["instances"]] != [os.path.abspath(p) for p in seq.image_paths]:
            raise FrameMismatchError(f"{seq.name}: Easi3R returned frames in a different order")
        scores = {field: score_to_vggt(out[key], wh, ref["hw"]) for field, key in SCORE_KEYS.items()}
        mask = mask_to_vggt(out["mask"], wh, ref["hw"])
        terms = {}
        for name in e3.TERMS:                        # unscaled -> no clipping; stored as float16
            t = score_to_vggt(out["terms"][name], wh, ref["hw"], clip=False)
            check_fp16(term_field(name), t)
            terms[term_field(name)] = t.astype(np.float16)
        normalization = {**SCORE_NORMALIZATION, **{f: "none" for f in terms}}
        lite_extra = {}
        if lite:                                     # run/lite_cache.py: drop dynamic_score_raw
            dropped = sorted(f for f in scores if not lite_keeps("easi3r", f))
            scores = {f: v for f, v in scores.items() if lite_keeps("easi3r", f)}
            normalization = {f: v for f, v in normalization.items() if f not in dropped}
            lite_extra = {"lite": True, "lite_dropped": np.array(dropped, dtype=str)}

        extra = {"frame_indices": ref["frame_indices"]} if ref["frame_indices"] is not None else {}
        os.makedirs(out_dir, exist_ok=True)
        savez_atomic(
            out_path, **scores, **terms, dynamic_mask_easi3r=mask,
            score_fields=np.array(list(normalization)),
            score_normalization=np.array(list(normalization.values())),
            easi3r_threshold=np.float32(out["threshold"]), sam2_refine=bool(args.sam2_refine),
            frame_names=np.array(ref["frame_names"]), **extra, condition=seq.condition, **degrade_params_field(seq),
            scene=seq.scene, dataset=args.dataset, split=seq.split, runtime_s=runtime,
            easi3r_commit=commit, backbone=args.backbone, weights=os.path.basename(weights),
            scene_graph=out["scene_graph"], n_pairs=int(out["n_pairs"]),
            easi3r_hw=np.array(out["image_hw"]), native_wh=np.array(wh), ref_model=args.ref_model,
            cache_version=CACHE_VERSION, **lite_extra,
        )
        print(f"{args.dataset:7s} {seq.name:28s} {len(seq):3d} frames  {out['n_pairs']} pairs  "
              f"{runtime:.1f}s  dyn={mask.mean():.3f} -> {out_path}")
    if args.dry_run and n_bad:
        print(f"\n{n_bad} sequence(s) would fail (see PROBLEM lines)")
    elif n_bad:
        raise SystemExit(f"{n_bad} sequence(s) without degraded frames (see PROBLEM lines)")


if __name__ == "__main__":
    main()
