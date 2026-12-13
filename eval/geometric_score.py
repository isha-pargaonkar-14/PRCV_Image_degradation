"""
Geometric motion score: cross-frame reprojection consistency of a model's OWN predicted depth and poses
(vggt, vggt4d caches), independent of attention. A static point back-projected from frame i and moved into
frame j with the predicted cameras lands where frame j's predicted depth says it should; a point on a moving
object does not. Registered in eval/mask_scores.py as the derived key "geometric", so every --score_key
reader (eval/run_mask_eval.py, scripts/tune_mask_threshold.py, scripts/mask_figures.py, the degraded
--condition evaluations) takes --score_key geometric for --model vggt / vggt4d, lite degraded caches included.

Usage:
    # fit sigma on the clean train-partition caches (done automatically on first use with the defaults below)
    python -m eval.geometric_score --paths configs/paths_<name>.yaml --model vggt
    python -m eval.geometric_score --paths configs/paths_<name>.yaml --model vggt4d --k 6 --recompute_scale
    python -m eval.geometric_score --paths configs/paths_<name>.yaml --model vggt --photometric --recompute_scale
    # then, like any derived key
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt --score_key geometric --dyn_thresh 0.5
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key geometric
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key geometric \
        --condition dynamic__haze_3                     # lite degraded caches; clean sigma + clean threshold

    from eval.geometric_score import geometric_errors, score_from_errors
    with np.load(path) as z:
        err = geometric_errors(z, k=4)                  # {"depth": (S,H,W), "photo": None, "n_valid": (S,H,W)}
    score = score_from_errors(err, sigma=0.03)          # (S,H,W) float32 in [0, 1]

Per frame i (S frames, H x W = VGGT resolution, cache fields depth (S,H,W), extrinsic (S,3,4) w2c OpenCV,
intrinsic (S,3,3) at the depth resolution):
    neighbours  the k nearest OTHER frames by frame_indices (or position), ties to the earlier frame; fewer
                if the sequence is shorter.
    reproject   X_i = depth_i(p) K_i^-1 [u, v, 1] (pixel u = column index, as run/cache_vggt4d.py unproject),
                X_j = w2c_j c2w_i X_i;  z = X_j.z,  p' = round(K_j X_j / z)  (nearest pixel: no blending of
                depths across an edge).
    out of view z <= 0, p' outside the image, or a non-finite / non-positive depth at either end: no
                evidence from that neighbour.
    occlusion   rel = (z - depth_j(p')) / depth_j(p') > occlusion_tol (default 0.1): the point is BEHIND
                frame j's surface (hidden there), no evidence. Ignored, not counted as motion.
    depth error e_ij = |rel| for the remaining neighbours.
    photometric (optional, --photometric at fit time) mean |I_i(p) - I_j(p')| over RGB in [0, 1], bilinear
                at p', on the same neighbours; needs the cache's images. Skipped (term = 0) on caches without
                images and on lite caches (run/lite_cache.py: VGGT lite drops images; VGGT4D lite keeps the
                DEGRADED images, which would make the score depend on the degradation's photometrics), so a
                clean threshold carries over to degraded caches only with the depth term; the default is off.
    aggregate   e_i(p) = median over the valid neighbours (NaN if none).
    score       s = 1 - exp(-(e / sigma + e_photo / sigma_photo)), in [0, 1); NaN error (no valid
                neighbour) -> 0 (no evidence of motion).
sigma (and sigma_photo): the --sigma_percentile (default 95) of e over GT-STATIC valid pixels of the
    TRAIN-partition clean caches of --scale_dataset (default sintel) that data.splits.use_for_tuning accepts
    (eval.mask_scores.tuning_sequences), seeded uniform sample of up to 500k pixels per sequence. A static
    pixel at that percentile scores 1 - 1/e = 0.63. Saved with k / occlusion_tol / photometric in
    <cache_root>/results/score_scales.json as {"<model>": {"geometric": {...}}}; every later read (eval, tuning,
    figures, degraded conditions) uses the SAVED settings, so all of them see the same score.
"""
import argparse
import datetime
import os
import types
import warnings

import numpy as np

GEOMETRIC = "geometric"
MODELS = ("vggt", "vggt4d")
REQUIRED = ("depth", "extrinsic", "intrinsic")
DEFAULT_K = 4
DEFAULT_OCCLUSION_TOL = 0.1
DEFAULT_SIGMA_PERCENTILE = 95.0
DEFAULT_SAMPLE_PER_SEQ = 500_000
MIN_SIGMA = 1e-6


# ----------------------------------------------------------------------------- geometry
def neighbours(frame_ids, k):
    """[i -> indices of the k nearest other frames by |frame_ids[j] - frame_ids[i]|] (stable: earlier first)."""
    ids = np.asarray(frame_ids, np.float64)
    out = []
    for i in range(len(ids)):
        d = np.abs(ids - ids[i])
        d[i] = np.inf
        order = np.argsort(d, kind="stable")
        out.append([int(j) for j in order[:min(k, len(ids) - 1)]])
    return out


def to4x4(w2c):
    T = np.eye(4)
    T[:3, :4] = np.asarray(w2c, np.float64)[:3, :4]
    return T


def reproject(depth_i, depth_j, w2c_i, w2c_j, K_i, K_j, occlusion_tol=DEFAULT_OCCLUSION_TOL):
    """Frame i's depth moved into frame j. -> dict of (H,W) arrays: rel ((z - d_j) / d_j, NaN where out of
    view), valid (in view, finite depths, not occluded), occluded, uj / vj (float pixel coords in j)."""
    H, W = depth_i.shape
    v, u = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    d = np.asarray(depth_i, np.float64)
    pix = np.stack([u, v, np.ones_like(u)], -1)                              # (H,W,3)
    X = (pix @ np.linalg.inv(np.asarray(K_i, np.float64)).T) * d[..., None]  # camera i
    T = to4x4(w2c_j) @ np.linalg.inv(to4x4(w2c_i))                           # camera i -> camera j
    Xj = X @ T[:3, :3].T + T[:3, 3]
    z = Xj[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = Xj @ np.asarray(K_j, np.float64).T
        uj, vj = p[..., 0] / z, p[..., 1] / z
    ok = np.isfinite(d) & (d > 0) & np.isfinite(z) & (z > 1e-9) & np.isfinite(uj) & np.isfinite(vj)
    ui = np.where(ok, np.rint(uj), -1).astype(np.int64)
    vi = np.where(ok, np.rint(vj), -1).astype(np.int64)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    dj = np.full((H, W), np.nan)
    dj[ok] = np.asarray(depth_j, np.float64)[vi[ok], ui[ok]]
    ok &= np.isfinite(dj) & (dj > 0)
    rel = np.full((H, W), np.nan)
    rel[ok] = (z[ok] - dj[ok]) / dj[ok]
    occluded = ok & (rel > occlusion_tol)
    return {"rel": rel, "valid": ok & ~occluded, "occluded": occluded, "uj": uj, "vj": vj}


def sample_bilinear(img, u, v):
    """img (C,H,W) float at float pixel coords (H,W) (clamped to the image) -> (C,H,W)."""
    C, H, W = img.shape
    u = np.clip(np.nan_to_num(u), 0, W - 1)
    v = np.clip(np.nan_to_num(v), 0, H - 1)
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    u1, v1 = np.minimum(u0 + 1, W - 1), np.minimum(v0 + 1, H - 1)
    wu, wv = u - u0, v - v0
    top = img[:, v0, u0] * (1 - wu) + img[:, v0, u1] * wu
    bot = img[:, v1, u0] * (1 - wu) + img[:, v1, u1] * wu
    return top * (1 - wv) + bot * wv


def fields(z):
    """{name: array} of what the score reads from an open cache / dict; KeyError naming missing fields."""
    files = z.files if hasattr(z, "files") else list(z)
    missing = [k for k in REQUIRED if k not in files]
    if missing:
        raise KeyError(f"no {', '.join(missing)} in cache (geometric needs a vggt / vggt4d cache)")
    out = {"depth": np.asarray(z["depth"], np.float32), "extrinsic": np.asarray(z["extrinsic"], np.float64),
           "intrinsic": np.asarray(z["intrinsic"], np.float64)}
    if out["depth"].ndim == 4:                                   # (S,H,W,1), as VGGT's raw output
        out["depth"] = out["depth"][..., 0]
    S = len(out["depth"])
    ids = np.asarray(z["frame_indices"]) if "frame_indices" in files else np.arange(S)
    out["frame_ids"] = ids if len(ids) == S else np.arange(S)
    from run.lite_cache import is_lite
    out["images"] = None
    if "images" in files and not is_lite(z):
        out["images"] = np.asarray(z["images"], np.float32) / 255.0      # (S,3,H,W)
    return out


def has_inputs(z):
    files = z.files if hasattr(z, "files") else list(z)
    return all(k in files for k in REQUIRED)


def geometric_errors(z, k=DEFAULT_K, occlusion_tol=DEFAULT_OCCLUSION_TOL, photometric=False):
    """Per-pixel median reprojection errors of a cache (open npz or dict).
    -> {"depth": (S,H,W) float32 relative depth error (NaN: no valid neighbour), "photo": (S,H,W) float32 or
    None (photometric off, or no usable images), "n_valid": (S,H,W) uint8 valid neighbours}."""
    f = fields(z)
    depth, w2c, K = f["depth"], f["extrinsic"], f["intrinsic"]
    S, H, W = depth.shape
    if len(w2c) != S or len(K) != S:
        raise ValueError(f"{len(w2c)} extrinsics / {len(K)} intrinsics for {S} depth maps")
    imgs = f["images"] if photometric else None
    if imgs is not None and imgs.shape[-2:] != (H, W):
        warnings.warn(f"images {imgs.shape[-2:]} != depth {(H, W)}: photometric term skipped", stacklevel=2)
        imgs = None
    nb = neighbours(f["frame_ids"], k)
    err_d = np.full((S, H, W), np.nan, np.float32)
    err_p = np.full((S, H, W), np.nan, np.float32) if imgs is not None else None
    n_valid = np.zeros((S, H, W), np.uint8)
    for i in range(S):
        if not nb[i]:
            continue
        ed = np.full((len(nb[i]), H, W), np.nan)
        ep = np.full((len(nb[i]), H, W), np.nan) if imgs is not None else None
        for n, j in enumerate(nb[i]):
            r = reproject(depth[i], depth[j], w2c[i], w2c[j], K[i], K[j], occlusion_tol)
            ok = r["valid"]
            ed[n][ok] = np.abs(r["rel"][ok])
            if ep is not None:
                diff = np.abs(imgs[i] - sample_bilinear(imgs[j], r["uj"], r["vj"])).mean(0)
                ep[n][ok] = diff[ok]
        n_valid[i] = np.isfinite(ed).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN pixels (no valid neighbour)
            err_d[i] = np.nanmedian(ed, 0)
            if ep is not None:
                err_p[i] = np.nanmedian(ep, 0)
    return {"depth": err_d, "photo": err_p, "n_valid": n_valid}


def score_from_errors(errors, sigma, sigma_photo=None):
    """1 - exp(-(e / sigma + e_photo / sigma_photo)) as float32 in [0, 1]; NaN errors contribute 0."""
    x = np.nan_to_num(errors["depth"], nan=0.0) / max(float(sigma), MIN_SIGMA)
    if errors.get("photo") is not None and sigma_photo is not None:
        x = x + np.nan_to_num(errors["photo"], nan=0.0) / max(float(sigma_photo), MIN_SIGMA)
    return (1.0 - np.exp(-x)).astype(np.float32)


def geometric_score(z, entry):
    """(S,H,W) float32 score of a cache with the saved settings + sigma(s) of a score_scales.json entry."""
    err = geometric_errors(z, int(entry["k"]), float(entry["occlusion_tol"]), bool(entry["photometric"]))
    return score_from_errors(err, entry["sigma"], entry.get("sigma_photo"))


# ----------------------------------------------------------------------------- train-only sigma fit
def default_gt_args():
    from data.sintel_masks import DEFAULT_EPE_THRESH
    return types.SimpleNamespace(epe_thresh=DEFAULT_EPE_THRESH, no_occlusions=False, score_key="depth")


def static_gt(z, dataset, cfg, shape):
    """GT-static & valid (S,H,W) bool for a cache (eval.run_mask_eval.gt_for_cache)."""
    from eval.run_mask_eval import gt_for_cache
    gt, valid = gt_for_cache(z, dataset, cfg, default_gt_args(), shape=shape)
    return valid & ~gt


def fit_sigma(files, dataset, cfg, k=DEFAULT_K, occlusion_tol=DEFAULT_OCCLUSION_TOL, photometric=False,
              percentile=DEFAULT_SIGMA_PERCENTILE, sample_per_seq=DEFAULT_SAMPLE_PER_SEQ, seed=0, static_fn=None):
    """{"sigma", "sigma_photo" (None if photometric off / no images), "n_static_pixels"} = the percentile of
    the per-pixel errors over the GT-static pixels (with a valid neighbour) of the given caches.
    static_fn(z, shape) -> (S,H,W) bool overrides the GT lookup (tests)."""
    if not 0 < percentile <= 100:
        raise ValueError(f"sigma percentile must be in (0, 100], got {percentile}")
    rng = np.random.default_rng(seed)
    samples = {"depth": [], "photo": []}
    n_static = 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            err = geometric_errors(z, k, occlusion_tol, photometric)
            static = static_fn(z, err["depth"].shape) if static_fn else static_gt(z, dataset, cfg, err["depth"].shape)
        for name in ("depth", "photo"):
            e = err[name]
            if e is None:
                continue
            x = e[static & np.isfinite(e)]
            if name == "depth":
                n_static += x.size
            if x.size > sample_per_seq:
                x = rng.choice(x, sample_per_seq, replace=False)
            samples[name].append(x.astype(np.float32))
    xd = np.concatenate(samples["depth"]) if samples["depth"] else np.empty(0)
    if not xd.size:
        raise ValueError("no GT-static pixel with a valid neighbour in the train caches: cannot fit sigma")
    sig = {"sigma": max(float(np.percentile(xd, percentile)), MIN_SIGMA), "sigma_photo": None,
           "n_static_pixels": int(n_static)}
    if photometric:
        xp = np.concatenate(samples["photo"]) if samples["photo"] else np.empty(0)
        if xp.size:
            sig["sigma_photo"] = max(float(np.percentile(xp, percentile)), MIN_SIGMA)
        else:
            warnings.warn("photometric: no train cache has images; fitted the depth term only", stacklevel=2)
    return sig


def settings(k=DEFAULT_K, occlusion_tol=DEFAULT_OCCLUSION_TOL, photometric=False,
             percentile=DEFAULT_SIGMA_PERCENTILE):
    return {"k": int(k), "occlusion_tol": float(occlusion_tol), "photometric": bool(photometric),
            "sigma_percentile": float(percentile)}


def get_geometric_scale(cfg, model, scale_dataset="sintel", recompute=False, fit_if_missing=True,
                        requested=None):
    """The saved score_scales.json[model]["geometric"] entry, fitted on the clean train caches on first use
    (or with recompute). requested = settings(...) to check against a saved entry (None: accept the saved
    one); a mismatch is an error unless recompute. None if missing and not fit_if_missing."""
    from data.degraded import cache_files
    from eval.mask_scores import read_scales, scales_path, tuning_sequences, write_scale
    cache_root = cfg["cache_root"]
    entry = read_scales(cache_root).get(model, {}).get(GEOMETRIC)
    if entry is not None and not recompute:
        if requested is not None:
            diff = {key: (entry.get(key), v) for key, v in requested.items() if entry.get(key) != v}
            if diff:
                raise ValueError(f"{scales_path(cache_root)} has {model} geometric with other settings "
                                 f"(saved, asked) {diff}: pass --recompute_scale (and re-tune its threshold)")
        return entry
    if not fit_if_missing and not recompute:
        return None
    if model not in MODELS:
        warnings.warn(f"geometric is meant for {MODELS} caches (predicted depth + poses), not {model!r}",
                      stacklevel=2)
    req = requested or settings()
    files = cache_files(cache_root, model, scale_dataset)          # clean caches only
    train = tuning_sequences(files, scale_dataset)
    if not train:
        raise FileNotFoundError(f"no train-partition (use_for_tuning) caches in "
                                f"{os.path.join(cache_root, model, scale_dataset)} to fit the geometric sigma")
    sig = fit_sigma(train, scale_dataset, cfg, req["k"], req["occlusion_tol"], req["photometric"],
                    req["sigma_percentile"])
    entry = {**req, **sig, "sample_per_sequence": DEFAULT_SAMPLE_PER_SEQ, "dataset": scale_dataset,
             "pixels": "GT-static valid pixels (eval.run_mask_eval.gt_for_cache), default epe / occlusions",
             "rule": "data.splits.use_for_tuning (train, seen types)",
             "sequences": [os.path.splitext(os.path.basename(f))[0] for f in train], "n_sequences": len(train),
             "created": datetime.datetime.now().isoformat(timespec="seconds")}
    write_scale(cache_root, model, GEOMETRIC, entry)
    print(f"geometric: sigma={entry['sigma']:.4g}" + (f" sigma_photo={entry['sigma_photo']:.4g}"
                                                      if entry["sigma_photo"] else "")
          + f" (p{req['sigma_percentile']:g} of {sig['n_static_pixels']} static pixels, {len(train)} train "
          f"sequences of {scale_dataset}) -> {scales_path(cache_root)}")
    return entry


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description="Fit / show the train-only sigma of the geometric score.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt", help="vggt or vggt4d (reads <cache_root>/<model>/<dataset>/)")
    ap.add_argument("--scale_dataset", default="sintel")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="neighbour frames per frame")
    ap.add_argument("--occlusion_tol", type=float, default=DEFAULT_OCCLUSION_TOL,
                    help="projected depth > (1 + this) x neighbour depth = occluded, ignored")
    ap.add_argument("--photometric", action="store_true",
                    help="add the photometric term (clean caches with images only; skipped on lite caches)")
    ap.add_argument("--sigma_percentile", type=float, default=DEFAULT_SIGMA_PERCENTILE)
    ap.add_argument("--recompute_scale", action="store_true")
    args = ap.parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    req = settings(args.k, args.occlusion_tol, args.photometric, args.sigma_percentile)
    entry = get_geometric_scale(cfg, args.model, args.scale_dataset, args.recompute_scale, requested=req)
    print({k: entry[k] for k in ("k", "occlusion_tol", "photometric", "sigma_percentile", "sigma",
                                 "sigma_photo", "n_sequences")})


if __name__ == "__main__":
    main()
