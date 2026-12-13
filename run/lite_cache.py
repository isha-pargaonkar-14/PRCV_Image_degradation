"""
Lite caches for the degraded Sintel / TUM conditions: only the fields the degraded evaluations read, so the
default grid fits on disk. Default ON with --condition <degraded>, OFF (and refused) for clean caches, whose
images / world points / per-layer stats the clean analyses and every lite reader's image fallback need.

Kept (everything else the model returns is dropped):
    all models : the GT / frame fields of run/cache_vggt_dynamic.py gt_fields (gt_c2w, gt_K, frame_names,
                 frame_indices, condition, degrade_params, ...), runtime_s, cache_version, and the scalars
                 each script adds (easi3r_threshold, backbone, ...)
    vggt       : extrinsic, intrinsic, depth, depth_conf
    vggt4d     : extrinsic, extrinsic_stage1, intrinsic, depth, depth_conf, dynamic_score, dyn_score_token,
                 dyn_threshold, dyn_mask_stage1, dyn_mask_refined, term_* (vggt4d_global), images
                 (uint8: run/cache_degscore.py computes its degradation cues from the DEGRADED pixels of the
                 VGGT4D cache, so they must be in it; also what scripts/mask_figures.py shows)
    easi3r     : dynamic_score, dynamic_score_unnorm, easi3r_term_* (easi3r_global), dynamic_mask_easi3r
                 (run_mask_eval, fit_degscore, final_degradation_eval read the last two)
Dropped: world_points, world_points_conf, images (VGGT), cam2world, dyn_map_raw, layer_* (per-layer stats),
    dynamic_score_raw. depth and depth_conf are stored as float16 (values above float16's max are clipped,
    with a warning); readers cast them to float32.
Marked with lite=True and lite_dropped (names of the dropped fields), so a reader can tell a lite cache
from an old one with missing fields (is_lite).

Usage:
    from run.lite_cache import add_lite_args, use_lite, lite_fields
    ap = add_lite_args(argparse.ArgumentParser())         # --lite / --no_lite
    lite = use_lite(args)                                 # default: on for a degraded --condition
    np.savez_compressed(path, **lite_fields("vggt", pred) if lite else pred, ...)
"""
import warnings

import numpy as np

from data.degraded import is_degraded

MODELS = ("vggt", "vggt4d", "easi3r")
KEEP = {
    "vggt": ("extrinsic", "intrinsic", "depth", "depth_conf"),
    "vggt4d": ("extrinsic", "extrinsic_stage1", "intrinsic", "depth", "depth_conf", "dynamic_score",
               "dyn_score_token", "dyn_threshold", "dyn_mask_stage1", "dyn_mask_refined", "images"),
    "easi3r": ("dynamic_score", "dynamic_score_unnorm", "dynamic_mask_easi3r"),
}
KEEP_PREFIXES = {"vggt": (), "vggt4d": ("term_",), "easi3r": ("easi3r_term_",)}
FLOAT16_FIELDS = ("depth", "depth_conf")
FP16_MAX = float(np.finfo(np.float16).max)


def add_lite_args(ap):
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--lite", dest="lite", action="store_true", default=None,
                   help="lite cache (run/lite_cache.py); default for a degraded --condition")
    g.add_argument("--no_lite", dest="lite", action="store_false",
                   help="full cache for a degraded --condition (every field, as the clean caches)")
    return ap


def use_lite(args):
    """--lite / --no_lite, else lite iff --condition is degraded. Lite clean caches are refused."""
    cond = getattr(args, "condition", None)
    lite = getattr(args, "lite", None)
    if lite is None:
        return is_degraded(cond)
    if lite and not is_degraded(cond):
        raise SystemExit("--lite is for degraded conditions only: clean caches keep every field (the lite "
                         "readers fall back to the clean cache's images)")
    return bool(lite)


def keeps(model, field):
    return field in KEEP[model] or field.startswith(KEEP_PREFIXES[model])


def to_float16(field, x):
    x = np.asarray(x, np.float32)
    big = np.abs(x) > FP16_MAX
    if big.any():
        warnings.warn(f"{field}: {big.mean():.2%} of values above float16's max ({FP16_MAX:g}) clipped",
                      stacklevel=3)
        x = np.clip(x, -FP16_MAX, FP16_MAX)
    return x.astype(np.float16)


def lite_fields(model, pred):
    """The model's prediction dict -> its lite subset (+ lite, lite_dropped); depth / depth_conf as float16."""
    if model not in KEEP:
        raise ValueError(f"no lite field list for {model!r}; choose from {MODELS}")
    out = {k: (to_float16(k, v) if k in FLOAT16_FIELDS else v) for k, v in pred.items() if keeps(model, k)}
    dropped = sorted(k for k in pred if not keeps(model, k))
    out.update(lite=True, lite_dropped=np.array(dropped, dtype=str))
    return out


def is_lite(z):
    """True for a lite cache (an open np.load handle or a dict)."""
    files = z.files if hasattr(z, "files") else z
    return "lite" in files and bool(z["lite"])
