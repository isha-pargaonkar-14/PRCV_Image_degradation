"""
Derived dynamic scores, built from raw terms stored in the caches, selectable with --score_key like a
stored field (eval/run_mask_eval.py, scripts/tune_mask_threshold.py, scripts/mask_figures.py).

Usage:
    from eval.mask_scores import DERIVED_KEYS, prepare_score, load_score
    scale = prepare_score(cfg, "easi3r", "easi3r_global")      # fits / loads the train-only scale (or None)
    with np.load(path, allow_pickle=False) as z:
        score = load_score(z, "easi3r_global", scale)          # (S,H,W) float32; stored keys pass through
    needs_scale("vggt4d_global")                               # True: prepare_score must return its scale

Fit the scale explicitly (normally done on first use):
    python -m eval.mask_scores --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global
    python -m eval.mask_scores --paths configs/paths_<name>.yaml --model easi3r --scale_percentiles 0 100 --recompute_scale
    python -m eval.mask_scores --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global
    python -m eval.mask_scores --paths configs/paths_<name>.yaml --model vggt --score_key geometric
    python -m eval.mask_scores --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_lr

Derived keys:
    easi3r_global  (easi3r caches, v3: easi3r_term_*)
        Easi3R's dynamic product run.easi3r_model.combine_terms,
            (1 - a) * b * c * (1 - d),   a, b, c, d = cross_att_k_i_mean, _i_var, _j_mean, _j_var,
        but every term is scaled with ONE fixed (lo, hi) instead of Easi3R's per-sequence min-max:
            term' = clip((term - lo_t) / (hi_t - lo_t), 0, 1)      (0 if hi_t == lo_t)
        (lo_t, hi_t) = the --scale_percentiles (default 1 99; 0 100 = plain min / max) of term t, so a
        few outlier pixels cannot squash the scale; values outside it are clipped to [0, 1]. Percentiles
        0 / 100 are exact; others come from a seeded uniform sample of up to 500k finite pixels per
        sequence and term. Computed over the TRAIN-partition sequences of
        --scale_dataset (default sintel) that data.splits.use_for_tuning accepts (seen degradation types
        only), so no held-out scene or unseen degradation ever shapes the scale. Saved once per model, with
        the percentiles used, in <cache_root>/results/score_scales.json and reused by every later run
        (--recompute_scale to refit; asking for other percentiles than the saved ones is an error).
    vggt4d_global  (vggt4d caches, v2 or lite degraded: term_mean1, term_var1, term_mean2, term_mean3, term_var3)
        The VGGT4D analogue of easi3r_global: VGGT4D's combination (as vggt4d_unnorm below)
            dyn = (1 - mean1) * (1 - var1) * mean2 * (1 - mean3) * var3
        of the five terms, each scaled with ONE fixed train-only (lo, hi) and clipped to [0, 1] exactly as
        for easi3r_global (same --scale_percentiles, sampling, train-partition rule, score_scales.json
        entry {"vggt4d": {"vggt4d_global": ...}}, mismatch error and --recompute_scale), with no per-frame
        min-max of the terms or of the product. Scaled and combined at token resolution (where the terms
        are stored and the percentiles fitted), then upsampled to (H, W) as vggt4d_unnorm. Every factor is
        then in [0, 1], so the score is in [0, 1] and its ordering is meaningful across frames and scenes.
    geometric  (vggt / vggt4d caches, clean or lite degraded: depth, extrinsic, intrinsic; images optional)
        Cross-frame reprojection consistency of the model's own predicted depth and poses, independent of
        attention (eval/geometric_score.py): median over the k nearest frames of the relative depth error of
        frame i's back-projected depth against frame j's (occluded / out-of-view neighbours ignored), mapped
        to 1 - exp(-err / sigma) in [0, 1). sigma = a percentile of the error on GT-static pixels of the
        train-partition clean caches, saved with the score's settings under
        {"<model>": {"geometric": {...}}} in score_scales.json (percentile options above do not apply;
        python -m eval.geometric_score refits with other settings).
    fused_rule_max, fused_rule_mean, fused_rule_product, fused_rule_conf, fused_rule_parallax,
    fused_rule_parallax_conf, fused_lr, fused_lr_noseq, fused_lr_reg, fused_lr_noseq_reg, fused_lr_deg
    (eval/fusion.py)
        The model's motion cues (attention = vggt4d_global / easi3r_global, geometric, depth confidence,
        camera parallax from the predicted poses, and Isha's degradation score) fused into one score, by a
        rule or a logistic regression fitted on the clean train-partition Sintel caches only. Saved once per
        model in <cache_root>/results/fusion/<model>.json (fitted on first use; --recompute_scale refits) and
        checked against the attention scale / geometric sigma it was fitted with.
    vggt4d_unnorm  (DEPRECATED, use vggt4d_global; vggt4d caches v2: term_* as above)
        VGGT4D's own combination (vggt4d/masks/dynamic_mask.py extract_dyn_map; run/vggt4d_layers.py
        vggt4d_dyn_map), at token resolution,
            dyn = (1 - mean1) * (1 - var1) * mean2 * (1 - mean3) * var3
        with the five RAW terms (no per-frame min-max of each term, and no min-max of the product),
        then bilinearly upsampled (align_corners=False, as VGGT4D upsamples its map) to the cache's
        (H, W). VGGT4D's KMeans clustering step is not applied (it is the analogue of Easi3R's
        dynamic_score_raw, not dynamic_score). CAUTION: raw terms are attention dot products, not
        numbers in [0, 1], so (1 - term) can be negative and the product's ordering is only meaningful
        where the factor signs are stable. On the real v2 caches they are not (term_mean1 14-26,
        term_var1 0.5-3, term_mean3 0.7-11: (1 - term) changes sign), so the score is meaningless there
        (train AUROC 0.51); kept only so earlier results can be reproduced.
        The scores are compared across frames and sequences as they are, so the threshold tuned by
        scripts/tune_mask_threshold.py is on this raw scale.
"""
import argparse
import datetime
import json
import os
import warnings

import numpy as np

from data.degraded import cache_files
from eval.fusion import FUSED_KEYS, is_fused

EASI3R_GLOBAL = "easi3r_global"
VGGT4D_GLOBAL = "vggt4d_global"
VGGT4D_UNNORM = "vggt4d_unnorm"                # deprecated: raw terms are not in [0, 1] (see above)
SCALED_KEYS = (EASI3R_GLOBAL, VGGT4D_GLOBAL)   # derived keys with a fitted train-only term scale
GEOMETRIC = "geometric"                      # eval/geometric_score.py (its own sigma entry, not a term scale)
DERIVED_KEYS = (EASI3R_GLOBAL, VGGT4D_GLOBAL, VGGT4D_UNNORM, GEOMETRIC) + FUSED_KEYS
VGGT4D_TERM_NAMES = ("mean1", "var1", "mean2", "mean3", "var3")
EASI3R_TERM_PREFIX = "easi3r_term_"          # run/cache_easi3r.py TERM_PREFIX
VGGT4D_TERM_PREFIX = "term_"                 # run/cache_vggt4d.py (Isha's v2 caches)
DEFAULT_SCALE_DATASET = "sintel"
DEFAULT_PERCENTILES = (1.0, 99.0)            # --scale_percentiles; (0, 100) = plain min / max
DEFAULT_SAMPLE_PER_SEQ = 500_000             # pixels per sequence and term sampled for the percentiles


def scales_path(cache_root):
    return os.path.join(cache_root, "results", "score_scales.json")


# ----------------------------------------------------------------------------- easi3r_global
def easi3r_term_names():
    from run.easi3r_model import TERMS       # light module (torch only inside its functions)
    return TERMS


def easi3r_terms(z):
    """{TERMS name: (S,H,W) float32} from an Easi3R cache; KeyError if the terms are missing."""
    return read_terms(z, EASI3R_GLOBAL)


def term_spec(score_key):
    """(field prefix, term names, cache version needed) of the terms a scaled key is built from."""
    if score_key == EASI3R_GLOBAL:
        return EASI3R_TERM_PREFIX, tuple(easi3r_term_names()), "easi3r cache_version >= 3"
    if score_key in (VGGT4D_GLOBAL, VGGT4D_UNNORM):
        return VGGT4D_TERM_PREFIX, VGGT4D_TERM_NAMES, "vggt4d cache_version >= 2"
    raise ValueError(f"{score_key!r} is not built from cached terms")


def read_terms(z, score_key):
    """{term name: float32 array} of score_key's terms from a cache; KeyError naming the missing fields."""
    prefix, names, need = term_spec(score_key)
    missing = [prefix + n for n in names if prefix + n not in z.files]
    if missing:
        raise KeyError(f"no {', '.join(missing)} in cache ({need} needed)")
    return {n: np.asarray(z[prefix + n], np.float32) for n in names}


def needs_scale(score_key):
    """True for derived keys that need prepare_score's fitted scale (easi3r_global, vggt4d_global, geometric,
    the fused keys)."""
    return score_key in SCALED_KEYS or score_key == GEOMETRIC or is_fused(score_key)


def tuning_sequences(files, dataset):
    """Paths of the cached sequences data.splits.use_for_tuning accepts (train partition, seen types)."""
    from eval.run_mask_eval import split_columns
    keep = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            scene = str(z["scene"])
            cond = str(z["condition"]) if "condition" in z.files else ""
        s = split_columns(dataset, scene, cond)
        if s["partition"] == "train" and not s["unseen_type"]:
            keep.append(f)
    return keep


def fit_easi3r_scale(files, percentiles=DEFAULT_PERCENTILES, sample_per_seq=DEFAULT_SAMPLE_PER_SEQ, seed=0):
    """fit_term_scale for the four Easi3R terms."""
    return fit_term_scale(files, EASI3R_GLOBAL, percentiles, sample_per_seq, seed)


def fit_term_scale(files, score_key, percentiles=DEFAULT_PERCENTILES, sample_per_seq=DEFAULT_SAMPLE_PER_SEQ,
                   seed=0):
    """{term: [lo, hi]} = the given percentiles of every term of score_key over the given sequences, one
    sequence in memory at a time. Percentile 0 / 100 are the exact min / max over all pixels; other
    percentiles come from a seeded uniform sample of up to sample_per_seq finite pixels per sequence
    (exact percentiles over all of Sintel would hold ~1.5 GB per term)."""
    p_lo, p_hi = check_percentiles(percentiles)
    prefix, names, _ = term_spec(score_key)
    lo = {t: np.inf for t in names}
    hi = {t: -np.inf for t in names}
    samples = {t: [] for t in names}
    rng = np.random.default_rng(seed)
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            for t in names:
                if prefix + t not in z.files:
                    raise KeyError(f"{os.path.basename(f)}: no {prefix + t} ({term_spec(score_key)[2]} needed)")
                x = np.asarray(z[prefix + t], np.float32)
                x = x[np.isfinite(x)]
                if x.size:
                    lo[t], hi[t] = min(lo[t], float(x.min())), max(hi[t], float(x.max()))
                    if x.size > sample_per_seq:
                        x = rng.choice(x, sample_per_seq, replace=False)
                    samples[t].append(x.copy())
                del x
    bad = [t for t in names if not np.isfinite(lo[t])]
    if bad:
        raise ValueError(f"cannot fit a scale for {bad}: no finite values")
    scale = {}
    for t in names:
        x = np.concatenate(samples[t])
        a = lo[t] if p_lo == 0 else float(np.percentile(x, p_lo))
        b = hi[t] if p_hi == 100 else float(np.percentile(x, p_hi))
        scale[t] = [a, b]
        del x
    flat = [t for t in names if scale[t][1] <= scale[t][0]]
    if flat:
        warnings.warn(f"{score_key}: {flat} have a zero range over the train sequences; scaled to 0 "
                      "(as run.easi3r_model.minmax_sequence does for a zero range)", stacklevel=2)
    return scale


def check_percentiles(percentiles):
    p_lo, p_hi = (float(v) for v in percentiles)
    if not 0 <= p_lo < p_hi <= 100:
        raise ValueError(f"scale percentiles must satisfy 0 <= lo < hi <= 100, got {percentiles}")
    return p_lo, p_hi


def fixed_minmax(x, lo, hi):
    """clip((x - lo) / (hi - lo), 0, 1); all zeros for a zero range (like minmax_sequence)."""
    if hi <= lo:
        return np.zeros_like(x, np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)


def easi3r_global(z, scale):
    """(S,H,W) float32 Easi3R product with each term scaled by the fixed train (lo, hi), clipped to [0,1]."""
    from run.easi3r_model import combine_terms
    terms = easi3r_terms(z)
    scaled = {t: fixed_minmax(x, *scale[t]) for t, x in terms.items()}
    return combine_terms(scaled, normalize=lambda x: x).astype(np.float32)


# ----------------------------------------------------------------------------- vggt4d_global / _unnorm
def vggt4d_terms(z):
    """{name: (S,h_tok,w_tok) float32} from a VGGT4D v2 (or lite degraded) cache; KeyError if missing."""
    return read_terms(z, VGGT4D_GLOBAL)


def vggt4d_product(t):
    """VGGT4D's combination of its five terms (extract_dyn_map), applied to whatever scale they're on."""
    return (1 - t["mean1"]) * (1 - t["var1"]) * t["mean2"] * (1 - t["mean3"]) * t["var3"]


def _linear_weights(n_in, n_out):
    """Source indices / weights of 1-D linear resampling, align_corners=False (torch's rule)."""
    x = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
    x = np.clip(x, 0, n_in - 1)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, (x - i0).astype(np.float32)


def upsample_bilinear(x, hw):
    """(S,h,w) -> (S,H,W) float32, bilinear with align_corners=False (= F.interpolate, mode='bilinear')."""
    x = np.asarray(x, np.float32)
    H, W = hw
    r0, r1, wr = _linear_weights(x.shape[1], H)
    c0, c1, wc = _linear_weights(x.shape[2], W)
    rows = x[:, r0] * (1 - wr)[None, :, None] + x[:, r1] * wr[None, :, None]           # (S,H,w)
    return (rows[:, :, c0] * (1 - wc) + rows[:, :, c1] * wc).astype(np.float32)


def cache_hw(z, hw=None):
    """(H, W) of a VGGT4D cache's per-pixel fields (lite degraded caches keep all three), or hw if given."""
    if hw is None:
        for k in ("dynamic_score", "dyn_mask_stage1", "depth"):
            if k in z.files:
                hw = z[k].shape[-2:]
                break
        else:
            raise KeyError("no dynamic_score / dyn_mask_stage1 / depth to read the image resolution from")
    return tuple(int(v) for v in hw)


def vggt4d_unnorm(z, hw=None):
    """DEPRECATED (use vggt4d_global). (S,H,W) float32 raw VGGT4D product, upsampled to the cache's
    dynamic_score resolution (or hw)."""
    terms = vggt4d_terms(z)
    return upsample_bilinear(vggt4d_product(terms), cache_hw(z, hw))


def vggt4d_global(z, scale, hw=None):
    """(S,H,W) float32 VGGT4D product of the five terms, each scaled by the fixed train (lo, hi) and clipped
    to [0, 1] at token resolution, then upsampled to the cache's resolution (or hw). In [0, 1]."""
    terms = vggt4d_terms(z)
    scaled = {n: fixed_minmax(x, *scale[n]) for n, x in terms.items()}
    return np.clip(upsample_bilinear(vggt4d_product(scaled), cache_hw(z, hw)), 0, 1)


# ----------------------------------------------------------------------------- scale file + dispatch
def read_scales(cache_root):
    p = scales_path(cache_root)
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return json.load(fh)


def write_scale(cache_root, model, score_key, entry):
    """Merge {model: {score_key: entry}} into score_scales.json (other entries are kept)."""
    data = read_scales(cache_root)
    data.setdefault(model, {})[score_key] = entry
    p = scales_path(cache_root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp, p)


def saved_percentiles(entry):
    """Percentiles of a saved scale (entries written before the option existed are plain min / max)."""
    return [float(v) for v in entry.get("percentiles", (0.0, 100.0))]


def get_easi3r_scale(cache_root, model, scale_dataset=DEFAULT_SCALE_DATASET, recompute=False,
                     fit_if_missing=True, percentiles=DEFAULT_PERCENTILES):
    """get_scale for easi3r_global."""
    return get_scale(cache_root, model, EASI3R_GLOBAL, scale_dataset, recompute, fit_if_missing, percentiles)


def get_scale(cache_root, model, score_key, scale_dataset=DEFAULT_SCALE_DATASET, recompute=False,
              fit_if_missing=True, percentiles=DEFAULT_PERCENTILES):
    """The saved train-only term scale of score_key (easi3r_global / vggt4d_global) for <model>, fitted and
    saved under score_scales.json[model][score_key] on first use (other entries are kept). None if missing
    and fit_if_missing is False. percentiles=None accepts whatever is saved; otherwise a saved scale with
    other percentiles is an error (thresholds tuned on it would silently change) unless recompute."""
    if score_key not in SCALED_KEYS:
        raise ValueError(f"{score_key!r} has no term scale (scaled keys: {', '.join(SCALED_KEYS)})")
    entry = read_scales(cache_root).get(model, {}).get(score_key)
    if entry is not None and not recompute:
        if percentiles is not None and saved_percentiles(entry) != list(check_percentiles(percentiles)):
            raise ValueError(f"{scales_path(cache_root)} has the {model} {score_key} scale at percentiles "
                             f"{saved_percentiles(entry)}, not {list(percentiles)}: pass --recompute_scale to "
                             "refit (and re-tune its threshold), or the saved percentiles")
        return entry["scale"]
    if not fit_if_missing and not recompute:
        return None
    percentiles = list(check_percentiles(percentiles if percentiles is not None else DEFAULT_PERCENTILES))
    files = cache_files(cache_root, model, scale_dataset)         # clean caches only, never degraded ones
    train = tuning_sequences(files, scale_dataset)
    if not train:
        raise FileNotFoundError(f"no train-partition (use_for_tuning) caches in "
                                f"{os.path.join(cache_root, model, scale_dataset)} to fit {score_key}")
    scale = fit_term_scale(train, score_key, percentiles)
    write_scale(cache_root, model, score_key, {
        "scale": scale, "percentiles": percentiles, "sample_per_sequence": DEFAULT_SAMPLE_PER_SEQ,
        "dataset": scale_dataset, "rule": "data.splits.use_for_tuning (train, seen types)",
        "sequences": [os.path.splitext(os.path.basename(f))[0] for f in train],
        "n_sequences": len(train), "created": datetime.datetime.now().isoformat(timespec="seconds")})
    print(f"{score_key}: fitted the term scale (percentiles {percentiles}) on {len(train)} train "
          f"sequences of {scale_dataset} -> {scales_path(cache_root)}")
    return scale


def prepare_score(cfg, model, score_key, scale_dataset=DEFAULT_SCALE_DATASET, recompute=False,
                  fit_if_missing=True, percentiles=DEFAULT_PERCENTILES):
    """Anything a score key needs once per run (the easi3r_global / vggt4d_global scale, the geometric
    score_scales.json entry, the fused keys' fit); None for other keys. percentiles do not apply to geometric."""
    if is_fused(score_key):
        from eval.fusion import get_fusion
        return get_fusion(cfg, model, score_key, scale_dataset, recompute, fit_if_missing, percentiles)
    if score_key == GEOMETRIC:
        from eval.geometric_score import get_geometric_scale
        return get_geometric_scale(cfg, model, scale_dataset, recompute, fit_if_missing)
    if score_key in SCALED_KEYS:
        return get_scale(cfg["cache_root"], model, score_key, scale_dataset, recompute, fit_if_missing,
                         percentiles)
    return None


def has_score(z, score_key):
    if is_fused(score_key):            # at least one cue source in this cache (load_score names a missing one)
        from eval.geometric_score import has_inputs
        files = z.files if hasattr(z, "files") else list(z)
        return has_inputs(z) or any(f.startswith((EASI3R_TERM_PREFIX, VGGT4D_TERM_PREFIX)) for f in files)
    if score_key == GEOMETRIC:
        from eval.geometric_score import has_inputs
        return has_inputs(z)
    if score_key in DERIVED_KEYS:
        prefix, names, _ = term_spec(score_key)
        return all(prefix + n in z.files for n in names)
    return score_key in z.files


def load_score(z, score_key, prepared=None):
    """(S,H,W) score for a stored field (returned as stored) or a derived key (float32)."""
    if needs_scale(score_key) and prepared is None:
        raise ValueError(f"{score_key} needs the fitted scale (prepare_score)")
    if score_key == EASI3R_GLOBAL:
        return easi3r_global(z, prepared)
    if score_key == VGGT4D_GLOBAL:
        return vggt4d_global(z, prepared)
    if score_key == VGGT4D_UNNORM:
        return vggt4d_unnorm(z)
    if score_key == GEOMETRIC:
        from eval.geometric_score import geometric_score
        return geometric_score(z, prepared)
    if is_fused(score_key):
        from eval.fusion import fused_score
        if prepared.get("key") != score_key:
            prepared = {**prepared, "key": score_key}
        return fused_score(z, prepared)
    if score_key not in z.files:
        raise KeyError(f"no {score_key} in cache")
    return z[score_key]


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description="Fit / show the train-only scale of a derived score.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default=None, help="cache dir (default: vggt4d for vggt4d_global, else easi3r)")
    ap.add_argument("--score_key", default=EASI3R_GLOBAL, choices=list(SCALED_KEYS) + [GEOMETRIC] + list(FUSED_KEYS))
    ap.add_argument("--scale_dataset", default=DEFAULT_SCALE_DATASET)
    ap.add_argument("--recompute_scale", action="store_true")
    ap.add_argument("--scale_percentiles", nargs=2, type=float, default=list(DEFAULT_PERCENTILES))
    args = ap.parse_args(argv)
    args.model = args.model or {VGGT4D_GLOBAL: "vggt4d", GEOMETRIC: "vggt"}.get(args.score_key, "easi3r")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    scale = prepare_score(cfg, args.model, args.score_key, args.scale_dataset, args.recompute_scale,
                          percentiles=args.scale_percentiles)
    if is_fused(args.score_key):
        from eval.fusion import available_keys
        print(f"cues {scale['fusion']['cues']}; keys {available_keys(scale['fusion'])}")
        return
    if args.score_key == GEOMETRIC:
        print({k: scale.get(k) for k in ("k", "occlusion_tol", "photometric", "sigma_percentile", "sigma",
                                         "sigma_photo", "n_sequences")})
        return
    for t, (lo, hi) in scale.items():
        print(f"{t:22s} lo={lo:.4g} hi={hi:.4g}")


if __name__ == "__main__":
    main()
