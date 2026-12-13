"""
Fused per-pixel motion score (Week 4): the motion cues of one model combined into one score, registered in
eval/mask_scores.py as derived score keys, so every --score_key reader (eval/run_mask_eval.py,
scripts/tune_mask_threshold.py, scripts/mask_figures.py, scripts/degradation_motion.py --mask_scores, the
degraded --condition evaluations) takes them like vggt4d_global.

Usage:
    # fit (done automatically on first use; clean Sintel train-partition caches only)
    python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d
    python -m eval.fusion --paths configs/paths_<name>.yaml --model easi3r --recompute
    python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d --include_degraded   # + degraded train
    python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d --loso      # + leave-one-scene-out CV
    python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d --recompute --lr_reg_C 0.1
    # then, like any derived key
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_rule_parallax
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_lr \
        --condition dynamic__haze_3                     # clean fusion fit + clean threshold
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d   # per-scene AP + oracle

    from eval.fusion import fusion_cues, fuse
    with np.load(path) as z:
        cues = fusion_cues(z, prepared)                 # prepared = eval.mask_scores.prepare_score(cfg, m, key)
    score = fuse(cues, "fused_rule_parallax", prepared["fusion"])     # (S,H,W) float32 in [0, 1]

Cues (all at VGGT resolution, (S,H,W); per-frame ones broadcast). A cue the model has no source for is skipped,
and the keys that need it are not offered (asking for one is an error naming the cue):
    attention     vggt4d: vggt4d_global; easi3r: easi3r_global (eval/mask_scores.py, train-only term scale).
                  vggt: none.
    geometric     eval/geometric_score.py on the GEOMETRY cache: the model's own cache for vggt / vggt4d; for
                  easi3r the reference VGGT cache it was run against (its ref_model field, default vggt,
                  <cache_root>/<ref>/<dataset>/<sequence>.npz). Skipped for easi3r if the train sequences have no
                  reference cache. Its saved sigma / settings (score_scales.json) are used.
    conf          log of the geometry cache's depth_conf (VGGT's depth confidence).
    parallax      camera-motion gate from the geometry cache's OWN predicted poses and depth, never GT:
                  parallax_frame[i] = mean over frame i's k geometric-score neighbours of |C_i - C_j| /
                  median predicted depth of frame i (C = camera centre from the w2c extrinsic; k = the
                  geometric score's k), i.e. baseline / depth, a scale-free parallax proxy;
                  parallax_seq = median of parallax_frame over the sequence. Used as log(p + 1e-3).
    degradation   Isha's degradation score (degscore/): sequence_score(cache_root, dataset, sequence,
                  load_model(cache_root)["scorers"][variant]) = (S,H,W) P(degraded); cue files from
                  run/cache_degscore.py, model from scripts/fit_degscore.py. Optional: skipped when the model file
                  or the train cue files are missing (then fused_lr_deg is not fitted).
    attention and geometric enter the fusion as their CDF over the train pixels (attention_n, geometric_n in
    [0, 1], piecewise-linear on 1001 stored quantiles), so max / mean / product compare like with like.

Score keys:
    fused_rule_max             max(attention_n, geometric_n)         (needs >= 1 of the two; one = that cue)
    fused_rule_mean            mean of the available normalised cues
    fused_rule_product         product of the available normalised cues
    fused_rule_conf            w * geometric_n + (1 - w) * attention_n, w = sigmoid((log conf - c0) / cs):
                               geometric where VGGT's depth confidence is high, attention elsewhere. c0 = median,
                               cs = IQR / (2 ln 3) of log conf over the train pixels (w = 0.25 / 0.75 at its
                               quartiles); label-free.
    fused_rule_parallax        same with w = sigmoid((log parallax_frame - p0) / ps): geometric where the camera
                               translates relative to the scene depth, attention where it barely does.
                               (p0, ps) = the grid point (p0 over the deciles of the train frames' log parallax,
                               ps in GATE_WIDTHS x their spread) with the best pooled AUROC on the train sample.
    fused_rule_parallax_conf   w = parallax gate * conf gate.
    fused_lr                   class-balanced L2 logistic regression (degscore.scorer.fit_logreg, Isha's Newton
                               solver) on standardised features: attention_n, geometric_n, conf, log parallax_frame,
                               log parallax_seq, and the interactions geometric_n x log parallax_frame,
                               attention_n x log parallax_frame, geometric_n x conf, attention_n x conf (each
                               only if its cues exist). P(moving) in [0, 1].
    fused_lr_noseq             fused_lr without the log parallax_seq main effect (the per-frame log parallax_frame
                               and its interactions stay). Only with the parallax cue.
    fused_lr_reg               fused_lr with stronger L2: l2 = 1 / --lr_reg_C (default C 1, i.e. l2 1, vs --l2 1e-3);
                               the penalty is on the mean class-balanced loss, so C does not scale with the sample.
    fused_lr_noseq_reg         both.
    fused_lr_deg               fused_lr's features + degradation, attention_n x degradation,
                               geometric_n x degradation. Fitted only when every train sequence has a cue file.

Fit (train-only): the clean caches of --scale_dataset (default sintel) whose scene is in the train partition
(eval.mask_scores.tuning_sequences: data.splits, seen types). Per sequence, GT dynamic / valid from
eval.run_mask_eval.gt_for_cache (default EPE threshold, occlusions removed); a balanced sample of up to
--pixels_per_class valid pixels per class (degscore.data.sample_pixels) for the rule gates and the regression,
and a uniform sample of up to --uniform_per_seq valid pixels for the cue CDFs and the conf gate. Seed 0.
--include_degraded (default off) adds, to the REGRESSION fits only, the same balanced sample from the degraded
caches <scene>__<condition>.npz of train-partition scenes whose degradation type is seen
(data.splits.use_for_tuning, decided from the file name: heldout and unseen-type caches are never opened), so
fused_lr_deg sees degraded pixels; a degraded sequence without a degradation cue file is left out. The CDFs,
gates and rules stay clean-only. The fit records include_degraded, degraded_conditions, degraded_sequences,
n_degraded_lr_pixels and degraded_excluded ({name: reason}).
Leave-one-scene-out CV (--loso; scripts/fusion_compare.py): for each train-partition scene (degraded train
sequences of it too, with --include_degraded), refit everything above (cue CDFs, conf / parallax gates, every
regression) on the other scenes' samples and score the held scene's uniform sample (natural prevalence). Per key,
the scene mean of LOSO AP / AUROC is reported next to the "train" numbers (the fit on all scenes, same pixels);
attention / geometric are reported unfitted. The fused key to use is selected from the LOSO results only
(select_key: best LOSO AP, ties LOSO AUROC); no heldout pixel is ever sampled (heldout caches are opened only for
their scene name, by the train-partition filter). Not refitted per fold (fitted once on
all train scenes, eval/mask_scores.py / degscore/): the attention percentile scale (label-free), the geometric
sigma (a percentile of the error on GT-static pixels) and the degradation scorer. Saved to
results/fusion/<model>_loso.json (reused while the fit is unchanged), <model>_loso.csv (per key: train_ap,
loso_ap, gap_ap, train_auroc, loso_auroc, n_scenes, selected) and <model>_loso_scenes.csv (per scene).
Saved to <cache_root>/results/fusion/<model>.json (cues, CDF quantiles, gates, regression weights, the
sub-score settings it was fitted with, train sequences) and <model>_coefficients.csv (one row per regression
feature: weight on the standardised feature, mean, std). The file is reused by every later read; if the
attention scale or geometric sigma it was fitted with has changed since, reading it is an error (refit with
--recompute, then re-tune the thresholds).
"""
import argparse
import csv
import datetime
import json
import os

import numpy as np

FUSED_PREFIX = "fused_"
RULES = ("max", "mean", "product", "conf", "parallax", "parallax_conf")
RULE_KEYS = tuple(f"fused_rule_{r}" for r in RULES)
LR_KEY, LR_DEG_KEY = "fused_lr", "fused_lr_deg"
LR_NOSEQ_KEY, LR_REG_KEY, LR_NOSEQ_REG_KEY = "fused_lr_noseq", "fused_lr_reg", "fused_lr_noseq_reg"
# clean-cue regressions: seq = per-sequence parallax main effect (lps) as a feature; reg = l2 = 1 / lr_reg_C
LR_VARIANTS = {LR_KEY: {"seq": True, "reg": False}, LR_NOSEQ_KEY: {"seq": False, "reg": False},
               LR_REG_KEY: {"seq": True, "reg": True}, LR_NOSEQ_REG_KEY: {"seq": False, "reg": True}}
LR_KEYS = tuple(LR_VARIANTS) + (LR_DEG_KEY,)
FUSED_KEYS = RULE_KEYS + LR_KEYS
SINGLE_CUES = ("attention", "geometric")     # the unfitted references in the LOSO table
ATTENTION_KEY = {"vggt4d": "vggt4d_global", "easi3r": "easi3r_global"}
GEOMETRY_MODELS = ("vggt", "vggt4d")
DEFAULT_REF = "vggt"                         # easi3r's geometry source unless its cache says otherwise
CUE_NAMES = ("attention", "geometric", "conf", "parallax", "degradation")
RULE_CUES = {"max": (), "mean": (), "product": (), "conf": ("attention", "geometric", "conf"),
             "parallax": ("attention", "geometric", "parallax"),
             "parallax_conf": ("attention", "geometric", "conf", "parallax")}
N_QUANTILES = 1001
PARALLAX_EPS = 1e-3
GATE_WIDTHS = (0.1, 0.25, 0.5, 1.0)          # x the spread of the train frames' log parallax
DEFAULT_PIXELS_PER_CLASS = 20_000
DEFAULT_UNIFORM_PER_SEQ = 20_000
DEFAULT_L2 = 1e-3
DEFAULT_LR_REG_C = 1.0                       # fused_lr_reg / fused_lr_noseq_reg: l2 = 1 / C (vs DEFAULT_L2 = 1 / 1000)
DEFAULT_DEG_VARIANT = "full"
VERSION = 1


def is_fused(score_key):
    return score_key in FUSED_KEYS


def fusion_path(cache_root, model):
    return os.path.join(cache_root, "results", "fusion", f"{model}.json")


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, np.float64)))


# ----------------------------------------------------------------------------- raw cues
def _files(z):
    return z.files if hasattr(z, "files") else list(z)


def camera_centres(w2c):
    """(S,3,4|4,4) w2c -> (S,3) camera centres in world coordinates (C = -R^T t)."""
    w2c = np.asarray(w2c, np.float64)
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    return -np.einsum("sji,sj->si", R, t)


def parallax(z, k):
    """-> (parallax_frame (S,), parallax_seq float) from a cache's predicted extrinsic (w2c) and depth: mean
    baseline to the k geometric-score neighbours / median valid predicted depth of the frame."""
    from eval.geometric_score import fields, neighbours
    f = fields(z)
    C = camera_centres(f["extrinsic"])
    depth = f["depth"]
    nb = neighbours(f["frame_ids"], k)
    out = np.full(len(depth), np.nan, np.float64)
    for i, js in enumerate(nb):
        d = depth[i][np.isfinite(depth[i]) & (depth[i] > 0)]
        if not js or not d.size:
            continue
        out[i] = np.mean([np.linalg.norm(C[i] - C[j]) for j in js]) / float(np.median(d))
    seq = float(np.nanmedian(out)) if np.isfinite(out).any() else float("nan")
    return out.astype(np.float32), seq


def log_parallax(p):
    return np.log(np.nan_to_num(np.asarray(p, np.float64), nan=0.0) + PARALLAX_EPS)


def depth_conf(z):
    c = np.asarray(z["depth_conf"], np.float32)
    return c[..., 0] if c.ndim == 4 else c


def geometry_path(cache_root, z, ref_model):
    """Reference (geometry) cache of an easi3r cache: <cache_root>/<ref>/<dataset>/<sequence>.npz."""
    from data.degraded import is_degraded, sequence_name
    files = _files(z)
    ref = str(z["ref_model"]) if "ref_model" in files else ref_model
    cond = str(z["condition"]) if "condition" in files else None
    name = sequence_name(str(z["scene"]), cond if is_degraded(cond) else None)
    return os.path.join(cache_root, ref, str(z["dataset"]), name + ".npz")


def sequence_of(z):
    from data.degraded import is_degraded, sequence_name
    cond = str(z["condition"]) if "condition" in _files(z) else None
    return sequence_name(str(z["scene"]), cond if is_degraded(cond) else None)


def raw_cues(z, ctx, want=CUE_NAMES):
    """{cue: array} of one cache (open npz or dict) for the cues in `want` that ctx can supply:
    attention / geometric / conf (S,H,W) float32, parallax_frame (S,) and parallax_seq (float), degradation
    (S,H,W). ctx = {"model", "cache_root", "attention_scale", "geometric_entry", "geometry": "own" | ref model
    | None, "deg_scorer"}. A cue whose input is missing in THIS cache raises KeyError naming it."""
    from eval.geometric_score import geometric_score, has_inputs
    out = {}
    if "attention" in want and ctx.get("attention_scale") is not None:
        from eval.mask_scores import load_score
        out["attention"] = np.asarray(load_score(z, ATTENTION_KEY[ctx["model"]], ctx["attention_scale"]),
                                      np.float32)
    geo_need = [c for c in ("geometric", "conf", "parallax") if c in want]
    if geo_need and ctx.get("geometry") is not None and ctx.get("geometric_entry") is not None:
        zg, opened = z, None
        if ctx["geometry"] != "own":
            p = geometry_path(ctx["cache_root"], z, ctx["geometry"])
            if not os.path.exists(p):
                raise KeyError(f"no reference geometry cache {p} (geometric / conf / parallax cues)")
            zg = opened = np.load(p, allow_pickle=False)
        try:
            if not has_inputs(zg):
                raise KeyError("geometry cache lacks depth / extrinsic / intrinsic (geometric cue)")
            if ctx["geometry"] != "own" and "frame_names" in _files(z) and "frame_names" in _files(zg):
                if [str(n) for n in z["frame_names"]] != [str(n) for n in zg["frame_names"]]:
                    raise ValueError("the reference geometry cache has other frames than the score cache")
            entry = ctx["geometric_entry"]
            if "geometric" in geo_need:
                out["geometric"] = geometric_score(zg, entry)
            if "conf" in geo_need and ctx.get("use_conf", True):
                if "depth_conf" not in _files(zg):
                    raise KeyError("no depth_conf in the geometry cache (conf cue)")
                out["conf"] = np.log(np.maximum(depth_conf(zg), 1e-6)).astype(np.float32)
            if "parallax" in geo_need:
                out["parallax_frame"], out["parallax_seq"] = parallax(zg, int(entry["k"]))
        finally:
            if opened is not None:
                opened.close()
    if "degradation" in want and ctx.get("deg_scorer") is not None:
        from degscore import sequence_score
        try:
            out["degradation"] = sequence_score(ctx["cache_root"], str(z["dataset"]), sequence_of(z),
                                                ctx["deg_scorer"])
        except FileNotFoundError as e:
            raise KeyError(f"degradation cue: {e}") from e
    shapes = {k: v.shape for k, v in out.items() if k not in ("parallax_frame", "parallax_seq")}
    if len(set(shapes.values())) > 1:
        raise ValueError(f"cue shapes differ: {shapes}")
    return out


# ----------------------------------------------------------------------------- normalisation / gates
def fit_cdf(x):
    """Train CDF of a cue -> {"x": strictly increasing values, "p": their CDF levels} (ties share the mean level)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        raise ValueError("no finite values to fit a CDF on")
    q = np.quantile(x, np.linspace(0, 1, N_QUANTILES))
    levels = np.linspace(0, 1, N_QUANTILES)
    ux, inv = np.unique(q, return_inverse=True)
    up = np.bincount(inv, weights=levels) / np.bincount(inv)
    if len(ux) == 1:                                            # constant cue: everything at 0.5
        return {"x": [float(ux[0]) - 1e-9, float(ux[0]) + 1e-9], "p": [0.5, 0.5]}
    return {"x": ux.tolist(), "p": up.tolist()}


def apply_cdf(x, cdf):
    x = np.asarray(x, np.float64)
    out = np.interp(np.nan_to_num(x, nan=-np.inf), cdf["x"], cdf["p"])
    return np.where(np.isnan(x), np.nan, out).astype(np.float32)


def gate(x, centre, width):
    return sigmoid((np.asarray(x, np.float64) - centre) / max(float(width), 1e-9)).astype(np.float32)


def normalised(cues, params):
    """Raw cues -> the fusion inputs: attention_n / geometric_n (train CDF), conf, lpf / lps (log parallax,
    broadcast per frame), degradation. Only cues in params["cues"] are used."""
    out = {}
    for c in ("attention", "geometric"):
        if c in params["cues"]:
            out[c] = apply_cdf(cues[c], params["cdf"][c])
    shape = next(iter(out.values())).shape if out else None
    if "conf" in params["cues"]:
        out["conf"] = np.asarray(cues["conf"], np.float32)
        shape = shape or out["conf"].shape
    if "parallax" in params["cues"]:
        if shape is None:
            raise ValueError("parallax needs a per-pixel cue for its shape")
        lpf = log_parallax(cues["parallax_frame"]).astype(np.float32)
        lps = log_parallax(cues["parallax_seq"]).astype(np.float32)        # scalar, or (n,) for a pixel sample
        out["lpf"] = np.broadcast_to(lpf.reshape(-1, 1, 1), shape)
        out["lps"] = np.broadcast_to(lps.reshape(-1, 1, 1) if lps.ndim else lps, shape)
    if "degradation" in params["cues"] and "degradation" in cues:
        out["degradation"] = np.asarray(cues["degradation"], np.float32)
    return out


def blend(n, w):
    return (w * n["geometric"] + (1 - w) * n["attention"]).astype(np.float32)


def rule_score(n, rule, params):
    present = [n[c] for c in ("attention", "geometric") if c in n]
    if rule in ("max", "mean", "product"):
        if not present:
            raise KeyError("no attention or geometric cue")
        st = np.stack(present)
        return {"max": st.max(0), "mean": st.mean(0), "product": st.prod(0)}[rule].astype(np.float32)
    w = np.ones_like(n["geometric"], np.float32)
    if "conf" in rule:
        g = params["gates"]["conf"]
        w = w * gate(n["conf"], g["centre"], g["width"])
    if "parallax" in rule:
        g = params["gates"]["parallax"]
        w = w * gate(n["lpf"], g["centre"], g["width"])
    return blend(n, w)


# ----------------------------------------------------------------------------- logistic regression
def lr_columns(n, with_deg, with_seq=True):
    """Ordered {feature name: array} of the regression inputs present in n. with_seq=False leaves out the
    per-sequence parallax main effect lps (the per-frame lpf and its interactions stay)."""
    cols = {}
    for c in ("attention", "geometric", "conf", "lpf", "lps"):
        if c in n and (with_seq or c != "lps"):
            cols[c] = n[c]
    for a in ("geometric", "attention"):
        for b in ("lpf", "conf"):
            if a in n and b in n:
                cols[f"{a}*{b}"] = n[a] * n[b]
    if with_deg:
        if "degradation" not in n:
            raise KeyError("no degradation cue (python -m run.cache_degscore, scripts.fit_degscore)")
        cols["degradation"] = n["degradation"]
        for a in ("attention", "geometric"):
            if a in n:
                cols[f"{a}*degradation"] = n[a] * n["degradation"]
    return cols


def fit_lr(n, y, with_deg, l2=DEFAULT_L2, with_seq=True):
    from degscore.scorer import fit_logreg
    cols = lr_columns(n, with_deg, with_seq)
    X = np.stack([np.asarray(v, np.float64).ravel() for v in cols.values()], 1)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], np.asarray(y, bool).ravel()[ok]
    if len(np.unique(y)) < 2:
        raise ValueError("the train sample has only one class")
    mu, sd = X.mean(0), X.std(0) + 1e-8
    w, b = fit_logreg((X - mu) / sd, y, l2=l2)
    return {"features": list(cols), "mean": mu.tolist(), "std": sd.tolist(), "w": w.tolist(), "b": b,
            "n_pixels": int(ok.sum()), "l2": l2, "with_seq": bool(with_seq)}


def lr_score(n, lr):
    with_deg = "degradation" in lr["features"]
    cols = lr_columns(n, with_deg)
    missing = [f for f in lr["features"] if f not in cols]
    if missing:
        raise KeyError(f"regression features {missing} have no cue here")
    shape = np.shape(cols[lr["features"][0]])
    X = np.stack([np.asarray(cols[f], np.float64).ravel() for f in lr["features"]], 1)
    Z = (X - np.asarray(lr["mean"])) / np.asarray(lr["std"])
    return sigmoid(Z @ np.asarray(lr["w"]) + lr["b"]).astype(np.float32).reshape(shape)


# ----------------------------------------------------------------------------- dispatch
def available_keys(params):
    """Fused keys this fit can produce (rules whose cues exist, the regressions that were fitted)."""
    cues = set(params["cues"])
    keys = [f"fused_rule_{r}" for r in RULES
            if (RULE_CUES[r] and set(RULE_CUES[r]) <= cues) or (not RULE_CUES[r] and cues & {"attention", "geometric"})]
    keys += [k for k in LR_KEYS if params.get("lr", {}).get(k)]
    return keys


def check_key(params, score_key):
    if score_key in available_keys(params):
        return
    if score_key.startswith("fused_rule_"):
        need = set(RULE_CUES[score_key[len("fused_rule_"):]]) - set(params["cues"])
        raise ValueError(f"{score_key} needs the {sorted(need)} cue(s), which {params['model']} does not have "
                         f"(cues: {params['cues']})")
    raise ValueError(f"{score_key} was not fitted for {params['model']}: "
                     f"{params.get('lr_notes', {}).get(score_key, 'refit with python -m eval.fusion --recompute')}")


def fuse(cues, score_key, params):
    """Raw cues (raw_cues) -> (S,H,W) float32 fused score."""
    check_key(params, score_key)
    n = normalised(cues, params)
    if score_key.startswith("fused_rule_"):
        return rule_score(n, score_key[len("fused_rule_"):], params)
    return lr_score(n, params["lr"][score_key])


def needed_cues(params, score_key):
    if score_key == LR_DEG_KEY:
        return set(params["cues"])
    return set(params["cues"]) - {"degradation"}


def fusion_cues(z, prepared):
    """Raw cues of one cache for the prepared fused key (only the cues it needs)."""
    return raw_cues(z, prepared["ctx"], needed_cues(prepared["fusion"], prepared["key"]))


def fused_score(z, prepared):
    return fuse(fusion_cues(z, prepared), prepared["key"], prepared["fusion"])


# ----------------------------------------------------------------------------- context + fit
def sub_settings(ctx):
    """What the fit depends on (compared on every load)."""
    g = ctx.get("geometric_entry")
    return {"attention_key": ATTENTION_KEY.get(ctx["model"]) if ctx.get("attention_scale") is not None else None,
            "attention_scale": ctx.get("attention_scale"),
            "geometry": ctx.get("geometry"),
            "geometric": None if g is None else {k: g.get(k) for k in ("k", "occlusion_tol", "photometric",
                                                                       "sigma", "sigma_photo")},
            "deg_variant": ctx.get("deg_variant"),
            "deg_params": ctx["deg_scorer"].to_dict() if ctx.get("deg_scorer") is not None else None}


def build_context(cfg, model, scale_dataset="sintel", fit_if_missing=True, percentiles=None,
                  deg_variant=DEFAULT_DEG_VARIANT, ref_model=DEFAULT_REF):
    """Sub-scores of a model: attention scale, geometric entry (+ which cache), degradation scorer. A source
    that does not exist is None (cue skipped)."""
    from eval.mask_scores import DEFAULT_PERCENTILES, prepare_score
    root = cfg["cache_root"]
    ctx = {"model": model, "cache_root": root, "attention_scale": None, "geometric_entry": None,
           "geometry": None, "deg_scorer": None, "deg_variant": None, "notes": []}
    if model in ATTENTION_KEY:
        pct = DEFAULT_PERCENTILES if percentiles is None and fit_if_missing else percentiles
        ctx["attention_scale"] = prepare_score(cfg, model, ATTENTION_KEY[model], scale_dataset,
                                               fit_if_missing=fit_if_missing, percentiles=pct)
        if ctx["attention_scale"] is None:
            ctx["notes"].append(f"no saved {ATTENTION_KEY[model]} scale: attention skipped")
    geo = model if model in GEOMETRY_MODELS else ref_model
    from data.degraded import cache_files
    if cache_files(root, geo, scale_dataset):
        try:
            ctx["geometric_entry"] = prepare_score(cfg, geo, "geometric", scale_dataset,
                                                   fit_if_missing=fit_if_missing)
        except (FileNotFoundError, ValueError) as e:
            ctx["notes"].append(f"geometric skipped: {e}")
        if ctx["geometric_entry"] is not None:
            ctx["geometry"] = "own" if geo == model else geo
    else:
        ctx["notes"].append(f"no {geo} caches for {scale_dataset}: geometric / conf / parallax skipped")
    try:
        from degscore import load_model
        doc = load_model(root)
        if deg_variant in doc["scorers"]:
            ctx["deg_scorer"], ctx["deg_variant"] = doc["scorers"][deg_variant], deg_variant
        else:
            ctx["notes"].append(f"degscore model has no variant {deg_variant!r}: degradation skipped")
    except FileNotFoundError:
        ctx["notes"].append("no results/degscore_model.json (scripts.fit_degscore): degradation skipped")
    return ctx


def train_files(cfg, model, scale_dataset):
    from data.degraded import cache_files
    from eval.mask_scores import tuning_sequences
    return tuning_sequences(cache_files(cfg["cache_root"], model, scale_dataset), scale_dataset)


def degraded_train_files(cfg, model, dataset):
    """Degraded caches <scene>__<condition>.npz of train-partition scenes whose degradation type is seen
    (data.splits.use_for_tuning), chosen from the FILE NAME, so heldout / unseen-type caches are never opened.
    -> (files, excluded {name: reason})."""
    import glob
    from data.degraded import split_sequence_name
    from data.splits import use_for_tuning
    from degrade import parse_condition
    keep, excluded = [], {}
    for f in sorted(glob.glob(os.path.join(cfg["cache_root"], model, dataset, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        scene, cond = split_sequence_name(name)
        if cond is None:
            continue                                            # clean cache: collected separately
        try:
            _, op, _ = parse_condition(cond)
        except ValueError:
            excluded[name] = "not a synthetic degraded condition"
            continue
        if use_for_tuning(dataset, scene, synthetic=op):
            keep.append(f)
        else:
            from data.splits import partition
            excluded[name] = "heldout scene" if partition(dataset, scene) != "train" else f"unseen type {op}"
    return keep, excluded


def collect(cfg, files, dataset, ctx, n_per_class, n_uniform, seed=0, gt_fn=None, missing_deg="disable",
            detail=False):
    """Per train sequence: raw cues at a balanced sample and a uniform sample of its valid pixels.
    gt_fn(z, shape) -> (gt, valid) overrides the GT lookup (tests). A sequence without a degradation cue file:
    missing_deg "disable" drops the degradation cue for the whole fit, "skip" drops the sequence.
    -> (balanced, y, uniform, cue names, seqs); detail=True appends {"groups_bal", "groups_uni": index into
    seqs per sample, "y_uni": GT of the uniform sample} (the same samples: no extra random draws)."""
    from degscore.data import sample_pixels
    rng = np.random.default_rng(seed)
    bal, uni, ys, seqs = [], [], [], []
    cue_sets, gb, gu, yu = [], [], [], []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            try:
                cues = raw_cues(z, ctx)
            except KeyError as e:
                if "degradation" in str(e) and ctx.get("deg_scorer") is not None and missing_deg == "skip":
                    ctx["notes"].append(f"{os.path.basename(f)}: {e}; sequence left out of the regression fit")
                    continue
                if "degradation" in str(e) and ctx.get("deg_scorer") is not None:
                    ctx["notes"].append(f"{os.path.basename(f)}: {e}; degradation skipped for the fit")
                    ctx["deg_scorer"] = None
                    cues = raw_cues(z, ctx)
                else:
                    raise
            px = [v for k, v in cues.items() if k not in ("parallax_frame", "parallax_seq")]
            if not px:
                raise ValueError(f"{os.path.basename(f)}: no per-pixel cue for {ctx['model']}")
            shape = px[0].shape
            if gt_fn is not None:
                gt, valid = gt_fn(z, shape)
            else:
                from eval.geometric_score import default_gt_args
                from eval.run_mask_eval import gt_for_cache
                gt, valid = gt_for_cache(z, dataset, cfg, default_gt_args(), shape=shape)
        idx = np.flatnonzero(np.asarray(valid, bool).ravel())
        lab = np.asarray(gt, bool).ravel()[idx]
        s, y = sample_pixels({"i": idx}, lab, n_per_class, rng)
        u = idx if len(idx) <= n_uniform else rng.choice(idx, n_uniform, replace=False)
        HW = shape[1] * shape[2]
        bal.append(gather(cues, s["i"], HW))
        uni.append(gather(cues, u, HW))
        ys.append(y)
        cue_sets.append(set(cues))
        gb.append(np.full(len(y), len(seqs), np.int32))
        gu.append(np.full(len(u), len(seqs), np.int32))
        yu.append(np.asarray(gt, bool).ravel()[u])
        seqs.append(os.path.splitext(os.path.basename(f))[0])
    if not seqs:
        raise FileNotFoundError("no train-partition caches to fit the fusion on")
    common = set.intersection(*cue_sets)
    out = (concat(bal, common), np.concatenate(ys), concat(uni, common), common, seqs)
    if detail:
        out += ({"groups_bal": np.concatenate(gb), "groups_uni": np.concatenate(gu), "y_uni": np.concatenate(yu)},)
    return out


def gather(cues, flat_idx, HW):
    """Cue values at flat (S*H*W) indices; per-frame cues by frame."""
    out = {}
    for k, v in cues.items():
        if k == "parallax_frame":
            out[k] = np.asarray(v)[flat_idx // HW]
        elif k == "parallax_seq":
            out[k] = np.full(len(flat_idx), v, np.float32)
        else:
            out[k] = np.asarray(v).ravel()[flat_idx]
    return out


def concat(parts, keys):
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def cue_list(keys):
    out = [c for c in ("attention", "geometric", "conf") if c in keys]
    if "parallax_frame" in keys:
        out.append("parallax")
    if "degradation" in keys:
        out.append("degradation")
    return out


def fit_gate_parallax(n, y, params):
    """(p0, ps) of the parallax rule: the grid point with the best pooled AUROC on the train sample."""
    from eval.mask import auroc
    lpf = n["lpf"]
    spread = float(np.std(lpf)) or 1.0
    centres = np.unique(np.quantile(lpf, np.linspace(0.1, 0.9, 9)))
    best, grid = None, []
    for c in centres:
        for wf in GATE_WIDTHS:
            s = blend(n, gate(lpf, c, wf * spread))
            a = auroc(s, y)
            grid.append({"centre": float(c), "width": float(wf * spread), "train_auroc": a})
            if best is None or (np.isfinite(a) and a > best["train_auroc"]):
                best = grid[-1]
    return {**best, "rule": "grid: centre = deciles of train log parallax_frame, width = GATE_WIDTHS x std",
            "grid": grid}


def fit_from_samples(bal, y, uni, model, l2=DEFAULT_L2, lr_extra=None, lr_reg_C=DEFAULT_LR_REG_C):
    """The fit itself, on sampled cue values: bal / uni = {raw cue name: (n,)} (attention, geometric, conf,
    parallax_frame, parallax_seq, degradation; whichever exist) for the balanced sample (labels y) and the
    uniform sample. lr_extra = (bal, y) of more pixels (degraded train sequences) added to the REGRESSION
    fits only; the CDFs, gates and rules stay on the clean sample. Train AUROCs are on the clean sample.
    The regressions: fused_lr (l2), fused_lr_noseq (no lps main effect; only with the parallax cue),
    fused_lr_reg / fused_lr_noseq_reg (l2 = 1 / lr_reg_C), fused_lr_deg (l2, + degradation).
    -> params dict (cues, cdf, gates, lr, train_auroc)."""
    from eval.mask import auroc
    cues = cue_list(set(bal) & set(uni))
    if not {"attention", "geometric"} & set(cues):
        raise ValueError(f"{model}: neither the attention nor the geometric cue is available")
    params = {"version": VERSION, "model": model, "cues": cues, "cdf": {}, "gates": {}, "lr": {}, "lr_notes": {},
              "lr_reg_C": float(lr_reg_C), "created": datetime.datetime.now().isoformat(timespec="seconds")}
    for c in ("attention", "geometric"):
        if c in cues:
            params["cdf"][c] = fit_cdf(uni[c])
    if "conf" in cues:
        q25, q50, q75 = np.nanpercentile(uni["conf"], [25, 50, 75])
        params["gates"]["conf"] = {"centre": float(q50), "width": float(max(q75 - q25, 1e-6) / (2 * np.log(3))),
                                   "rule": "median / IQR of train log depth_conf (label-free)"}
    y = np.asarray(y, bool)
    nb = {k: np.asarray(v).ravel() for k, v in normalised(bal_as_cues(bal), params).items()}
    if {"attention", "geometric", "parallax"} <= set(cues):
        params["gates"]["parallax"] = fit_gate_parallax(nb, y, params)
    params["train_auroc"] = {}
    for key in available_keys(params):
        if key.startswith("fused_rule_"):
            params["train_auroc"][key] = auroc(rule_score(nb, key[len("fused_rule_"):], params), y)
    nl, yl = nb, y
    if lr_extra is not None and len(lr_extra[1]):
        missing = set(bal) - set(lr_extra[0])
        if missing:
            raise ValueError(f"the degraded sample lacks the cues {sorted(missing)}")
        nd = {k: np.asarray(v).ravel()
              for k, v in normalised(bal_as_cues({k: lr_extra[0][k] for k in bal}), params).items()}
        nl = {k: np.concatenate([nb[k], nd[k]]) for k in nb}
        yl = np.concatenate([y, np.asarray(lr_extra[1], bool)])
    if lr_reg_C <= 0:
        raise ValueError(f"lr_reg_C must be > 0, got {lr_reg_C}")
    for key, v in LR_VARIANTS.items():
        if not v["seq"] and "lpf" not in nl:
            params["lr_notes"][key] = f"no parallax cue for {model}: {key} would equal its lps variant, not fitted"
            continue
        params["lr"][key] = fit_lr(nl, yl, False, 1.0 / lr_reg_C if v["reg"] else l2, with_seq=v["seq"])
    if "degradation" in cues:
        params["lr"][LR_DEG_KEY] = fit_lr(nl, yl, True, l2)
    else:
        params["lr_notes"][LR_DEG_KEY] = ("no degradation score for the train sequences (run.cache_degscore + "
                                          "scripts.fit_degscore), so fused_lr_deg was not fitted")
    for key, lr in params["lr"].items():
        params["train_auroc"][key] = auroc(lr_score(nb, lr), y)
    for c in ("attention", "geometric"):
        if c in nb:
            params["train_auroc"][c] = auroc(nb[c], y)
    return params


def fit_fusion(cfg, model, scale_dataset="sintel", n_per_class=DEFAULT_PIXELS_PER_CLASS,
               n_uniform=DEFAULT_UNIFORM_PER_SEQ, l2=DEFAULT_L2, seed=0, percentiles=None,
               deg_variant=DEFAULT_DEG_VARIANT, ref_model=DEFAULT_REF, gt_fn=None, ctx=None, include_degraded=False,
               lr_reg_C=DEFAULT_LR_REG_C):
    """Fit every fused key of a model on the clean train-partition caches of scale_dataset -> params dict
    (also saved to results/fusion/<model>.json and <model>_coefficients.csv). include_degraded: the
    regressions also get pixels of the degraded conditions of train-partition scenes, seen types only
    (degraded_train_files); recorded as degraded_conditions / degraded_sequences / degraded_excluded."""
    ctx = ctx or build_context(cfg, model, scale_dataset, True, percentiles, deg_variant, ref_model)
    files = train_files(cfg, model, scale_dataset)
    if not files:
        raise FileNotFoundError(f"no train-partition {model} caches of {scale_dataset} to fit the fusion on")
    bal, y, uni, keys, seqs = collect(cfg, files, scale_dataset, ctx, n_per_class, n_uniform, seed, gt_fn)
    extra, deg_info = None, {"include_degraded": bool(include_degraded)}
    if include_degraded:
        from data.degraded import split_sequence_name
        dfiles, excluded = degraded_train_files(cfg, model, scale_dataset)
        dseqs = []
        if dfiles:
            try:
                bd, yd, _, _, dseqs = collect(cfg, dfiles, scale_dataset, ctx, n_per_class, 1, seed + 1, gt_fn,
                                              missing_deg="skip")
                extra = (bd, yd)
            except FileNotFoundError:                    # every degraded sequence lacked its degradation cue
                ctx["notes"].append("--include_degraded: no degraded train sequence has a degradation cue file")
        else:
            ctx["notes"].append("--include_degraded: no degraded caches of train-partition scenes (seen types)")
        deg_info.update(degraded_sequences=dseqs,
                        degraded_conditions=sorted({split_sequence_name(n)[1] for n in dseqs}),
                        n_degraded_lr_pixels=int(len(extra[1])) if extra else 0, degraded_excluded=excluded)
    params = fit_from_samples(bal, y, uni, model, l2, lr_extra=extra, lr_reg_C=lr_reg_C)
    params.update(scale_dataset=scale_dataset, settings=sub_settings(ctx), notes=list(ctx["notes"]),
                  train_sequences=seqs, n_train_sequences=len(seqs), seed=seed, pixels_per_class=n_per_class,
                  uniform_per_seq=n_uniform, **deg_info)
    save_fusion(cfg["cache_root"], params)
    return params


def bal_as_cues(bal):
    """Sampled cue values (n,) -> the (n,1,1) layout normalised() takes; parallax_frame / parallax_seq stay
    (n,) (one value per sampled pixel, from its frame / sequence)."""
    return {k: (np.asarray(v) if k.startswith("parallax") else np.asarray(v).reshape(-1, 1, 1))
            for k, v in bal.items()}


def save_fusion(cache_root, params):
    p = fusion_path(cache_root, params["model"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(params, fh, indent=1, default=float)
    os.replace(tmp, p)
    rows = [{"model": params["model"], "score_key": key, "feature": f, "w_standardised": w, "mean": m, "std": s,
             "train_auroc": params["train_auroc"].get(key)}
            for key, lr in params["lr"].items()
            for f, w, m, s in zip(lr["features"], lr["w"], lr["mean"], lr["std"])]
    rows += [{"model": params["model"], "score_key": key, "feature": "(intercept)", "w_standardised": lr["b"],
              "mean": "", "std": "", "train_auroc": params["train_auroc"].get(key)} for key, lr in params["lr"].items()]
    with open(os.path.join(os.path.dirname(p), f"{params['model']}_coefficients.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "score_key", "feature", "w_standardised", "mean", "std",
                                           "train_auroc"])
        w.writeheader()
        w.writerows(rows)
    print(f"fusion ({params['model']}): cues {params['cues']} on {params['n_train_sequences']} train sequences "
          f"-> {p}")
    return p


def load_fusion(cache_root, model):
    p = fusion_path(cache_root, model)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def _same(a, b):
    return json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)


def get_fusion(cfg, model, score_key, scale_dataset="sintel", recompute=False, fit_if_missing=True,
               percentiles=None, **fit_kw):
    """prepare_score for a fused key -> {"key", "fusion": params, "ctx"} (None if no saved fit and not
    fit_if_missing). The saved fit is checked against the current sub-scores (a mismatch is an error)."""
    if not is_fused(score_key):
        raise ValueError(f"{score_key!r} is not a fused key ({', '.join(FUSED_KEYS)})")
    params = None if recompute else load_fusion(cfg["cache_root"], model)
    if params is None and not (fit_if_missing or recompute):
        return None
    if params is None:
        ctx = build_context(cfg, model, scale_dataset, True, percentiles,
                            fit_kw.pop("deg_variant", DEFAULT_DEG_VARIANT), fit_kw.pop("ref_model", DEFAULT_REF))
        params = fit_fusion(cfg, model, scale_dataset, percentiles=percentiles, ctx=ctx, **fit_kw)
    else:
        ctx = build_context(cfg, model, params["scale_dataset"], False, None,
                            params["settings"].get("deg_variant") or DEFAULT_DEG_VARIANT,
                            params["settings"]["geometry"] if params["settings"]["geometry"] not in (None, "own")
                            else DEFAULT_REF)
        now = sub_settings(ctx)
        for k in ("attention_scale", "geometric"):
            if params["settings"][k] is not None and not _same(params["settings"][k], now[k]):
                raise ValueError(f"{fusion_path(cfg['cache_root'], model)} was fitted with another {k} than the "
                                 f"one saved now: refit (python -m eval.fusion --model {model} --recompute) and "
                                 "re-tune the fused thresholds")
        if "degradation" in params["cues"] and score_key == LR_DEG_KEY and not _same(
                params["settings"]["deg_params"], now["deg_params"]):
            raise ValueError("the degradation score changed since the fusion was fitted: refit with --recompute")
        if "degradation" not in params["cues"]:
            ctx["deg_scorer"] = None
    check_key(params, score_key)
    return {"key": score_key, "fusion": params, "ctx": ctx}


# ----------------------------------------------------------------------------- leave-one-scene-out CV
SELECTION_RULE = ("highest scene-mean LOSO AP over the fused keys scored on every train scene (ties: LOSO AUROC); "
                  "train-partition scenes only, no heldout input")


def loso_path(cache_root, model):
    return os.path.join(cache_root, "results", "fusion", f"{model}_loso.json")


def take(sample, mask):
    return {k: np.asarray(v)[mask] for k, v in sample.items()}


def score_sample(params, sample, keys):
    """Fused scores of sampled raw cues (the collect() layout: {cue: (n,)}) -> {key: (n,) float32} for the keys
    in `keys` this fit can produce."""
    nb = {k: np.asarray(v).ravel() for k, v in normalised(bal_as_cues(sample), params).items()}
    have = set(available_keys(params))
    out = {}
    for key in keys:
        if key not in have:
            continue
        out[key] = (rule_score(nb, key[len("fused_rule_"):], params) if key.startswith("fused_rule_")
                    else lr_score(nb, params["lr"][key]))
    return out


def scene_metrics(scores, labels):
    """(ap, auroc) on the finite scores; (nan, nan) when the scene has one class only."""
    from eval.mask import ranking_metrics
    s = np.asarray(scores, np.float64).ravel()
    ok = np.isfinite(s)
    lab = np.asarray(labels, bool).ravel()[ok]
    if not lab.any() or lab.all():
        return float("nan"), float("nan")
    return tuple(float(v) for v in ranking_metrics(s[ok], lab))


def key_kind(key):
    return "single" if key in SINGLE_CUES else ("rule" if key.startswith("fused_rule_") else "lr")


def _nanmean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def loso_summary(rows, keys):
    """Per key: scene-mean train / LOSO AP and AUROC, n_scenes (scenes with a finite LOSO AP), gap_ap."""
    out = []
    for k in keys:
        s = {"key": k, "kind": key_kind(k)}
        for m in ("train_ap", "train_auroc", "loso_ap", "loso_auroc"):
            s[m] = _nanmean([r.get(f"{m}_{k}") for r in rows])
        s["n_scenes"] = int(sum(np.isfinite(r.get(f"loso_ap_{k}", np.nan)) for r in rows))
        s["gap_ap"] = s["train_ap"] - s["loso_ap"]
        out.append(s)
    return out


def select_key(summary):
    """The fused key to use, from the LOSO summary ONLY (no heldout input by construction): highest LOSO AP among
    the fused keys scored on the most scenes; ties broken by LOSO AUROC, then key order. None if none scored."""
    cand = [s for s in summary if s["kind"] != "single" and np.isfinite(s["loso_ap"])]
    if not cand:
        return None
    n = max(s["n_scenes"] for s in cand)
    cand = [s for s in cand if s["n_scenes"] == n]
    auc = lambda s: s["loso_auroc"] if np.isfinite(s["loso_auroc"]) else -np.inf    # noqa: E731
    return max(cand, key=lambda s: (s["loso_ap"], auc(s)))["key"]


def loso_from_samples(bal, y, uni, y_uni, scene_bal, scene_uni, model, l2=DEFAULT_L2, lr_reg_C=DEFAULT_LR_REG_C,
                      lr_extra=None, scene_extra=None, keys=None):
    """Leave-one-scene-out CV of every fused key on sampled cues (the collect() layout). scene_bal / scene_uni /
    scene_extra: scene name per sample of bal / uni / lr_extra[0]. For each scene: refit EVERYTHING
    (fit_from_samples: cue CDFs, conf / parallax gates, every regression) on the other scenes' samples, score
    the held scene's uniform sample (natural prevalence, labels y_uni); the "train" numbers score the same pixels
    with the fit on all scenes. attention / geometric are reported unfitted (raw cue ranking: train == LOSO).
    -> {"scenes", "keys", "singles", "rows" (one per scene), "summary" (loso_summary), "selected", "full"}."""
    scene_bal, scene_uni = np.asarray(scene_bal).astype(str), np.asarray(scene_uni).astype(str)
    y, y_uni = np.asarray(y, bool), np.asarray(y_uni, bool)
    scenes = sorted(set(scene_bal.tolist()) | set(scene_uni.tolist()))
    if len(scenes) < 2:
        raise ValueError(f"leave-one-scene-out needs >= 2 train scenes, got {scenes}")
    if lr_extra is not None:
        scene_extra = np.asarray(scene_extra).astype(str)

    def fit(held):
        extra = None
        if lr_extra is not None:
            ke = scene_extra != held
            extra = (take(lr_extra[0], ke), np.asarray(lr_extra[1], bool)[ke])
        kb, ku = scene_bal != held, scene_uni != held
        return fit_from_samples(take(bal, kb), y[kb], take(uni, ku), model, l2, lr_extra=extra, lr_reg_C=lr_reg_C)

    full = fit(None)
    keys = list(keys or available_keys(full))
    singles = [c for c in SINGLE_CUES if c in uni]
    rows = []
    for sc in scenes:
        mu = scene_uni == sc
        test, lab = take(uni, mu), y_uni[mu]
        r = {"scene": sc, "n_pixels": int(mu.sum()), "dyn_frac": float(lab.mean()) if lab.size else float("nan")}
        for c in singles:
            ap, au = scene_metrics(test[c], lab)
            r.update({f"train_ap_{c}": ap, f"train_auroc_{c}": au, f"loso_ap_{c}": ap, f"loso_auroc_{c}": au})
        tr = score_sample(full, test, keys)
        try:
            lo, r["fold_error"] = score_sample(fit(sc), test, keys), ""
        except ValueError as e:                     # e.g. one class left, or no attention / geometric cue
            lo, r["fold_error"] = {}, str(e)
        for k in keys:
            r[f"train_ap_{k}"], r[f"train_auroc_{k}"] = scene_metrics(tr[k], lab) if k in tr else (np.nan, np.nan)
            r[f"loso_ap_{k}"], r[f"loso_auroc_{k}"] = scene_metrics(lo[k], lab) if k in lo else (np.nan, np.nan)
        rows.append(r)
    summary = loso_summary(rows, singles + keys)
    return {"scenes": scenes, "keys": keys, "singles": singles, "rows": rows, "summary": summary,
            "selected": select_key(summary), "full": full}


def load_loso(cache_root, model):
    p = loso_path(cache_root, model)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def _write_rows(rows, path):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def loso_fusion(cfg, model, recompute=False, prep=None, write=True):
    """LOSO CV of the saved fit of a model (eval.fusion --loso; scripts.fusion_compare): the same train-partition
    caches, samples (pixels_per_class, uniform_per_seq, seed), l2, lr_reg_C and include_degraded as the fit.
    Reuses <cache_root>/results/fusion/<model>_loso.json when it was computed for this fit (its "created"),
    else computes and writes it with <model>_loso.csv (per key) and <model>_loso_scenes.csv (per scene).
    -> doc {"summary", "rows", "selected", "selection_rule", "train_scenes", ...}."""
    from data.degraded import split_sequence_name
    prep = prep or get_fusion(cfg, model, LR_KEY)
    params = prep["fusion"]
    root = cfg["cache_root"]
    if not recompute:
        doc = load_loso(root, model)
        if doc is not None and doc.get("fit_created") == params.get("created"):
            return doc
    ctx = {**prep["ctx"], "notes": []}
    ds = params["scale_dataset"]
    files = train_files(cfg, model, ds)
    names = sorted(os.path.splitext(os.path.basename(f))[0] for f in files)
    if names != sorted(params["train_sequences"]):
        raise ValueError(f"the train-partition {model} caches changed since {fusion_path(root, model)} was fitted: "
                         f"refit (python -m eval.fusion --model {model} --recompute)")
    ppc, nu, seed = params["pixels_per_class"], params["uniform_per_seq"], params.get("seed", 0)
    bal, y, uni, _, seqs, d = collect(cfg, files, ds, ctx, ppc, nu, seed, detail=True)
    scene_of_seq = np.array([split_sequence_name(q)[0] for q in seqs])
    extra = scene_extra = None
    if params.get("include_degraded") and params.get("degraded_sequences"):
        dfiles, _ = degraded_train_files(cfg, model, ds)
        bd, yd, _, _, dseqs, dd = collect(cfg, dfiles, ds, ctx, ppc, 1, seed + 1, missing_deg="skip", detail=True)
        extra, scene_extra = (bd, yd), np.array([split_sequence_name(q)[0] for q in dseqs])[dd["groups_bal"]]
    l2 = params["lr"][LR_KEY]["l2"]
    C = params.get("lr_reg_C", DEFAULT_LR_REG_C)
    res = loso_from_samples(bal, y, uni, d["y_uni"], scene_of_seq[d["groups_bal"]], scene_of_seq[d["groups_uni"]],
                            model, l2, C, lr_extra=extra, scene_extra=scene_extra, keys=available_keys(params))
    same = all(np.allclose(res["full"]["lr"][k]["w"], params["lr"][k]["w"]) for k in params["lr"] if k in res["full"]["lr"])
    doc = {"model": model, "fit_created": params.get("created"), "scale_dataset": ds, "train_scenes": res["scenes"],
           "n_scenes": len(res["scenes"]), "keys": res["keys"], "singles": res["singles"],
           "selected": res["selected"], "selection_rule": SELECTION_RULE, "l2": l2, "lr_reg_C": C,
           "include_degraded": bool(params.get("include_degraded")), "full_fit_matches_saved": bool(same),
           "pixels": f"uniform sample of up to {nu} valid pixels per scene (seed {seed})",
           "not_refitted_per_fold": "attention percentile scale (label-free), geometric sigma (GT-static pixels) "
                                    "and the degradation scorer stay as fitted on all train scenes",
           "summary": res["summary"], "rows": res["rows"],
           "created": datetime.datetime.now().isoformat(timespec="seconds")}
    if write:
        p = loso_path(root, model)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as fh:
            json.dump(doc, fh, indent=1, default=float)
        os.replace(p + ".tmp", p)
        _write_rows([{**s, "selected": s["key"] == doc["selected"]} for s in doc["summary"]],
                    os.path.join(os.path.dirname(p), f"{model}_loso.csv"))
        _write_rows(doc["rows"], os.path.join(os.path.dirname(p), f"{model}_loso_scenes.csv"))
    return doc


def _f(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def print_loso(doc):
    print(f"LOSO over {doc['n_scenes']} train-partition scenes ({', '.join(doc['train_scenes'])}); "
          f"scene-mean AP / AUROC; train = fit on all of them, same pixels")
    print(f"  {'key':24s} {'train AP':>9s} {'LOSO AP':>9s} {'gap':>7s} {'train AUROC':>12s} {'LOSO AUROC':>11s} "
          f"{'n':>3s}")
    for s in doc["summary"]:
        tag = " (single, unfitted)" if s["kind"] == "single" else (" <- selected" if s["key"] == doc["selected"] else "")
        print(f"  {s['key']:24s} {_f(s['train_ap']):>9s} {_f(s['loso_ap']):>9s} {_f(s['gap_ap']):>7s} "
              f"{_f(s['train_auroc']):>12s} {_f(s['loso_auroc']):>11s} {s['n_scenes']:3d}{tag}")
    print(f"  selected: {doc['selected']}  ({doc['selection_rule']})")
    if not doc.get("full_fit_matches_saved", True):
        print("  WARNING: the all-scene refit differs from the saved fit (refit with --recompute)")


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description="Fit / show the fused motion scores of a model (train-only).")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt4d", help="vggt4d, easi3r or vggt")
    ap.add_argument("--scale_dataset", default="sintel")
    ap.add_argument("--recompute", action="store_true", help="refit and overwrite results/fusion/<model>.json")
    ap.add_argument("--pixels_per_class", type=int, default=DEFAULT_PIXELS_PER_CLASS)
    ap.add_argument("--uniform_per_seq", type=int, default=DEFAULT_UNIFORM_PER_SEQ)
    ap.add_argument("--l2", type=float, default=DEFAULT_L2)
    ap.add_argument("--lr_reg_C", type=float, default=DEFAULT_LR_REG_C,
                    help="inverse L2 strength of fused_lr_reg / fused_lr_noseq_reg (l2 = 1 / C; fused_lr uses --l2)")
    ap.add_argument("--loso", action="store_true",
                    help="also run leave-one-scene-out CV over the train scenes and print the selected key")
    ap.add_argument("--deg_variant", default=DEFAULT_DEG_VARIANT, help="degscore variant (scripts/fit_degscore.py)")
    ap.add_argument("--ref_model", default=DEFAULT_REF, help="easi3r: geometry cache when its cache names none")
    ap.add_argument("--include_degraded", action="store_true",
                    help="also fit the regressions on the degraded conditions of TRAIN-partition scenes (seen "
                         "degradation types only, data.splits.use_for_tuning), so fused_lr_deg has degradation to "
                         "learn from. Rules / CDFs / gates stay clean-only. Implies a refit")
    args = ap.parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    prep = get_fusion(cfg, args.model, LR_KEY, args.scale_dataset, args.recompute or args.include_degraded,
                      n_per_class=args.pixels_per_class, n_uniform=args.uniform_per_seq, l2=args.l2,
                      deg_variant=args.deg_variant, ref_model=args.ref_model, include_degraded=args.include_degraded,
                      lr_reg_C=args.lr_reg_C)
    p = prep["fusion"]
    if p.get("include_degraded"):
        print(f"regressions also fitted on {len(p['degraded_sequences'])} degraded train sequences "
              f"({p['n_degraded_lr_pixels']} pixels), conditions: {', '.join(p['degraded_conditions']) or '-'}; "
              f"excluded {len(p['degraded_excluded'])} (heldout / unseen type)")
    print(f"cues: {p['cues']}   keys: {available_keys(p)}")
    for n in p.get("notes", []):
        print(f"  note: {n}")
    for k, a in p.get("train_auroc", {}).items():
        print(f"  train AUROC {k:26s} {a:.3f}")
    if "parallax" in p["gates"]:
        g = p["gates"]["parallax"]
        print(f"  parallax gate: centre {g['centre']:.3f} (parallax {np.exp(g['centre']) - PARALLAX_EPS:.4f}), "
              f"width {g['width']:.3f}")
    for key, lr in p["lr"].items():
        print(f"  {key}: " + ", ".join(f"{f}={w:+.3f}" for f, w in zip(lr["features"], lr["w"])))
    if args.loso:
        print_loso(loso_fusion(cfg, args.model, recompute=args.recompute or args.include_degraded, prep=prep))


if __name__ == "__main__":
    main()
