"""
Degradation-aware motion threshold (Week 4, the missed-motion half): under degradation the motion scores shrink
(Week 3: at motion blur 3 VGGT4D's miss rate doubles while its AUROC barely drops), so the clean threshold
becomes too strict. Instead of one threshold t0, a pixel is moving where

    score > t(d) = t0 * g(d),    g monotone decreasing, g(0) = 1,

d = Isha's degradation score of the pixel (or its frame / sequence mean, --deg_level) and t0 = the score's clean
tuned threshold (<cache_root>/results/thresholds.json, scripts/tune_mask_threshold.py, static-FPR rule).
Families (--family), k >= 0:
    exp        g(d) = exp(-k * d)                       (one parameter: k)
    exp_hinge  g(d) = exp(-k * max(0, d - d0))          (two: k, d0 in [0, 1); pixels below d0 keep t0)
On clean frames (d ~ 0) t ~ t0, so the clean operating point is unchanged where nothing is degraded.

Usage (from repo root; after tune_mask_threshold and the degradation score: run/cache_degscore.py,
scripts/fit_degscore.py):
    python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global
    python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global
    python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_rule_mean \
        --family exp_hinge --deg_level frame
    python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_lr_deg
    # then evaluate with it (clean and degraded), fixed vs adaptive side by side:
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global \
        --condition dynamic__motion_blur_3 --adaptive_threshold
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --adaptive_threshold --run_missing
    python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml --run_missing

    from eval.adaptive_threshold import prepare_adaptive, adaptive_threshold
    ad = prepare_adaptive(cfg, "vggt4d", "vggt4d_global")            # saved fit + Isha's scorer
    with np.load(path) as z:
        t, d = adaptive_threshold(z, ad, score.shape)                  # (S,H,W) threshold, degradation
    pred = score > t

Fit (train only): Sintel caches whose scene is in the train partition and whose degradation type is seen
(data.splits.use_for_tuning): the clean <scene>.npz plus every degraded <scene>__<condition>.npz, chosen from the
FILE NAME (heldout-scene and haze caches are never opened). k (and d0) minimise the pooled miss rate on the
moving tuning sequences subject to the pooled static-scene FPR <= --max_static_fpr (0.1) over the static tuning
sequences, clean and degraded (static = GT-dynamic fraction <= --static_max_dyn_frac, 0.001, as in
tune_mask_threshold: mountain_1 / sleeping_1 / sleeping_2 and their degraded copies). Ties: the smaller k, then
the larger d0 (the least change from t0). If even k = 0 (= the fixed threshold) breaks the constraint, k = 0
is kept and the fit is marked feasible = false. Counts are exact: a pixel with score s and h = d (or
max(0, d - d0)) > 0 is flagged iff k > log(t0 / s) / h, so one sorted pass per sequence gives the counts at
every grid k (--n_k values in [0, --k_max]). GT: eval.run_mask_eval.gt_for_cache (default EPE, occlusions
removed). A sequence without a degradation cue file is left out (listed under "excluded").
Degradation score: degscore.sequence_score(cache_root, "sintel", <sequence>, load_model(cache_root)
["scorers"][--deg_variant]), as eval/fusion.py calls it: (S,H,W) P(degraded) from
<cache_root>/degscore/sintel/<sequence>.npz and <cache_root>/results/degscore_model.json. NaN -> 0.

Score keys: any float score eval/mask_scores.py reads (stored fields, vggt4d_global, easi3r_global, the fused
keys fused_rule_mean / fused_lr_deg / ..., geometric); derived ones need their clean scale / fit already saved.

Outputs (<cache_root>/results/):
    thresholds_adaptive.json   {"<model>": {"<score_key>": {t0, family, params {k[, d0]}, deg_level,
                               deg_variant, max_static_fpr, static_max_dyn_frac, feasible, fit {miss_rate,
                               static_fpr, moving_fpr, iou at the fit} and fixed {same at k = 0}, sequences,
                               static_sequences, conditions, excluded {name: reason}, created}}} (merged; other
                               entries kept). Read by eval/run_mask_eval.py --adaptive_threshold, which refuses
                               a fit whose t0 is no longer the clean threshold (refit after re-tuning).
    adaptive_threshold/<model>__<score_key>_curve.csv   per grid point: k, d0, miss_rate, static_fpr,
                               moving_fpr, iou, miss_rate_clean, miss_rate_degraded, feasible, selected
Seed: none needed (no sampling). Lazy imports: degscore, the cache readers.
"""
import argparse
import csv
import datetime
import json
import os
import warnings

import numpy as np

ADAPTIVE_FILE = "thresholds_adaptive.json"
FAMILIES = {"exp": ("k",), "exp_hinge": ("k", "d0")}
DEG_LEVELS = ("pixel", "frame", "sequence")
DEFAULT_FAMILY = "exp"
DEFAULT_DEG_LEVEL = "pixel"
DEFAULT_DEG_VARIANT = "full"                   # eval/fusion.py DEFAULT_DEG_VARIANT
DEFAULT_MAX_STATIC_FPR = 0.1
DEFAULT_STATIC_MAX_DYN_FRAC = 0.001            # scripts/tune_mask_threshold.py default
DEFAULT_K_MAX = 10.0
DEFAULT_N_K = 101
DEFAULT_D0_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DATASET = "sintel"                             # the only dataset with GT motion masks
VERSION = 1


def adaptive_path(cache_root):
    return os.path.join(cache_root, "results", ADAPTIVE_FILE)


def curve_path(cache_root, model, score_key):
    return os.path.join(cache_root, "results", "adaptive_threshold", f"{model}__{score_key}_curve.csv")


# ----------------------------------------------------------------------------- the threshold
def hinge(d, d0=0.0):
    """h(d) >= 0: d for exp, max(0, d - d0) for exp_hinge. NaN -> 0 (no degradation evidence: keep t0)."""
    d = np.nan_to_num(np.asarray(d, np.float64), nan=0.0)
    return np.maximum(d - float(d0), 0.0)


def check_params(family, params):
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r} ({', '.join(FAMILIES)})")
    k = float(params["k"])
    d0 = float(params.get("d0", 0.0)) if family == "exp_hinge" else 0.0
    if k < 0 or not 0 <= d0 < 1:
        raise ValueError(f"need k >= 0 and 0 <= d0 < 1, got k={k}, d0={d0}")
    return k, d0


def g(d, family, params):
    """The multiplier g(d) in (0, 1]: monotone decreasing in d, g(0) = 1."""
    k, d0 = check_params(family, params)
    return np.exp(-k * hinge(d, d0))


def threshold_map(t0, d, family, params):
    """t0 * g(d), float32, same shape as d."""
    return (float(t0) * g(d, family, params)).astype(np.float32)


def frame_level(d, level, valid=None):
    """Pixel degradation (S,H,W) -> the level the threshold reads: pixel (as is), frame (mean over the frame's
    finite (valid) pixels, broadcast), sequence (one mean). NaN -> 0."""
    d = np.asarray(d, np.float32)
    if level == "pixel":
        return np.nan_to_num(d, nan=0.0)
    if level not in DEG_LEVELS:
        raise ValueError(f"unknown deg_level {level!r} ({', '.join(DEG_LEVELS)})")
    m = np.isfinite(d) if valid is None else np.isfinite(d) & np.asarray(valid, bool)
    x = np.where(m, d, 0.0)
    if level == "frame":
        n = m.reshape(len(d), -1).sum(1)
        f = np.where(n > 0, x.reshape(len(d), -1).sum(1) / np.maximum(n, 1), 0.0)
        return np.broadcast_to(f.astype(np.float32)[:, None, None], d.shape).copy()
    v = float(x.sum() / m.sum()) if m.any() else 0.0
    return np.full(d.shape, v, np.float32)


# ----------------------------------------------------------------------------- degradation score
def load_scorer(cache_root, variant=DEFAULT_DEG_VARIANT):
    from degscore import load_model
    doc = load_model(cache_root)
    if variant not in doc["scorers"]:
        raise KeyError(f"degscore model has no variant {variant!r} ({', '.join(doc['scorers'])})")
    return doc["scorers"][variant]


def degradation(cache_root, z, scorer, shape):
    """(S,H,W) P(degraded) of the cache's sequence (degscore.sequence_score, as eval/fusion.py calls it).
    FileNotFoundError without a cue file; ValueError if it does not match the score's frames / shape."""
    from degscore import cue_path, sequence_score
    from eval.fusion import sequence_of
    name = sequence_of(z)
    d = sequence_score(cache_root, str(z["dataset"]), name, scorer)
    if tuple(d.shape) != tuple(shape):
        raise ValueError(f"degradation score {d.shape} vs motion score {tuple(shape)} for {name}")
    with np.load(cue_path(cache_root, str(z["dataset"]), name), allow_pickle=False) as c:
        cn = [str(n) for n in c["frame_names"]] if "frame_names" in c.files else []
    files = z.files if hasattr(z, "files") else list(z)
    if cn and "frame_names" in files and cn != [str(n) for n in z["frame_names"]]:
        raise ValueError(f"cue file of {name} has other frames than the cache")
    return d


# ----------------------------------------------------------------------------- exact counts over a k grid
def critical_k(score, t0, h):
    """Per pixel, the k above which it is flagged: score > t0 * exp(-k h) <=> k > log(t0 / score) / h.
    -inf: flagged at every k >= 0 (score > t0); +inf: never (score <= t0 with h = 0, score <= 0, NaN)."""
    s = np.asarray(score, np.float64)
    h = np.asarray(h, np.float64)
    out = np.full(s.shape, np.inf)
    out[s > t0] = -np.inf
    m = (s > 0) & (s <= t0) & (h > 0)
    out[m] = np.log(t0 / s[m]) / h[m]
    return out


def count_flagged(kcrit, k_grid):
    """# pixels flagged (kcrit < k) at every k of the grid."""
    return np.searchsorted(np.sort(np.ravel(kcrit)), np.asarray(k_grid, np.float64), side="left").astype(np.int64)


def sequence_counts(score, d, gt, valid, t0, k_grid, d0_grid=(0.0,)):
    """Exact counts of `score > t0 exp(-k max(0, d - d0))` at every (d0, k): {"tp", "fp": (len(d0), len(k))
    int, "n_dyn", "n_static": int}. d is already at its level (frame_level)."""
    score = np.asarray(score, np.float32)
    gt, valid = np.asarray(gt, bool), np.asarray(valid, bool)
    dyn, sta = valid & gt, valid & ~gt
    tp = np.zeros((len(d0_grid), len(k_grid)), np.int64)
    fp = np.zeros_like(tp)
    s_dyn, s_sta = score[dyn], score[sta]
    d_dyn, d_sta = np.asarray(d)[dyn], np.asarray(d)[sta]
    for i, d0 in enumerate(d0_grid):
        tp[i] = count_flagged(critical_k(s_dyn, t0, hinge(d_dyn, d0)), k_grid)
        fp[i] = count_flagged(critical_k(s_sta, t0, hinge(d_sta, d0)), k_grid)
    return {"tp": tp, "fp": fp, "n_dyn": int(dyn.sum()), "n_static": int(sta.sum())}


def _ratio(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def pooled_curves(recs):
    """Sequence records (sequence_counts + "static", "degraded") -> {metric: (len(d0), len(k))} pooled curves."""
    def pool(sel, k):
        rs = [r for r in recs if sel(r)]
        return sum(r[k] for r in rs) if rs else None
    shape = recs[0]["tp"].shape
    out = {}
    for name, sel in (("", lambda r: not r["static"]), ("_clean", lambda r: not r["static"] and not r["degraded"]),
                      ("_degraded", lambda r: not r["static"] and r["degraded"])):
        tp, nd = pool(sel, "tp"), pool(sel, "n_dyn")
        out[f"miss_rate{name}"] = np.full(shape, np.nan) if tp is None else 1 - _ratio(tp, nd)
    tp, fp = pool(lambda r: not r["static"], "tp"), pool(lambda r: not r["static"], "fp")
    nd, ns = pool(lambda r: not r["static"], "n_dyn"), pool(lambda r: not r["static"], "n_static")
    if tp is None:
        out["moving_fpr"] = out["iou"] = np.full(shape, np.nan)
    else:
        out["moving_fpr"] = _ratio(fp, ns)
        out["iou"] = _ratio(tp, nd + fp)                       # tp / (tp + fp + fn), fn = n_dyn - tp
    sfp, sns = pool(lambda r: r["static"], "fp"), pool(lambda r: r["static"], "n_static")
    out["static_fpr"] = np.full(shape, np.nan) if sfp is None else _ratio(sfp, sns)
    return out


def select(curves, k_grid, d0_grid, max_static_fpr=DEFAULT_MAX_STATIC_FPR):
    """(i_d0, i_k, feasible): the grid point with the smallest pooled miss rate among those with static FPR <=
    max_static_fpr; ties -> smaller k, then larger d0. Infeasible everywhere (or no static sequences: ValueError)
    -> k = 0 (the fixed threshold), feasible False."""
    sfpr, miss = curves["static_fpr"], curves["miss_rate"]
    if not np.isfinite(sfpr).any():
        raise ValueError("no static tuning sequences: the static-FPR constraint is undefined")
    ok = np.isfinite(sfpr) & (sfpr <= max_static_fpr) & np.isfinite(miss)
    if not ok.any():
        return int(np.argmin(np.abs(np.asarray(d0_grid)))), int(np.argmin(np.asarray(k_grid))), False
    cand = [(miss[i, j], k_grid[j], -d0_grid[i], i, j) for i, j in zip(*np.nonzero(ok))]
    best = min(cand)
    return best[3], best[4], True


# ----------------------------------------------------------------------------- tuning files (train only)
def tuning_files(cache_root, model):
    """-> (files, excluded {name: reason}): clean and degraded Sintel caches of train-partition scenes with a
    seen degradation type, decided from the file name only (heldout / unseen-type caches are never opened)."""
    import glob
    from data.degraded import split_sequence_name
    from data.splits import partition, use_for_tuning
    from degrade import parse_condition
    keep, excluded = [], {}
    for f in sorted(glob.glob(os.path.join(cache_root, model, DATASET, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        scene, cond = split_sequence_name(name)
        op = None
        if cond is not None:
            try:
                _, op, _ = parse_condition(cond)
            except ValueError:
                excluded[name] = "not a synthetic degraded condition"
                continue
        if use_for_tuning(DATASET, scene, synthetic=op):
            keep.append(f)
        elif partition(DATASET, scene) != "train":
            excluded[name] = "heldout scene"
        else:
            excluded[name] = f"unseen type {op}"
    return keep, excluded


def k_grid_of(k_max=DEFAULT_K_MAX, n_k=DEFAULT_N_K):
    if n_k < 2 or k_max <= 0:
        raise ValueError("need n_k >= 2 and k_max > 0")
    return np.r_[0.0, np.geomspace(k_max / 1000.0, k_max, n_k - 1)]


def collect(cfg, model, score_key, t0, scorer, deg_level, k_grid, d0_grid, static_max_dyn_frac,
            files=None, gt_fn=None):
    """Per tuning sequence: exact counts on the grid. gt_fn(z, shape) -> (gt, valid) overrides the GT (tests).
    -> (records, excluded)."""
    from data.degraded import split_sequence_name
    from eval.mask_scores import load_score, prepare_score
    from eval.run_mask_eval import as_score
    root = cfg["cache_root"]
    excluded = {}
    if files is None:
        files, excluded = tuning_files(root, model)
    prepared = prepare_score(cfg, model, score_key, fit_if_missing=False, percentiles=None)
    recs = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        scene, cond = split_sequence_name(name)
        with np.load(f, allow_pickle=False) as z:
            if str(z["scene"]) != scene:
                raise ValueError(f"{name}: cache scene {z['scene']} does not match its file name")
            score, binary = as_score(load_score(z, score_key, prepared), score_key)
            if binary:
                raise ValueError(f"{score_key} is a binary mask: nothing to threshold")
            try:
                d = degradation(root, z, scorer, score.shape)
            except FileNotFoundError as e:
                excluded[name] = f"no degradation cue file ({e})"
                continue
            if gt_fn is not None:
                gt, valid = gt_fn(z, score.shape)
            else:
                from eval.geometric_score import default_gt_args
                from eval.run_mask_eval import gt_for_cache
                gt, valid = gt_for_cache(z, DATASET, cfg, default_gt_args(), shape=score.shape)
        d = frame_level(d, deg_level, valid)
        c = sequence_counts(score, d, gt, valid, t0, k_grid, d0_grid)
        n_valid = c["n_dyn"] + c["n_static"]
        recs.append({"name": name, "scene": scene, "condition": cond or "dynamic", "degraded": cond is not None,
                     "static": bool(n_valid and c["n_dyn"] / n_valid <= static_max_dyn_frac),
                     "deg_mean": float(d[np.asarray(valid, bool)].mean()) if np.any(valid) else float("nan"), **c})
        del score, d, gt, valid
    if not recs:
        raise FileNotFoundError(f"no train-partition {DATASET} caches of {model} with degradation cue files")
    return recs, excluded


def point(curves, i, j):
    return {m: float(v[i, j]) for m, v in curves.items()}


def fit_adaptive(cfg, model, score_key, family=DEFAULT_FAMILY, deg_level=DEFAULT_DEG_LEVEL,
                 deg_variant=DEFAULT_DEG_VARIANT, max_static_fpr=DEFAULT_MAX_STATIC_FPR,
                 static_max_dyn_frac=DEFAULT_STATIC_MAX_DYN_FRAC, k_max=DEFAULT_K_MAX, n_k=DEFAULT_N_K,
                 d0_grid=DEFAULT_D0_GRID, t0=None, scorer=None, files=None, gt_fn=None, save=True):
    """Fit k (and d0) for one (model, score_key) -> the saved entry (and the curve CSV)."""
    from eval.run_mask_eval import clean_threshold, load_thresholds, thresholds_path
    root = cfg["cache_root"]
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if t0 is None:
        t0 = clean_threshold(load_thresholds(root), model, score_key)
        if t0 is None:
            raise SystemExit(f"no clean threshold for {model} / {score_key} in {thresholds_path(root)} "
                             f"(python -m scripts.tune_mask_threshold --model {model} --score_key {score_key})")
    if t0 <= 0:
        raise ValueError(f"t0 = {t0}: the multiplicative threshold t0 * g(d) needs t0 > 0")
    scorer = scorer if scorer is not None else load_scorer(root, deg_variant)
    kg = k_grid_of(k_max, n_k)
    dg = tuple(float(x) for x in d0_grid) if family == "exp_hinge" else (0.0,)
    recs, excluded = collect(cfg, model, score_key, t0, scorer, deg_level, kg, dg, static_max_dyn_frac,
                             files=files, gt_fn=gt_fn)
    curves = pooled_curves(recs)
    i, j, feasible = select(curves, kg, dg, max_static_fpr)
    if not feasible:
        warnings.warn(f"{model}/{score_key}: static FPR > {max_static_fpr} already at the fixed threshold; "
                      "keeping k = 0", stacklevel=2)
    params = {"k": float(kg[j])}
    if family == "exp_hinge":
        params["d0"] = float(dg[i])
    i0 = dg.index(0.0) if 0.0 in dg else 0
    entry = {"version": VERSION, "t0": float(t0), "threshold_source": "thresholds.json", "family": family,
             "params": params, "deg_level": deg_level, "deg_variant": deg_variant,
             "max_static_fpr": float(max_static_fpr), "static_max_dyn_frac": float(static_max_dyn_frac),
             "objective": "min pooled miss rate (moving train sequences, clean + degraded) s.t. pooled static FPR "
                          "<= max_static_fpr (static train sequences, clean + degraded)",
             "feasible": bool(feasible), "fit": point(curves, i, j), "fixed": point(curves, i0, 0),
             "k_grid": {"k_max": float(k_max), "n_k": int(n_k)}, "d0_grid": list(dg),
             "sequences": [r["name"] for r in recs], "static_sequences": [r["name"] for r in recs if r["static"]],
             "conditions": sorted({r["condition"] for r in recs if r["degraded"]}),
             "n_sequences": len(recs), "excluded": excluded,
             "created": datetime.datetime.now().isoformat(timespec="seconds")}
    if save:
        write_entry(root, model, score_key, entry)
        write_curve(curve_path(root, model, score_key), curves, kg, dg, max_static_fpr, (i, j))
    return entry


def write_curve(path, curves, k_grid, d0_grid, max_static_fpr, sel):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["d0", "k", "miss_rate", "static_fpr", "moving_fpr", "iou", "miss_rate_clean", "miss_rate_degraded",
            "feasible", "selected"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, d0 in enumerate(d0_grid):
            for j, k in enumerate(k_grid):
                s = curves["static_fpr"][i, j]
                w.writerow([d0, k] + [curves[c][i, j] for c in cols[2:8]]
                           + [bool(np.isfinite(s) and s <= max_static_fpr), (i, j) == tuple(sel)])


# ----------------------------------------------------------------------------- saved fits
def read_adaptive(cache_root):
    p = adaptive_path(cache_root)
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return json.load(fh)


def write_entry(cache_root, model, score_key, entry):
    data = read_adaptive(cache_root)
    data.setdefault(model, {})[score_key] = entry
    p = adaptive_path(cache_root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(p + ".tmp", p)


def get_entry(cache_root, model, score_key):
    return read_adaptive(cache_root).get(model, {}).get(score_key)


def prepare_adaptive(cfg, model, score_key, t0=None):
    """The saved fit of (model, score_key) + its degradation scorer, checked against the current clean threshold
    (t0, default thresholds.json). SystemExit if there is none or it is stale."""
    from eval.run_mask_eval import clean_threshold, load_thresholds
    root = cfg["cache_root"]
    entry = get_entry(root, model, score_key)
    if entry is None:
        raise SystemExit(f"no adaptive threshold for {model} / {score_key} in {adaptive_path(root)} "
                         f"(python -m eval.adaptive_threshold --model {model} --score_key {score_key})")
    t0 = t0 if t0 is not None else clean_threshold(load_thresholds(root), model, score_key)
    if t0 is None or not np.isclose(float(entry["t0"]), float(t0), rtol=1e-9, atol=0):
        raise SystemExit(f"the adaptive fit of {model} / {score_key} was made at t0 = {entry['t0']:g}, but the "
                         f"clean threshold is now {t0}: refit (python -m eval.adaptive_threshold ...)")
    check_params(entry["family"], entry["params"])
    return {"entry": entry, "scorer": load_scorer(root, entry["deg_variant"]), "cache_root": root}


def adaptive_threshold(z, prepared, shape, valid=None):
    """-> (t (S,H,W) float32, d (S,H,W) float32 at the fit's level) for one open cache."""
    e = prepared["entry"]
    d = degradation(prepared["cache_root"], z, prepared["scorer"], shape)
    d = frame_level(d, e["deg_level"], valid)
    return threshold_map(e["t0"], d, e["family"], e["params"]), d


def describe(entry):
    p = entry["params"]
    g_txt = (f"exp(-{p['k']:.4g} d)" if entry["family"] == "exp"
             else f"exp(-{p['k']:.4g} max(0, d - {p['d0']:.2f}))")
    return f"t = {entry['t0']:.4g} * {g_txt}, d = {entry['deg_level']} degradation ({entry['deg_variant']})"


# ----------------------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt4d", help="vggt4d | easi3r | vggt (cache folder)")
    ap.add_argument("--score_key", default="vggt4d_global",
                    help="vggt4d_global, easi3r_global, fused_rule_mean, fused_lr_deg, or any float score key")
    ap.add_argument("--family", default=DEFAULT_FAMILY, choices=list(FAMILIES))
    ap.add_argument("--deg_level", default=DEFAULT_DEG_LEVEL, choices=DEG_LEVELS,
                    help="degradation the threshold reads: per pixel, frame mean or sequence mean")
    ap.add_argument("--deg_variant", default=DEFAULT_DEG_VARIANT, help="degscore model variant")
    ap.add_argument("--max_static_fpr", type=float, default=DEFAULT_MAX_STATIC_FPR)
    ap.add_argument("--static_max_dyn_frac", type=float, default=DEFAULT_STATIC_MAX_DYN_FRAC)
    ap.add_argument("--k_max", type=float, default=DEFAULT_K_MAX)
    ap.add_argument("--n_k", type=int, default=DEFAULT_N_K)
    ap.add_argument("--d0_grid", type=float, nargs="+", default=list(DEFAULT_D0_GRID), help="exp_hinge only")
    return ap


def main(argv=None):
    import yaml
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    e = fit_adaptive(cfg, args.model, args.score_key, args.family, args.deg_level, args.deg_variant,
                     args.max_static_fpr, args.static_max_dyn_frac, args.k_max, args.n_k, args.d0_grid)
    print(f"{args.model} / {args.score_key}: {describe(e)}" + ("" if e["feasible"] else "  [INFEASIBLE: k = 0]"))
    print(f"  {e['n_sequences']} train sequences ({len(e['static_sequences'])} static), "
          f"{len(e['conditions'])} degraded conditions; excluded {len(e['excluded'])}")
    for name, m in (("fixed", e["fixed"]), ("adaptive", e["fit"])):
        print(f"  {name:8s} miss={m['miss_rate']:.4f} (clean {m['miss_rate_clean']:.4f}, degraded "
              f"{m['miss_rate_degraded']:.4f})  static FPR={m['static_fpr']:.4f}  moving FPR={m['moving_fpr']:.4f}"
              f"  IoU={m['iou']:.4f}")
    print(f"-> {adaptive_path(cfg['cache_root'])}")
    return e


if __name__ == "__main__":
    main()
