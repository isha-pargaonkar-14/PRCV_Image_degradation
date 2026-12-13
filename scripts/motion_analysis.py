"""
Week 2 motion study: how much dynamic content, how large the moving objects are, and objects moving with
the camera relate to pose / depth / motion-mask quality, per model, on Sintel; and whether the trend
carries over to TUM RGB-D (walking_* vs sitting_*, *_static vs moving camera).

Usage (from repo root, after the evals below have written their CSVs):
    python -m data.sintel_masks --paths configs/paths_<name>.yaml            # motion_stats_sintel.csv
    python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt     # (and vggt4d)
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --dataset sintel
    python -m scripts.motion_analysis --paths configs/paths_<name>.yaml
    python -m scripts.motion_analysis --paths configs/paths_<name>.yaml --models vggt vggt4d \
        --bin_thresholds 0.05 0.2 --mask_csv easi3r=masks_sintel_easi3r__dynamic_mask_easi3r.csv
    python -m scripts.motion_analysis --paths configs/paths_<name>.yaml --scale_ratio_range 0.33 3

Inputs (<cache_root>/results/):
    dynamic_<sintel|tum>_<model>.csv   eval/run_dynamic_eval.py, one row per sequence (pose, depth, and on
                                       Sintel dyn_frac + depth_{static,dynamic}_AbsRel)
    masks_sintel_<model>*.csv          eval/run_mask_eval.py (level="sequence" rows: iou, miss_rate, fpr).
                                       Default file masks_sintel_<model>.csv, else the first match in name
                                       order; pick another with --mask_csv <model>=<file name>
    motion_stats_sintel.csv            data/sintel_masks.py: dyn_frac, comoving_frac, largest_comp_frac.
                                       Without it dyn_frac falls back to the dynamic CSV's and the other
                                       two are missing (noted in the report)
    Only rows with condition == --condition (default "dynamic", i.e. undegraded) are used.
    Models whose CSVs don't exist are skipped with a note (e.g. vggt4d before it is cached; vggt has no
    mask CSV because it has no dynamic score; easi3r has no dynamic_* CSV because it caches no poses).

Output:
    <cache_root>/results/motion_analysis.md          tables: overview, Spearman correlations, static vs
                                                     dynamic depth, dynamic-content bins, TUM groups vs the
                                                     Sintel trend, per-scene values
    <cache_root>/results/motion_analysis_scenes.csv  merged per-scene values, all models
    <cache_root>/figures/motion_analysis/<model>_{scatter,static_vs_dynamic,bins_<var>,tum}.png
Every scene carries its partition (data.splits; train | heldout): correlations are reported over all
scenes and per partition, figures mark heldout scenes with orange triangles. Deterministic (no sampling).

Degenerate poses: sequences with pose_degenerate = True in the dynamic CSV (GT camera nearly still, so the
Sim(3) alignment of camera centres is ill-posed and ATE / AUC@30 are meaningless) are left out of every pose
statistic and listed in their own table; their depth still counts. --min_path_length / --min_rot_deg
recompute the flag from gt_path_length / gt_rot_total_deg with other thresholds (same rule as
eval/run_dynamic_eval.py) without rerunning the eval.
Two depth scale fits (Sintel): "all-pixel" = one median scale over every scored pixel (depth_AbsRel,
depth_{static,dynamic}_AbsRel); "static-pixel" = median scale fitted on GT-static pixels only
(depth_staticfit_*). A large static-pixel error under the all-pixel fit that vanishes under the static-pixel
fit is a scale effect of the moving object, not a geometry error.
Depth scale outliers: scenes whose depth_scale_ratio (static-pixel / all-pixel median scale) lies outside
--scale_ratio_range (default 0.5 2) have their static-pixel-fit values (depth_staticfit_*) left out of every
statistic (paired table, gap correlation, correlations, bin means, figures) and are listed in their own table
with the raw values; their all-pixel-fit depth, pose and mask results still count.
Co-moving content: comoving_frac correlations and bins are skipped (with a note) when fewer than
--comoving_min_scenes (3) scenes have comoving_frac above --comoving_min_frac (0.01).
Bins: relative ATE (ate_rel) is shown before raw ATE; "n pose" / "n static-px" columns (and the per-metric
n under each bar) count the scenes that actually have the value (pose-degenerate scenes and scale outliers
reduce them).
"""
import argparse
import csv
import glob
import math
import os
import re

import numpy as np
import yaml

MODELS = ("vggt", "vggt4d", "easi3r")
MOTION_VARS = ("dyn_frac", "largest_comp_frac", "comoving_frac")
MOTION_LABELS = {"dyn_frac": "dynamic fraction", "largest_comp_frac": "largest dynamic component",
                 "comoving_frac": "co-moving fraction"}
POSE_METRICS = ("ATE", "RPE_trans", "RPE_rot_deg")
DEPTH_METRICS = ("depth_AbsRel", "depth_staticfit_AbsRel")
MASK_METRICS = ("mask_iou", "mask_miss_rate")
OPTIONAL_METRICS = ("ate_rel", "stage1_ATE", "stage1_ate_rel")    # stage1_*: VGGT4D poses before its mask
# every pose column that a degenerate GT path makes meaningless (blanked for pose_degenerate sequences)
POSE_KEYS = POSE_METRICS + OPTIONAL_METRICS + ("AUC@30", "RRA@15", "RTA@15")
TUM_METRICS = POSE_METRICS + ("ate_rel", "depth_AbsRel")
FITS = {"all": ("depth_static_AbsRel", "depth_dynamic_AbsRel", "depth_gap"),            # all-pixel scale
        "static": ("depth_staticfit_static_AbsRel", "depth_staticfit_dynamic_AbsRel", "depth_staticfit_gap")}
FIT_LABELS = {"all": "all-pixel scale", "static": "static-pixel scale"}
# every value that depends on the static-pixel scale fit (blanked for depth-scale outliers)
STATICFIT_KEYS = ("depth_staticfit_AbsRel",) + FITS["static"]
DEFAULT_SCALE_RANGE = (0.5, 2.0)
DEFAULT_COMOVING_MIN_FRAC, DEFAULT_COMOVING_MIN_SCENES = 0.01, 3
REL_BEFORE_RAW = {"ATE": "ate_rel", "stage1_ATE": "stage1_ate_rel"}    # bin tables / plots: rel first
BIN_NAMES = ("small", "moderate", "large")
DEFAULT_BINS = (0.10, 0.30)
PARTITIONS = ("train", "heldout")
COLORS = {"train": "#257de0", "heldout": "#f47230"}       # categorical slots 1-2 (dataviz palette)
MARKERS = {"train": "o", "heldout": "^"}
SIZES = {"train": 36, "heldout": 56}                    # triangles look smaller at equal area
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------- CSV reading
def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def scene_partition(dataset, scene, row):
    p = (row or {}).get("partition")
    if p in PARTITIONS:
        return p
    from data.splits import partition          # old CSVs without the column
    return partition(dataset, scene)


def keep_condition(row, condition):
    """Rows of the requested condition; failed rows (no condition column value) are kept so their status
    can still be reported, but never win over a real row of the same scene (see by_scene)."""
    c = row.get("condition", "")
    return c == condition or c == ""


def by_scene(rows, notes, label):
    """list of rows -> {scene: row}; a duplicated scene keeps the row with a condition (warned)."""
    out = {}
    for r in rows:
        s = r.get("scene", "")
        if not s:
            continue
        if s in out:
            if out[s].get("condition") and r.get("condition"):
                notes.append(f"{label}: scene {s} appears twice, kept the first row")
            if not out[s].get("condition"):
                out[s] = r
            continue
        out[s] = r
    return out


def load_dynamic(results_dir, dataset, model, condition, notes):
    path = os.path.join(results_dir, f"dynamic_{dataset}_{model}.csv")
    if not os.path.exists(path):
        return None, path
    rows = [r for r in read_csv(path) if keep_condition(r, condition)]
    return by_scene(rows, notes, os.path.basename(path)), path


def find_mask_csv(results_dir, model, choice=None):
    """-> (path or None, other candidate file names)."""
    cands = sorted(glob.glob(os.path.join(results_dir, f"masks_sintel_{model}.csv")) +
                   glob.glob(os.path.join(results_dir, f"masks_sintel_{model}__*.csv")))
    names = [os.path.basename(c) for c in cands]
    if choice:
        path = choice if os.path.isabs(choice) else os.path.join(results_dir, choice)
        return (path if os.path.exists(path) else None), names
    if not cands:
        return None, []
    default = os.path.join(results_dir, f"masks_sintel_{model}.csv")
    path = default if default in cands else cands[0]
    return path, [n for n in names if n != os.path.basename(path)]


def load_masks(path, condition, notes):
    rows = [r for r in read_csv(path) if r.get("level") == "sequence" and keep_condition(r, condition)]
    out = {}
    for s, r in by_scene(rows, notes, os.path.basename(path)).items():
        out[s] = {"mask_iou": to_float(r.get("iou")), "mask_miss_rate": to_float(r.get("miss_rate")),
                  "mask_fpr": to_float(r.get("fpr")), "partition": r.get("partition", "")}
    return out


def load_motion_stats(results_dir):
    path = os.path.join(results_dir, "motion_stats_sintel.csv")
    if not os.path.exists(path):
        return None, path
    return {r["scene"]: r for r in read_csv(path)}, path


# ----------------------------------------------------------------------------- per-scene records
SINTEL_NUMERIC = (POSE_KEYS + DEPTH_METRICS +
                  ("depth_static_AbsRel", "depth_dynamic_AbsRel", "dyn_frac", "depth_staticfit_static_AbsRel",
                   "depth_staticfit_dynamic_AbsRel", "depth_scale_ratio", "gt_path_length", "gt_rot_total_deg"))
TUM_NUMERIC = POSE_KEYS + ("depth_AbsRel", "gt_path_length", "gt_rot_total_deg")


def parse_bool(v):
    """CSV 'True' / 'False' -> bool; anything else (missing, '') -> None."""
    return {"true": True, "false": False}.get(str(v).strip().lower())


def apply_pose_exclusion(rec, src, args):
    """Set rec['pose_degenerate'] (from the CSV, or recomputed when --min_path_length / --min_rot_deg are
    given) and blank every pose column of a degenerate sequence, keeping the raw values in rec['pose_raw']."""
    flag = parse_bool(src.get("pose_degenerate"))
    min_path = getattr(args, "min_path_length", None)
    min_rot = getattr(args, "min_rot_deg", None)
    if (min_path is not None or min_rot is not None) and finite(rec.get("gt_path_length")):
        from eval.run_dynamic_eval import is_pose_degenerate
        mp = min_path if min_path is not None else to_float(src.get("min_path_length"))
        mr = min_rot if min_rot is not None else to_float(src.get("min_rot_deg"))
        mp = mp if finite(mp) else 0.0
        mr = mr if finite(mr) else 0.0
        flag = is_pose_degenerate(rec["gt_path_length"], rec.get("gt_rot_total_deg", float("nan")), mp, mr)
    rec["pose_degenerate"] = bool(flag)
    rec["pose_raw"] = {k: rec.get(k, float("nan")) for k in POSE_KEYS}
    if flag:
        for k in POSE_KEYS:
            rec[k] = float("nan")


def apply_scale_exclusion(rec, args):
    """Set rec['scale_outlier'] (finite depth_scale_ratio outside --scale_ratio_range) and blank every
    static-pixel-fit value of an outlier, keeping the raw values in rec['staticfit_raw']."""
    lo, hi = getattr(args, "scale_ratio_range", None) or DEFAULT_SCALE_RANGE
    ratio = rec.get("depth_scale_ratio")
    out = finite(ratio) and not (lo <= ratio <= hi)
    rec["scale_outlier"] = bool(out)
    rec["staticfit_raw"] = {k: rec.get(k, float("nan")) for k in STATICFIT_KEYS}
    if out:
        for k in STATICFIT_KEYS:
            rec[k] = float("nan")


def sintel_records(dyn, masks, stats, args=None):
    """Merge one model's Sintel inputs (any may be None) -> list of per-scene dicts (sorted by scene)."""
    scenes = set()
    for src in (dyn, masks):
        scenes |= set(src or {})
    recs = []
    for s in sorted(scenes):
        d, m, st = (dyn or {}).get(s, {}), (masks or {}).get(s, {}), (stats or {}).get(s)
        r = {"dataset": "sintel", "scene": s, "partition": scene_partition("sintel", s, d or m or st),
             "status": d.get("status", "")}
        r.update({k: to_float(d.get(k)) for k in SINTEL_NUMERIC})
        r.update({k: m.get(k, float("nan")) for k in MASK_METRICS + ("mask_fpr",)})
        if st is not None:                       # GT motion stats win over the eval CSV's dyn_frac
            r.update({k: to_float(st.get(k)) for k in MOTION_VARS + ("comoving_of_dyn",)})
        else:
            r.update({k: float("nan") for k in ("largest_comp_frac", "comoving_frac", "comoving_of_dyn")})
        for st_k, dy_k, gap_k in FITS.values():
            r[gap_k] = r[dy_k] - r[st_k]
        apply_pose_exclusion(r, d, args)
        apply_scale_exclusion(r, args)
        recs.append(r)
    return recs


def tum_groups(scene):
    """'fr3_walking_xyz' -> ('walking', 'moving'); 'fr3_sitting_static' -> ('sitting', 'static')."""
    m = re.match(r"^(?:fr\d_)?(walking|sitting)_(.+)$", scene)
    if not m:
        return "other", "moving" if not scene.endswith("_static") else "static"
    return m.group(1), "static" if m.group(2) == "static" else "moving"


def tum_records(dyn, args=None):
    recs = []
    for s, d in sorted((dyn or {}).items()):
        motion, camera = tum_groups(s)
        r = {"dataset": "tum", "scene": s, "partition": scene_partition("tum", s, d),
             "human_motion": motion, "camera": camera, "status": d.get("status", "")}
        r.update({k: to_float(d.get(k)) for k in TUM_NUMERIC})
        apply_pose_exclusion(r, d, args)
        recs.append(r)
    return recs


# ----------------------------------------------------------------------------- statistics
def spearman(x, y):
    """-> (rho, p, n) over pairs where both are finite; NaN rho / p when n < 3 or a side is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan"), float("nan"), n
    from scipy.stats import spearmanr           # lazy
    res = spearmanr(x[ok], y[ok])
    return float(res[0]), float(res[1]), n


def nanmean(vals):
    v = np.asarray([x for x in vals if finite(x)], float)
    return float(v.mean()) if v.size else float("nan")


def nanmedian(vals):
    v = np.asarray([x for x in vals if finite(x)], float)
    return float(np.median(v)) if v.size else float("nan")


def has_values(recs, key):
    return any(finite(r.get(key)) for r in recs)


def metrics_present(recs):
    keys = POSE_METRICS + OPTIONAL_METRICS + DEPTH_METRICS + MASK_METRICS
    return [k for k in keys if has_values(recs, k)]


def correlation_table(recs, xs, ys):
    """-> rows {x, y, rho, p, n, rho_train, n_train, rho_heldout, n_heldout}."""
    out = []
    for x in xs:
        for y in ys:
            row = {"x": x, "y": y}
            row["rho"], row["p"], row["n"] = spearman([r[x] for r in recs], [r[y] for r in recs])
            for p in PARTITIONS:
                sub = [r for r in recs if r["partition"] == p]
                row[f"rho_{p}"], _, row[f"n_{p}"] = spearman([r[x] for r in sub], [r[y] for r in sub])
            out.append(row)
    return out


def paired_static_dynamic(recs, fit="all"):
    """Scenes with both static and dynamic depth AbsRel under one scale fit ("all" | "static", see FITS)
    -> summary dict (Wilcoxon signed-rank on the gaps)."""
    st_k, dy_k, gap_k = FITS[fit]
    pairs = [r for r in recs if finite(r.get(st_k)) and finite(r.get(dy_k))]
    gaps = np.array([r[gap_k] for r in pairs], float)
    out = {"fit": fit, "n": len(pairs), "mean_static": nanmean(r[st_k] for r in pairs),
           "median_static": nanmedian(r[st_k] for r in pairs),
           "mean_dynamic": nanmean(r[dy_k] for r in pairs),
           "median_dynamic": nanmedian(r[dy_k] for r in pairs),
           "mean_gap": float(gaps.mean()) if gaps.size else float("nan"),
           "median_gap": float(np.median(gaps)) if gaps.size else float("nan"),
           "n_dynamic_worse": int((gaps > 0).sum()), "wilcoxon_p": float("nan")}
    if gaps.size and np.any(gaps != 0):
        from scipy.stats import wilcoxon          # lazy
        try:
            out["wilcoxon_p"] = float(wilcoxon(gaps).pvalue)
        except ValueError:
            pass
    out["rho_gap_dyn_frac"], out["p_gap_dyn_frac"], out["n_gap_dyn_frac"] = spearman(
        [r["dyn_frac"] for r in pairs], [r[gap_k] for r in pairs])
    return out


def bin_of(v, thresholds):
    """small: v < t0, moderate: t0 <= v < t1, large: v >= t1; None for NaN."""
    if not finite(v):
        return None
    return BIN_NAMES[int(np.searchsorted(thresholds, v, side="right"))]


def bin_metric_order(metrics):
    """Relative ATE before raw ATE (ate_rel, ATE, ..., stage1_ate_rel, stage1_ATE); other order kept."""
    rel = {v for k, v in REL_BEFORE_RAW.items() if k in metrics}
    out = []
    for m in metrics:
        if m in rel:
            continue                                   # placed just before its raw metric
        if m in REL_BEFORE_RAW and REL_BEFORE_RAW[m] in metrics:
            out.append(REL_BEFORE_RAW[m])
        out.append(m)
    return out


def _n_with(sub, keys):
    """Scenes with at least one finite value among keys."""
    return sum(any(finite(r.get(k)) for k in keys) for r in sub)


def bin_table(recs, var, thresholds, metrics):
    """-> rows {bin, range, n, n_train, n_heldout, n_pose, n_staticfit, n_metric, scenes, <metric>: mean},
    one per bin (always 3 rows). n_pose / n_staticfit: scenes with a pose / static-pixel-fit value among
    `metrics` (pose-degenerate scenes and depth-scale outliers have none); n_metric: {metric: n}."""
    lo = (0.0,) + tuple(thresholds)
    hi = tuple(thresholds) + (1.0,)
    out = []
    for i, b in enumerate(BIN_NAMES):
        sub = [r for r in recs if bin_of(r.get(var), thresholds) == b]
        row = {"bin": b, "range": f"[{lo[i]:g}, {hi[i]:g}{']' if i == 2 else ')'}", "n": len(sub),
               "n_train": sum(r["partition"] == "train" for r in sub),
               "n_heldout": sum(r["partition"] == "heldout" for r in sub),
               "n_pose": _n_with(sub, [m for m in metrics if m in POSE_KEYS]),
               "n_staticfit": _n_with(sub, [m for m in metrics if m in STATICFIT_KEYS]),
               "n_metric": {m: sum(finite(r.get(m)) for r in sub) for m in metrics},
               "scenes": [r["scene"] for r in sub]}
        row.update({m: nanmean(r.get(m) for r in sub) for m in metrics})
        out.append(row)
    return out


def tum_group_table(recs, metrics):
    """-> rows {group, n, scenes, <metric>: mean} for walking / sitting / static / moving and the 2x2 cells."""
    groups = [("walking", lambda r: r["human_motion"] == "walking"),
              ("sitting", lambda r: r["human_motion"] == "sitting"),
              ("static camera", lambda r: r["camera"] == "static"),
              ("moving camera", lambda r: r["camera"] == "moving")]
    for hm in ("walking", "sitting"):
        for cam in ("static", "moving"):
            groups.append((f"{hm} / {cam}", lambda r, hm=hm, cam=cam: r["human_motion"] == hm and r["camera"] == cam))
    out = []
    for name, sel in groups:
        sub = [r for r in recs if sel(r)]
        row = {"group": name, "n": len(sub), "scenes": [r["scene"] for r in sub]}
        row.update({m: nanmean(r.get(m) for r in sub) for m in metrics})
        out.append(row)
    return out


def tum_differences(recs, metric):
    """walking - sitting (all, and matched by camera motion), moving - static camera."""
    def mean(sel):
        return nanmean(r.get(metric) for r in recs if sel(r))
    walk_all = mean(lambda r: r["human_motion"] == "walking") - mean(lambda r: r["human_motion"] == "sitting")
    matched = [mean(lambda r, c=c: r["human_motion"] == "walking" and r["camera"] == c) -
               mean(lambda r, c=c: r["human_motion"] == "sitting" and r["camera"] == c) for c in ("static", "moving")]
    matched = [d for d in matched if finite(d)]
    cam = mean(lambda r: r["camera"] == "moving") - mean(lambda r: r["camera"] == "static")
    return {"walk_minus_sit": walk_all, "walk_minus_sit_matched": float(np.mean(matched)) if matched else float("nan"),
            "n_matched_cells": len(matched), "moving_minus_static": cam}


def trend_agreement(sintel_rho, tum_diff):
    """Sintel: more dynamic content <-> higher metric (rho > 0). TUM: walking - sitting > 0. Same sign?"""
    if not (finite(sintel_rho) and finite(tum_diff)) or sintel_rho == 0 or tum_diff == 0:
        return "n/a"
    return "agrees" if (sintel_rho > 0) == (tum_diff > 0) else "disagrees"


def tum_vs_sintel(sintel_recs, sintel_bins, tum_recs, metrics):
    out = []
    for m in metrics:
        rho, _, n = spearman([r.get("dyn_frac") for r in sintel_recs], [r.get(m) for r in sintel_recs])
        bins = {b["bin"]: b.get(m, float("nan")) for b in sintel_bins} if sintel_bins else {}
        d = tum_differences(tum_recs, m) if tum_recs else {}
        tum_d = d.get("walk_minus_sit_matched", float("nan"))
        if not finite(tum_d):
            tum_d = d.get("walk_minus_sit", float("nan"))
        out.append({"metric": m, "sintel_rho_dyn_frac": rho, "sintel_n": n,
                    "sintel_large_minus_small": bins.get("large", float("nan")) - bins.get("small", float("nan")),
                    **{k: d.get(k, float("nan")) for k in ("walk_minus_sit", "walk_minus_sit_matched",
                                                            "moving_minus_static")},
                    "agreement": trend_agreement(rho, tum_d)})
    return out


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _points(ax, recs, x, y):
    for p in PARTITIONS:
        sub = [r for r in recs if r["partition"] == p and finite(r.get(x)) and finite(r.get(y))]
        if sub:
            ax.scatter([r[x] for r in sub], [r[y] for r in sub], s=SIZES[p], c=COLORS[p], marker=MARKERS[p],
                       edgecolors="white", linewidths=1.5, label=p, zorder=3)


def _legend(fig, axes):
    handles, labels = {}, {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    if handles:
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper right", frameon=False)


def plot_scatter(recs, xs, ys, model, path):
    plt = _plt()
    fig, axes = plt.subplots(len(xs), len(ys), figsize=(2.7 * len(ys), 2.6 * len(xs)), squeeze=False)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            ax = axes[i, j]
            _points(ax, recs, x, y)
            rho, _, n = spearman([r.get(x) for r in recs], [r.get(y) for r in recs])
            ax.set_title(f"ρ = {rho:.2f} (n = {n})" if finite(rho) else f"ρ n/a (n = {n})", fontsize=8, color=INK2)
            ax.set_xlabel(MOTION_LABELS.get(x, x), fontsize=8)     # each row has its own x variable
            ax.set_ylabel(y, fontsize=8)
    fig.suptitle(f"{model}: Sintel motion vs metrics (Spearman ρ, all scenes)", x=0.01, ha="left")
    _legend(fig, axes)
    fig.tight_layout(rect=(0, 0, 0.93, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_static_dynamic(recs, model, path, fits=("all", "static")):
    """One row per depth scale fit: paired static / dynamic AbsRel per scene, and the gap vs dyn_frac.
    Each column shares its y range across rows so the fits can be compared directly."""
    plt = _plt()
    fig, axes = plt.subplots(len(fits), 2, figsize=(8, 3.2 * len(fits)), squeeze=False, sharey="col")
    for (a, b), fit in zip(axes, fits):
        st_k, dy_k, gap_k = FITS[fit]
        pairs = [r for r in recs if finite(r.get(st_k)) and finite(r.get(dy_k))]
        for r in pairs:
            c = COLORS[r["partition"]]
            a.plot([0, 1], [r[st_k], r[dy_k]], color=c, lw=2, alpha=0.8,
                   marker=MARKERS[r["partition"]], ms=6, mec="white", label=r["partition"])
        a.set_xticks([0, 1], ["static pixels", "dynamic pixels"])
        a.set_xlim(-0.3, 1.3)
        a.set_ylabel(f"depth AbsRel\n({FIT_LABELS[fit]})")
        a.set_title(f"paired per scene, {FIT_LABELS[fit]}", fontsize=9, color=INK2)
        _points(b, pairs, "dyn_frac", gap_k)
        b.axhline(0, color=INK2, lw=1)
        rho, _, n = spearman([r["dyn_frac"] for r in pairs], [r[gap_k] for r in pairs])
        b.set_title(f"gap vs dynamic fraction: ρ = {rho:.2f} (n = {n})" if finite(rho) else f"ρ n/a (n = {n})",
                    fontsize=9, color=INK2)
        b.set_xlabel("dynamic fraction")
        b.set_ylabel("AbsRel dynamic − static")
    fig.suptitle(f"{model}: static vs dynamic depth (Sintel)", x=0.01, ha="left")
    _legend(fig, axes)
    fig.tight_layout(rect=(0, 0, 0.88, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bins(table, var, metrics, model, path):
    plt = _plt()
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 2.8), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        vals = [row.get(m, float("nan")) for row in table]
        xs = np.arange(len(table))
        ax.bar(xs, [v if finite(v) else 0 for v in vals], width=0.6, color=COLORS["train"], edgecolor="white",
               linewidth=2)
        ax.set_xticks(xs, [f"{row['bin']}\nn={row.get('n_metric', {}).get(m, row['n'])}" for row in table])
        ax.set_title(m, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{model}: mean metric per {MOTION_LABELS.get(var, var)} bin (Sintel; n = scenes with "
                 "the metric)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tum(recs, metrics, model, path):
    plt = _plt()
    cells = [("walking", "static"), ("walking", "moving"), ("sitting", "static"), ("sitting", "moving")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.8 * len(metrics), 3.0), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        for i, (hm, cam) in enumerate(cells):
            sub = [r for r in recs if r["human_motion"] == hm and r["camera"] == cam and finite(r.get(m))]
            for p in PARTITIONS:
                ps = [r for r in sub if r["partition"] == p]
                if ps:
                    ax.scatter([i] * len(ps), [r[m] for r in ps], s=SIZES[p], c=COLORS[p], marker=MARKERS[p],
                               edgecolors="white", linewidths=1.5, label=p, zorder=3)
        ax.set_xticks(range(4), [f"{hm}\n{cam}" for hm, cam in cells], fontsize=8)
        ax.set_title(m, fontsize=9)
    fig.suptitle(f"{model}: TUM by human motion / camera motion", x=0.01, ha="left")
    _legend(fig, axes)
    fig.tight_layout(rect=(0, 0, 0.9, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown
def f(v, nd=3):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{nd}f}" if math.isfinite(v) else "–"
    return str(v)


def fp(p):
    """p-value with 2 significant digits."""
    return f"{p:.2g}" if finite(p) else "–"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(f(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def model_markdown(res, args):
    m = res["model"]
    out = [f"## {m}", ""]
    out += [f"- {n}" for n in res["notes"]] + ([""] if res["notes"] else [])
    srecs = res["sintel"]
    degen = [r for r in srecs + res["tum"] if r.get("pose_degenerate")]
    if degen:
        out += ["### Pose-degenerate sequences (excluded from all pose statistics)", "",
                "GT camera path too short (or too little rotation) for the Sim(3) alignment of camera centres: "
                "raw values shown for reference only. Their depth and mask results are still used.", "",
                md_table(["dataset", "scene", "partition", "GT path length", "GT rotation (deg)", "ATE (raw)",
                          "AUC@30 (raw)"],
                         [[r["dataset"], r["scene"], r["partition"], r.get("gt_path_length", float("nan")),
                           r.get("gt_rot_total_deg", float("nan")), r["pose_raw"]["ATE"], r["pose_raw"]["AUC@30"]]
                          for r in degen]), ""]
    outl = [r for r in srecs if r.get("scale_outlier")]
    if outl:
        lo, hi = args.scale_ratio_range
        out += [f"### Depth scale outliers (excluded from all static-pixel-scale statistics)", "",
                f"depth_scale_ratio (static-pixel / all-pixel median scale) outside [{lo:g}, {hi:g}]: the "
                "static-pixel fit is unreliable, so `depth_staticfit_*` is left out of the paired table, the gap "
                "correlation, correlations and bin means (raw values for reference only). All-pixel-fit depth, "
                "pose and mask results still count.", "",
                md_table(["scene", "partition", "depth_scale_ratio", "staticfit AbsRel (raw)",
                          "staticfit static (raw)", "staticfit dynamic (raw)"],
                         [[r["scene"], r["partition"], r["depth_scale_ratio"],
                           r["staticfit_raw"]["depth_staticfit_AbsRel"],
                           r["staticfit_raw"]["depth_staticfit_static_AbsRel"],
                           r["staticfit_raw"]["depth_staticfit_dynamic_AbsRel"]] for r in outl]), ""]
    if srecs:
        corr = res["corr"]
        if corr:
            out += ["### Sintel: Spearman correlations", "",
                    f"ρ over all scenes, and per partition (train / heldout). n = scenes with both values.", "",
                    md_table(["motion", "metric", "ρ", "p", "n", "ρ train", "n", "ρ heldout", "n"],
                             [[c["x"], c["y"], c["rho"], fp(c["p"]), c["n"], c["rho_train"], c["n_train"],
                               c["rho_heldout"], c["n_heldout"]] for c in corr]), ""]
        pds = [pd for pd in (res["paired"], res["paired_staticfit"]) if pd and pd["n"]]
        if pds:
            out += ["### Sintel: static vs dynamic depth AbsRel (paired)", "",
                    "Two median scale fits: all scored pixels (the standard metric) and GT-static pixels only. "
                    "Static-pixel error that drops under the static-pixel fit was a scale effect of the moving "
                    "object; what remains is geometry error. The static-pixel row leaves out depth-scale "
                    "outliers, so its n can be smaller.", "",
                    md_table(["scale fit", "n scenes", "mean static", "median static", "mean dynamic",
                              "median dynamic", "mean gap", "median gap", "dynamic worse", "Wilcoxon p",
                              "ρ(gap, dyn_frac)", "p"],
                             [[FIT_LABELS[pd["fit"]], pd["n"], pd["mean_static"], pd["median_static"],
                               pd["mean_dynamic"], pd["median_dynamic"], pd["mean_gap"], pd["median_gap"],
                               f"{pd['n_dynamic_worse']}/{pd['n']}", fp(pd["wilcoxon_p"]),
                               pd["rho_gap_dyn_frac"], fp(pd["p_gap_dyn_frac"])] for pd in pds]), ""]
        for var, table in res["bins"].items():
            mets = res["bin_metrics"]
            extra = [(h, k) for h, k, keys in (("n pose", "n_pose", POSE_KEYS),
                                               ("n static-px", "n_staticfit", STATICFIT_KEYS))
                     if any(m in keys for m in mets)]
            out += [f"### Sintel: bins by {var} (thresholds {', '.join(f'{t:g}' for t in args.bin_thresholds)})", "",
                    "`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes "
                    "with static-pixel-fit depth (depth-scale outliers have none).", "",
                     md_table(["bin", "range", "n", "train / heldout"] + [h for h, _ in extra] + mets + ["scenes"],
                              [[b["bin"], b["range"], b["n"], f"{b['n_train']} / {b['n_heldout']}"] +
                               [b[k] for _, k in extra] + [b[k] for k in mets] + [", ".join(b["scenes"])]
                               for b in table]), ""]
        top = sorted((r for r in srecs if finite(r.get("comoving_frac"))), key=lambda r: -r["comoving_frac"])[:5]
        if top and top[0]["comoving_frac"] > 0:
            cols = [k for k in ("ATE", "depth_AbsRel", "depth_dynamic_AbsRel", "mask_miss_rate") if has_values(top, k)]
            out += ["### Sintel: scenes with the most co-moving content", "",
                    md_table(["scene", "partition", "comoving_frac", "comoving / dynamic"] + cols,
                             [[r["scene"], r["partition"], r["comoving_frac"], r["comoving_of_dyn"]] +
                              [r[k] for k in cols] for r in top]), ""]
    trecs = res["tum"]
    if trecs:
        mets = [k for k in TUM_METRICS if has_values(trecs, k)]
        out += ["### TUM: human motion and camera motion groups", "",
                md_table(["group", "n"] + mets + ["scenes"],
                         [[g["group"], g["n"]] + [g[k] for k in mets] + [", ".join(g["scenes"])]
                          for g in res["tum_groups"]]), ""]
    if res["trend"]:
        out += ["### TUM vs the Sintel trend", "",
                "Sintel trend = Spearman ρ(dyn_frac, metric); TUM = walking − sitting (more vs less human "
                "motion), matched within camera-motion groups where both exist. `agrees` = same sign. "
                "TUM has only a handful of sequences: read this as a direction check, not a test.", "",
                md_table(["metric", "Sintel ρ", "n", "Sintel large − small", "TUM walk − sit",
                          "TUM walk − sit (matched)", "TUM moving − static cam", "agreement"],
                         [[t["metric"], t["sintel_rho_dyn_frac"], t["sintel_n"], t["sintel_large_minus_small"],
                           t["walk_minus_sit"], t["walk_minus_sit_matched"], t["moving_minus_static"],
                           t["agreement"]] for t in res["trend"]]), ""]
    if srecs:
        cols = [k for k in ("dyn_frac", "largest_comp_frac", "comoving_frac", "gt_path_length", "ATE", "ate_rel",
                            "RPE_trans", "RPE_rot_deg", "stage1_ATE", "depth_AbsRel", "depth_static_AbsRel",
                            "depth_dynamic_AbsRel", "depth_staticfit_static_AbsRel",
                            "depth_staticfit_dynamic_AbsRel", "depth_scale_ratio", "mask_iou", "mask_miss_rate")
                if has_values(srecs, k)]
        out += ["### Sintel: per scene", "",
                "Pose columns are blank (–) for pose-degenerate scenes; `depth_staticfit_*` = static-pixel scale fit, "
                "`depth_scale_ratio` = static-pixel / all-pixel median scale; `depth_staticfit_*` is blank for "
                "depth-scale outliers.", "",
                md_table(["scene", "partition", "pose degenerate", "scale outlier"] + cols,
                         [[r["scene"], r["partition"], "yes" if r.get("pose_degenerate") else "",
                           "yes" if r.get("scale_outlier") else ""] + [r[k] for k in cols] for r in srecs]), ""]
    if trecs:
        mets = [k for k in TUM_METRICS if has_values(trecs, k)]
        if has_values(trecs, "gt_path_length"):
            mets = ["gt_path_length"] + mets
        out += ["### TUM: per sequence", "",
                md_table(["scene", "partition", "human motion", "camera", "pose degenerate"] + mets,
                         [[r["scene"], r["partition"], r["human_motion"], r["camera"],
                           "yes" if r.get("pose_degenerate") else ""] + [r[k] for k in mets] for r in trecs]), ""]
    if res["figures"]:
        out += ["Figures: " + ", ".join(f"`{os.path.relpath(p, args.cache_root)}`" for p in res["figures"]), ""]
    return out


def overview_rows(results):
    rows = []
    for res in results:
        s, t = res["sintel"], res["tum"]
        rho_ate = spearman([r.get("dyn_frac") for r in s], [r.get("ATE") for r in s])[0] if s else float("nan")
        rho_d = spearman([r.get("dyn_frac") for r in s], [r.get("depth_AbsRel") for r in s])[0] if s else float("nan")
        pd = res["paired"] or {}
        pds = res["paired_staticfit"] or {}
        n_deg = sum(bool(r.get("pose_degenerate")) for r in s + t)
        n_out = sum(bool(r.get("scale_outlier")) for r in s)
        rows.append([res["model"], len(s), n_deg, n_out, nanmean(r.get("ATE") for r in s),
                     nanmean(r.get("stage1_ATE") for r in s), nanmean(r.get("depth_AbsRel") for r in s),
                     pd.get("median_gap", float("nan")), pds.get("median_gap", float("nan")),
                     pd.get("mean_gap", float("nan")), pds.get("mean_gap", float("nan")),
                     nanmean(r.get("mask_iou") for r in s), rho_ate, rho_d, len(t),
                     nanmean(r.get("ATE") for r in t), nanmean(r.get("depth_AbsRel") for r in t)])
    return rows


def render_markdown(results, skipped, global_notes, args):
    out = ["# Motion analysis (Week 2)", "",
           f"Condition: `{args.condition}`. Bins by {', '.join(args.bin_by)} with thresholds "
           f"{', '.join(f'{t:g}' for t in args.bin_thresholds)} (small / moderate / large). "
           "Partitions from `data.splits`; heldout scenes are reported, never used for tuning.", ""]
    out += [f"- {n}" for n in global_notes]
    out += [f"- **{m}: skipped** ({why})" for m, why in skipped]
    if global_notes or skipped:
        out += [""]
    if results:
        out += ["## Overview", "",
                "Pose columns (ATE, ρ with ATE) leave out pose-degenerate sequences (counted in `pose degenerate`, "
                "Sintel + TUM). dyn − static AbsRel: paired gap under the all-pixel and the static-pixel "
                "scale fit, median first (robust to single scenes), then mean; the static-pixel fit leaves out "
                "depth-scale outliers (counted in `scale outliers`).", "",
                md_table(["model", "Sintel n", "pose degenerate", "scale outliers", "ATE", "stage1 ATE",
                          "depth AbsRel", "dyn − static median (all-px)", "dyn − static median (static-px)",
                          "dyn − static mean (all-px)", "dyn − static mean (static-px)", "mask IoU",
                          "ρ(dyn_frac, ATE)", "ρ(dyn_frac, AbsRel)", "TUM n", "TUM ATE", "TUM AbsRel"],
                         overview_rows(results)), ""]
    for res in results:
        out += model_markdown(res, args)
    return "\n".join(out).rstrip() + "\n"


# ----------------------------------------------------------------------------- driver
def analyse_model(model, results_dir, stats, args, fig_dir):
    """-> result dict, or None (+ reason) when no CSV for the model exists."""
    notes = []
    dyn_s, p_s = load_dynamic(results_dir, "sintel", model, args.condition, notes)
    dyn_t, p_t = load_dynamic(results_dir, "tum", model, args.condition, notes)
    mask_path, others = find_mask_csv(results_dir, model, args.mask_csv.get(model))
    masks = load_masks(mask_path, args.condition, notes) if mask_path else None
    if dyn_s is None and dyn_t is None and masks is None:
        return None, f"no dynamic_sintel_{model}.csv, dynamic_tum_{model}.csv or masks_sintel_{model}*.csv"
    if dyn_s is None:
        notes.append(f"no {os.path.basename(p_s)}: no Sintel pose / depth")
    if dyn_t is None:
        notes.append(f"no {os.path.basename(p_t)}: no TUM analysis")
    if mask_path:
        notes.append(f"mask metrics from `{os.path.basename(mask_path)}`" +
                     (f" (also available: {', '.join(others)}; choose with --mask_csv)" if others else ""))
    elif args.mask_csv.get(model):
        notes.append(f"--mask_csv {args.mask_csv[model]} not found: no mask metrics")
    else:
        notes.append(f"no masks_sintel_{model}*.csv: no mask IoU / miss rate")

    srecs = sintel_records(dyn_s, masks, stats, args)
    trecs = tum_records(dyn_t, args)
    if stats is not None:
        missing = [r["scene"] for r in srecs if r["scene"] not in stats]
        if missing:
            notes.append(f"no motion stats for {', '.join(missing)} (rerun data.sintel_masks)")
    for r in srecs + trecs:
        if r["status"] and r["status"] != "ok":
            notes.append(f"{r['dataset']}/{r['scene']}: eval status `{r['status']}`")

    res = {"model": model, "notes": notes, "sintel": srecs, "tum": trecs, "corr": [], "paired": None,
           "paired_staticfit": None,
           "bins": {}, "bin_metrics": [], "tum_groups": [], "trend": [], "figures": []}
    outl = [r["scene"] for r in srecs if r.get("scale_outlier")]
    if outl:
        lo, hi = args.scale_ratio_range
        notes.append(f"{len(outl)} depth-scale outlier(s) (depth_scale_ratio outside [{lo:g}, {hi:g}]) left out of "
                     f"static-pixel-scale statistics: {', '.join(outl)}")
    skip_vars = set()
    if has_values(srecs, "comoving_frac"):
        n_cm = sum(finite(r.get("comoving_frac")) and r["comoving_frac"] > args.comoving_min_frac for r in srecs)
        if n_cm < args.comoving_min_scenes:
            skip_vars.add("comoving_frac")
            notes.append(f"only {n_cm} scene(s) with comoving_frac > {args.comoving_min_frac:g} (< "
                         f"{args.comoving_min_scenes}): no comoving_frac correlations or bins")
    xs = [x for x in MOTION_VARS if has_values(srecs, x) and x not in skip_vars]
    ys = metrics_present(srecs)
    if srecs and xs and ys:
        res["corr"] = correlation_table(srecs, xs, ys)
    res["paired"] = paired_static_dynamic(srecs, "all") if srecs else None
    res["paired_staticfit"] = paired_static_dynamic(srecs, "static") if srecs else None
    res["bin_metrics"] = bin_metric_order(ys) + [k for k in ("depth_static_AbsRel", "depth_dynamic_AbsRel",
                                           "depth_staticfit_static_AbsRel", "depth_staticfit_dynamic_AbsRel")
                               if has_values(srecs, k)]
    n_deg = [r["scene"] for r in srecs + trecs if r.get("pose_degenerate")]
    if n_deg:
        notes.append(f"{len(n_deg)} pose-degenerate sequence(s) left out of pose statistics: {', '.join(n_deg)}")
    for var in args.bin_by:
        if var in skip_vars:
            continue
        if has_values(srecs, var):
            res["bins"][var] = bin_table(srecs, var, args.bin_thresholds, res["bin_metrics"])
        elif srecs:
            notes.append(f"no {var} values: no bins by {var}")
    if trecs:
        res["tum_groups"] = tum_group_table(trecs, [k for k in TUM_METRICS if has_values(trecs, k)])
    if trecs and srecs:
        mets = [k for k in TUM_METRICS if has_values(trecs, k) and has_values(srecs, k)]
        res["trend"] = tum_vs_sintel(srecs, res["bins"].get("dyn_frac"), trecs, mets)

    if not args.no_figures:
        os.makedirs(fig_dir, exist_ok=True)

        def save(name, fn, *a, **kw):
            path = os.path.join(fig_dir, f"{model}_{name}.png")
            fn(*a, path, **kw)
            res["figures"].append(path)
        if res["corr"]:
            save("scatter", plot_scatter, srecs, xs, ys, model)
        fits = tuple(f for f, pd in (("all", res["paired"]), ("static", res["paired_staticfit"])) if pd and pd["n"])
        if fits:
            save("static_vs_dynamic", plot_static_dynamic, srecs, model, fits=fits)
        for var, table in res["bins"].items():
            mets = [k for k in res["bin_metrics"] if any(finite(b[k]) for b in table)]
            if mets:
                save(f"bins_{var}", plot_bins, table, var, mets, model)
        if trecs:
            mets = [k for k in TUM_METRICS if has_values(trecs, k)]
            if mets:
                save("tum", plot_tum, trecs, mets, model)
    return res, None


def write_scenes_csv(results, path):
    rows = [{"model": res["model"], **r} for res in results for r in res["sintel"] + res["tum"]]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def parse_mask_csv(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--mask_csv expects <model>=<file>, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with cache_root")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--condition", default="dynamic", help="cache condition to analyse (default: undegraded)")
    ap.add_argument("--bin_thresholds", nargs=2, type=float, default=list(DEFAULT_BINS), metavar=("T_SMALL", "T_LARGE"),
                    help="small < T_SMALL <= moderate < T_LARGE <= large")
    ap.add_argument("--bin_by", nargs="+", default=["dyn_frac", "largest_comp_frac"], choices=MOTION_VARS)
    ap.add_argument("--mask_csv", nargs="*", default=[], metavar="MODEL=FILE",
                    help="mask CSV per model (file name in <cache_root>/results or a path)")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--min_path_length", type=float, default=None,
                    help="recompute pose_degenerate with this GT path threshold (default: the eval CSV's flag)")
    ap.add_argument("--min_rot_deg", type=float, default=None,
                    help="recompute pose_degenerate with this total-rotation threshold (default: the CSV's)")
    ap.add_argument("--scale_ratio_range", nargs=2, type=float, default=list(DEFAULT_SCALE_RANGE),
                    metavar=("LO", "HI"),
                    help="depth_scale_ratio outside [LO, HI] -> left out of static-pixel-scale statistics")
    ap.add_argument("--comoving_min_frac", type=float, default=DEFAULT_COMOVING_MIN_FRAC,
                    help="a scene counts as having co-moving content above this comoving_frac")
    ap.add_argument("--comoving_min_scenes", type=int, default=DEFAULT_COMOVING_MIN_SCENES,
                    help="skip comoving_frac correlations / bins with fewer such scenes")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.bin_thresholds[0] < args.bin_thresholds[1]:
        raise SystemExit("--bin_thresholds must be increasing")
    if not 0 < args.scale_ratio_range[0] < args.scale_ratio_range[1]:
        raise SystemExit("--scale_ratio_range must be 0 < LO < HI")
    args.mask_csv = parse_mask_csv(args.mask_csv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    args.cache_root = cfg["cache_root"]
    results_dir = os.path.join(cfg["cache_root"], "results")
    fig_dir = os.path.join(cfg["cache_root"], "figures", "motion_analysis")

    global_notes = []
    stats, stats_path = load_motion_stats(results_dir)
    if stats is None:
        global_notes.append(f"no {os.path.basename(stats_path)} (run `python -m data.sintel_masks`): dyn_frac "
                            "from the eval CSVs, no largest-component / co-moving analysis")

    results, skipped = [], []
    for model in args.models:
        res, why = analyse_model(model, results_dir, stats, args, fig_dir)
        if res is None:
            skipped.append((model, why))
            print(f"{model}: skipped ({why})")
            continue
        results.append(res)
        print(f"{model}: {len(res['sintel'])} Sintel scenes, {len(res['tum'])} TUM sequences, "
              f"{len(res['figures'])} figures")

    os.makedirs(results_dir, exist_ok=True)
    md_path = os.path.join(results_dir, "motion_analysis.md")
    with open(md_path, "w") as fh:
        fh.write(render_markdown(results, skipped, global_notes, args))
    print(f"Wrote {md_path}")
    if results:
        csv_path = os.path.join(results_dir, "motion_analysis_scenes.csv")
        write_scenes_csv(results, csv_path)
        print(f"Wrote {csv_path}")
    return results, skipped


if __name__ == "__main__":
    main()
