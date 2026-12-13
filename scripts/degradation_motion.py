"""
Week 3 motion study under degradation: how image degradation changes motion detection and reconstruction on
the dynamic scenes, in both directions - motion MISSED under degradation (miss rate on GT-moving pixels up) and
degradation MISTAKEN FOR MOTION (FPR on GT-static pixels up) - by comparing every degraded Sintel / TUM condition
with the clean results of the same model, on the same scenes.

Usage (from repo root):
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml                 # what exists
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --run_missing   # + missing evals
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --models vggt4d easi3r \
        --conditions dynamic__haze_3 dynamic__jpeg_5 --no_regions
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --list_commands  # print, stop
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml \
        --mask_scores vggt4d=fused_rule_parallax easi3r=fused_lr       # fused scores (eval/fusion.py)
    python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --adaptive_threshold --run_missing
        # + the degradation-aware threshold t0 * g(d) (eval/adaptive_threshold.py), fixed vs adaptive side by side

Models and scores (never re-tuned):
    masks     vggt4d -> vggt4d_global, easi3r -> easi3r_global, each at its CLEAN threshold from
              <cache_root>/results/thresholds.json (scripts/tune_mask_threshold.py, static-FPR rule) and on its
              clean train-only term scale (score_scales.json). A model without a clean threshold is skipped.
              --mask_scores model=key overrides the key (any derived key, e.g. a fused one); the outputs then
              get the suffix __<model>-<key>... so the default report is not overwritten.
    geometry  vggt, vggt4d (eval/run_dynamic_eval.py): ate_rel, RPE_rot_deg, depth_AbsRel, and on Sintel
              depth_static_AbsRel / depth_dynamic_AbsRel (GT-static / GT-dynamic pixels, all-pixel median scale).
              Pose metrics skip scenes that are pose_degenerate in the clean OR the degraded row.

Inputs (written by the evals; missing ones are listed with the exact command, or run with --run_missing):
    <cache_root>/results/masks_sintel_<model>__<score>__t<t>.csv               clean, eval/run_mask_eval.py
    <cache_root>/results/<condition>/masks_sintel_<model>__<score>__t<t>.csv   degraded, same threshold
    <cache_root>/results/dynamic_<sintel|tum>_<model>.csv  and  .../<condition>/dynamic_<...>.csv
    Conditions = every degraded dynamic condition (dynamic__<type>_<severity>[__<mode>]) with a results/
    folder or a cache <cache_root>/<model>/<dataset>/<scene>__<condition>.npz of a requested model
    (or --conditions). Only the metric rows of scenes present clean AND degraded are compared (paired).

Comparisons, per model, condition, and partition (data.splits: train and heldout reported separately):
    moving scenes  every Sintel scene except --static_scenes. Pooled over the paired scenes: miss_rate, iou,
                   fpr from the summed counts, ap / auroc = mean of the per-scene values. delta = degraded -
                   clean; median_scene_delta = median over scenes of the per-scene change.
    static scenes  --static_scenes (default mountain_1 sleeping_1 sleeping_2: no GT motion), each on its own
                   and pooled: fpr and flagged (fraction of valid pixels flagged) = the cleanest "degradation
                   mistaken for motion" test, since nothing there moves.
    regions        conditions in frame / patch mode (degrade_mask.npz next to the degraded frames, mask_vggt):
                   read from the caches (clean and degraded score, GT masks) at the same clean threshold.
                   Inside vs outside the degraded region: fpr / miss_rate clean and degraded, new_fp_rate
                   (GT-static pixels flagged only when degraded), new_miss_rate (GT-moving pixels found clean,
                   lost degraded); iou_newfp_region = IoU of the new false positives with the region mask and
                   newfp_inside_frac = share of the new false positives inside it. Frame mode: region = the
                   degraded frame, outside = the other frames.
    geometry       mean clean / degraded / delta and median per-scene delta per metric and dataset.
    haze is the unseen degradation type (configs/splits.yaml unseen_degradations); its rows carry
    unseen_type=True and "(unseen)" in tables and figures.

Outputs:
    <cache_root>/results/degradation_motion.md                 the report (tables + figure list + commands)
    <cache_root>/results/degradation_motion_masks.csv          per model x condition x group (train / heldout /
                                                               static) aggregates; _masks_scenes.csv per scene
    <cache_root>/results/degradation_motion_geometry.csv       per model x dataset x condition x partition;
                                                               _geometry_scenes.csv per scene
    <cache_root>/results/degradation_motion_regions.csv        frame / patch conditions (if any), per model x
                                                               condition x partition x region; _regions_scenes.csv
    <cache_root>/figures/degradation_motion/
        <model>_<metric>_severity.png    metric vs severity (0 = clean), one line per type, panels train /
                                         heldout (static: static scenes); whole-sequence ("all") mode only
        <model>_<metric>_heatmap.png     type x severity heatmap of delta (degraded - clean), same panels
        geometry: <model>_<dataset>_<metric>_{severity,heatmap}.png

--adaptive_threshold (eval/adaptive_threshold.py; needs results/thresholds_adaptive.json for the model's key):
    every mask model is also evaluated at its adaptive threshold t0 * g(degradation) (run_mask_eval
    --adaptive_threshold: masks_sintel_<model>__<key>__t<t0>__adaptive.csv, clean and per condition), and the
    report gets a "Fixed vs adaptive threshold" section per model: miss rate, FPR, IoU at the fixed and at the
    adaptive threshold, per type / severity and pooled over the seen types per severity ("all seen"), for the
    train and heldout partitions and the static scenes, with the unseen type (haze) in its own table.
    recovered = (miss fixed - miss adaptive) / (miss fixed - clean miss fixed): the share of the degradation-
    caused misses the adaptive threshold gets back. Only scenes present in all four CSVs (clean / degraded x
    fixed / adaptive) are compared. Outputs get the suffix __adaptive (the default report is not overwritten):
    degradation_motion[...]__adaptive_fixed_vs_adaptive.csv (aggregates; _fixed_vs_adaptive_scenes.csv per
    scene) and figures <model>_fixed_vs_adaptive_<metric>.png (pooled seen / unseen types vs severity).
Deterministic (no sampling). Matplotlib and the cache readers are imported lazily.
"""
import argparse
import math
import os
import types

import numpy as np
import yaml

from data.degraded import CLEAN_CONDITION, MASK_FILE, condition_dir, results_dir, split_sequence_name
from data.splits import is_unseen_degradation, partition
from eval.mask import COUNTS, metrics_from_counts
from eval.run_mask_eval import clean_threshold, csv_name, load_thresholds, write_csv
from scripts.motion_analysis import GRID, INK, INK2, md_table, parse_bool, read_csv, to_float

MODELS = ("vggt", "vggt4d", "easi3r")
MASK_SCORES = {"vggt4d": "vggt4d_global", "easi3r": "easi3r_global"}      # best clean score per mask model
GEOMETRY_MODELS = ("vggt", "vggt4d")
GEOMETRY_DATASETS = ("sintel", "tum")
STATIC_SCENES = ("mountain_1", "sleeping_1", "sleeping_2")             # Sintel scenes without GT motion
STATIC_MAX_DYN_FRAC = 0.01            # a listed static scene above this clean GT-dynamic fraction is flagged
PARTITIONS = ("train", "heldout")
MASK_METRICS = ("miss_rate", "iou", "fpr", "ap", "auroc")
STATIC_METRICS = ("fpr", "flagged")
POSE_METRICS = ("ate_rel", "RPE_rot_deg")
DEPTH_METRICS = ("depth_AbsRel", "depth_static_AbsRel", "depth_dynamic_AbsRel")
SINTEL_ONLY = ("depth_static_AbsRel", "depth_dynamic_AbsRel")
GEOMETRY_METRICS = POSE_METRICS + DEPTH_METRICS
HIGHER_IS_WORSE = {"miss_rate": True, "iou": False, "fpr": True, "ap": False, "auroc": False, "flagged": True,
                   "ate_rel": True, "RPE_rot_deg": True, "depth_AbsRel": True, "depth_static_AbsRel": True,
                   "depth_dynamic_AbsRel": True}
REGIONS = ("inside", "outside")
REGION_COUNTS = ("n_static", "n_dyn", "fp_clean", "fp_deg", "new_fp", "fn_clean", "fn_deg", "new_fn")
# fixed type -> categorical slot (dataviz reference palette, light mode), so a type keeps its colour everywhere
TYPE_COLORS = {"motion_blur": "#257de0", "defocus_blur": "#f47230", "low_light": "#00b894", "haze": "#6a4ce2",
               "jpeg": "#ec4647", "gaussian_noise": "#f2a600", "poisson_gaussian_noise": "#ee7fac"}
DIVERGING = ("#1757ac", "#efefef", "#c92a2b")        # better <- 0 -> worse (blue / neutral grey / red)


# ----------------------------------------------------------------------------- conditions
def parse_degraded(condition):
    """'dynamic__haze_3[__patch]' -> {condition, type, severity, mode, frame, unseen}; None if not a degraded
    dynamic condition."""
    from degrade.pipeline import DEGRADATIONS, condition_mode, parse_condition, parse_mode_suffix
    try:
        base, op, sev = parse_condition(str(condition))
        mode, frame = parse_mode_suffix(condition_mode(condition))
    except ValueError:
        return None
    if base != CLEAN_CONDITION or op not in DEGRADATIONS or sev < 1:
        return None
    return {"condition": condition, "type": op, "severity": int(sev), "mode": mode, "frame": frame,
            "unseen": bool(is_unseen_degradation("synthetic", op))}


def condition_order(info):
    from degrade.pipeline import DEGRADATIONS
    return (DEGRADATIONS.index(info["type"]), info["mode"] != "all", info["mode"], info["frame"] or -1,
            info["severity"])


def discover_conditions(cache_root, models, datasets):
    """Degraded conditions with a results/<condition>/ folder or a cache of one of `models`."""
    import glob
    found = set()
    base = results_dir(cache_root)
    if os.path.isdir(base):
        found |= {d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))}
    for m in models:
        for ds in datasets:
            for f in glob.glob(os.path.join(cache_root, m, ds, "*__*.npz")):
                found.add(split_sequence_name(os.path.splitext(os.path.basename(f))[0])[1])
    infos = [i for i in map(parse_degraded, found) if i is not None]
    return sorted(infos, key=condition_order)


def type_label(t):
    return f"{t} (unseen)" if is_unseen_degradation("synthetic", t) else t


# ----------------------------------------------------------------------------- inputs / commands
def mask_csv_path(cache_root, model, score_key, thresh, condition=None, adaptive=False):
    ns = types.SimpleNamespace(dataset="sintel", model=model, score_key=score_key, dyn_thresh=thresh,
                               adaptive_threshold=adaptive)
    return os.path.join(results_dir(cache_root, condition), csv_name(ns))


def dynamic_csv_path(cache_root, model, dataset, condition=None):
    return os.path.join(results_dir(cache_root, condition), f"dynamic_{dataset}_{model}.csv")


def mask_eval_argv(paths, model, score_key, thresh, condition=None, adaptive=False):
    argv = ["--paths", paths, "--model", model, "--dataset", "sintel", "--score_key", score_key]
    if adaptive:                        # t0 from thresholds.json, g(d) from thresholds_adaptive.json
        return argv + (["--condition", condition] if condition else []) + ["--adaptive_threshold"]
    if condition:                       # the clean threshold is read from thresholds.json (threshold_source)
        return argv + ["--condition", condition]
    return argv + ["--dyn_thresh", repr(float(thresh))]


def dynamic_eval_argv(paths, model, dataset, condition=None):
    return ["--paths", paths, "--model", model, "--datasets", dataset] + (["--condition", condition] if condition else [])


def command(module, argv):
    return "python -m " + module + " " + " ".join(argv)


def has_caches(cache_root, model, dataset, condition=None):
    from data.degraded import cache_files
    return bool(cache_files(cache_root, model, dataset, condition))


def plan_inputs(cfg, args, conds, notes):
    """-> list of (csv path, module, argv) still missing, for every (model, condition) whose caches exist (or
    whose caches can't be checked here). Clean inputs first."""
    root, todo = cfg["cache_root"], []
    thresholds = load_thresholds(root)
    for model in args.models:
        if model in args.mask_scores:
            key = args.mask_scores[model]
            t = clean_threshold(thresholds, model, key)
            if t is None:
                notes.append(f"{model}: no clean {key} threshold in results/thresholds.json - masks skipped "
                             f"(run python -m scripts.tune_mask_threshold --paths {args.paths} --model {model} "
                             f"--score_key {key})")
            else:
                for ad in [False] + ([True] if adaptive_ready(root, model, key, args, notes) else []):
                    for c in [None] + [i["condition"] for i in conds]:
                        p = mask_csv_path(root, model, key, t, c, ad)
                        if not os.path.exists(p) and has_caches(root, model, "sintel", c):
                            todo.append((p, "eval.run_mask_eval", mask_eval_argv(args.paths, model, key, t, c, ad)))
        if model in GEOMETRY_MODELS:
            for ds in args.datasets:
                for c in [None] + [i["condition"] for i in conds]:
                    p = dynamic_csv_path(root, model, ds, c)
                    if not os.path.exists(p) and has_caches(root, model, ds, c):
                        todo.append((p, "eval.run_dynamic_eval", dynamic_eval_argv(args.paths, model, ds, c)))
    return todo


def adaptive_ready(root, model, key, args, notes):
    """--adaptive_threshold and a saved fit for (model, key); a note with the fit command otherwise."""
    if not getattr(args, "adaptive_threshold", False):
        return False
    from eval.adaptive_threshold import adaptive_path, get_entry
    if get_entry(root, model, key) is None:
        msg = (f"{model}: no adaptive {key} threshold in {os.path.relpath(adaptive_path(root), root)} - adaptive "
               f"skipped (python -m eval.adaptive_threshold --paths {args.paths} --model {model} --score_key {key})")
        if msg not in notes:
            notes.append(msg)
        return False
    return True


def run_missing(todo):
    """Run the missing evaluations in this process (clean first: it fits the score scale)."""
    import importlib
    failed = []
    for path, module, argv in todo:
        print(f"\n>>> {command(module, argv)}")
        try:
            importlib.import_module(module).main(argv)
        except SystemExit as e:
            if e.code not in (None, 0):
                failed.append((path, module, argv, f"exit {e.code}"))
        except Exception as e:                       # report, go on with the others
            failed.append((path, module, argv, str(e)))
    return failed


# ----------------------------------------------------------------------------- CSV rows
def nanmean(v):
    v = [x for x in v if isinstance(x, float) and math.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def nanmedian(v):
    v = [x for x in v if isinstance(x, float) and math.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def sequence_rows(path, condition):
    """{scene: row} of a run_mask_eval CSV's sequence rows of `condition` (failed sequences have no row)."""
    out = {}
    for r in read_csv(path):
        if r.get("level") == "sequence" and r.get("condition", "") == condition and r.get("scene"):
            out.setdefault(r["scene"], r)
    return out


def row_partition(dataset, scene, row):
    p = (row or {}).get("partition")
    return p if p in PARTITIONS else partition(dataset, scene)


def counts_of(row):
    return {k: int(to_float(row.get(k, 0)) or 0) for k in COUNTS}


def static_scene_set(clean, args, notes):
    """The static scenes of this run (present in the clean CSV); warns when one has real GT motion."""
    out = []
    for s in args.static_scenes:
        if s not in clean:
            notes.append(f"static scene {s} has no clean mask row")
            continue
        c = counts_of(clean[s])
        frac = c["n_gt_dyn"] / c["n_valid"] if c["n_valid"] else float("nan")
        if math.isfinite(frac) and frac > STATIC_MAX_DYN_FRAC:
            notes.append(f"static scene {s}: clean GT-dynamic fraction {frac:.3f} > {STATIC_MAX_DYN_FRAC} "
                         "(kept with the static scenes as asked)")
        out.append(s)
    return out


def pooled_mask_metrics(rows):
    c = {k: sum(counts_of(r)[k] for r in rows) for k in COUNTS}
    m = {k: float(v) for k, v in metrics_from_counts(c).items()}
    m["flagged"] = c["n_pred_dyn"] / c["n_valid"] if c["n_valid"] else float("nan")
    for k in ("ap", "auroc"):
        m[k] = nanmean([to_float(r.get(k)) for r in rows])
    return m


def scene_mask_metrics(row):
    m = pooled_mask_metrics([row])
    m.update({k: to_float(row.get(k)) for k in ("ap", "auroc")})
    return m


def compare_masks(model, info, clean, deg, static):
    """-> (aggregate rows, per-scene rows) for one model x condition."""
    paired = sorted(set(clean) & set(deg))
    scene_rows = []
    for s in paired:
        a, b = scene_mask_metrics(clean[s]), scene_mask_metrics(deg[s])
        r = {"model": model, "score_key": clean[s].get("score_key", ""), "condition": info["condition"],
             "type": info["type"], "severity": info["severity"], "mode": info["mode"], "scene": s,
             "group": "static" if s in static else row_partition("sintel", s, clean[s]),
             "partition": row_partition("sintel", s, clean[s]), "unseen_type": info["unseen"]}
        for k in MASK_METRICS + ("flagged",):
            r[f"clean_{k}"], r[f"deg_{k}"], r[f"delta_{k}"] = a[k], b[k], b[k] - a[k]
        scene_rows.append(r)
    agg = []
    for group in PARTITIONS + ("static",):
        scenes = [r["scene"] for r in scene_rows if r["group"] == group]
        if not scenes:
            continue
        a = pooled_mask_metrics([clean[s] for s in scenes])
        b = pooled_mask_metrics([deg[s] for s in scenes])
        r = {"model": model, "score_key": scene_rows[0]["score_key"], "dyn_thresh": to_float(clean[scenes[0]].get("dyn_thresh")),
             "condition": info["condition"], "type": info["type"], "severity": info["severity"],
             "mode": info["mode"], "group": group, "n_scenes": len(scenes), "unseen_type": info["unseen"]}
        for k in MASK_METRICS + ("flagged",):
            r[f"clean_{k}"], r[f"deg_{k}"], r[f"delta_{k}"] = a[k], b[k], b[k] - a[k]
            r[f"median_scene_delta_{k}"] = nanmedian([x[f"delta_{k}"] for x in scene_rows if x["group"] == group])
        agg.append(r)
    return agg, scene_rows


FVA_METRICS = ("miss_rate", "fpr", "iou", "flagged")
FVA_KEYS = ("model", "score_key", "dyn_thresh", "condition", "type", "severity", "mode", "group", "n_scenes",
            "scene", "partition", "unseen_type")


def load_mask_csvs(root, model, key, t, conds, adaptive=False):
    """-> (clean {scene: row}, {condition: {scene: row}}) of the fixed / adaptive mask CSVs, or None (no clean)."""
    p = mask_csv_path(root, model, key, t, None, adaptive)
    if not os.path.exists(p):
        return None
    deg = {}
    for info in conds:
        q = mask_csv_path(root, model, key, t, info["condition"], adaptive)
        if os.path.exists(q):
            deg[info["condition"]] = sequence_rows(q, info["condition"])
    return sequence_rows(p, CLEAN_CONDITION), deg


def merge_fva(rf, ra):
    """Fixed + adaptive compare_masks rows (same scenes, same group) -> one side-by-side row."""
    out = {k: rf[k] for k in FVA_KEYS if k in rf}
    for m in FVA_METRICS:
        for src, mode in ((rf, "fixed"), (ra, "adaptive")):
            out[f"clean_{m}_{mode}"], out[f"deg_{m}_{mode}"] = src[f"clean_{m}"], src[f"deg_{m}"]
        out[f"gain_{m}"] = out[f"deg_{m}_adaptive"] - out[f"deg_{m}_fixed"]        # adaptive - fixed, degraded
    lost = out["deg_miss_rate_fixed"] - out["clean_miss_rate_fixed"]
    out["recovered_miss_rate"] = ((out["deg_miss_rate_fixed"] - out["deg_miss_rate_adaptive"]) / lost
                                  if math.isfinite(lost) and lost > 0 else float("nan"))
    return out


def scene_group(s, row, static):
    return "static" if s in static else row_partition("sintel", s, row)


def pooled_fva(model, key, t, conds, fixed, adaptive, static):
    """Per (seen / unseen types, severity, group): fixed vs adaptive pooled over every whole-sequence condition of
    that severity (scene x condition rows; the same paired scenes as the per-condition rows)."""
    (cf, df), (ca, da) = fixed, adaptive
    out = []
    for unseen in (False, True):
        sevs = sorted({i["severity"] for i in conds if i["mode"] == "all" and i["unseen"] == unseen})
        for sev in sevs:
            cs = [i for i in conds if i["mode"] == "all" and i["unseen"] == unseen and i["severity"] == sev
                  and i["condition"] in df and i["condition"] in da]
            for group in PARTITIONS + ("static",):
                rows = {"cf": [], "df": [], "ca": [], "da": []}
                for info in cs:
                    c = info["condition"]
                    for s in sorted(set(cf) & set(df[c]) & set(ca) & set(da[c])):
                        if scene_group(s, cf[s], static) == group:
                            for name, src in (("cf", cf), ("df", df[c]), ("ca", ca), ("da", da[c])):
                                rows[name].append(src[s])
                if not rows["df"]:
                    continue
                m = {n: pooled_mask_metrics(r) for n, r in rows.items()}
                rf = {"model": model, "score_key": key, "dyn_thresh": t, "condition": "",
                      "type": "all unseen" if unseen else "all seen", "severity": sev, "mode": "all",
                      "group": group, "n_scenes": len(rows["df"]), "unseen_type": unseen}
                ra = dict(rf)
                for k in FVA_METRICS:
                    rf[f"clean_{k}"], rf[f"deg_{k}"] = m["cf"][k], m["df"][k]
                    ra[f"clean_{k}"], ra[f"deg_{k}"] = m["ca"][k], m["da"][k]
                r = merge_fva(rf, ra)
                r["n_conditions"] = len(cs)
                out.append(r)
    return out


def fixed_vs_adaptive(model, key, t, conds, fixed, adaptive, static):
    """-> (aggregate rows: pooled per severity, then per condition x group; per-scene rows)."""
    (cf, df), (ca, da) = fixed, adaptive
    agg, scenes = [], []
    for info in conds:
        c = info["condition"]
        if c not in df or c not in da:
            continue
        common = set(cf) & set(df[c]) & set(ca) & set(da[c])
        if not common:
            continue
        pick = lambda d: {s: d[s] for s in common}                 # noqa: E731
        af, sf = compare_masks(model, info, pick(cf), pick(df[c]), static)
        aa, sa = compare_masks(model, info, pick(ca), pick(da[c]), static)
        for rf, ra in zip(af, aa):
            assert rf["group"] == ra["group"]
            agg.append({**merge_fva(rf, ra), "n_conditions": 1})
        for rf, ra in zip(sf, sa):
            scenes.append(merge_fva(rf, ra))
    return pooled_fva(model, key, t, conds, fixed, adaptive, static) + agg, scenes


def fixed_vs_adaptive_for(root, model, key, conds, static_scenes, notes):
    """Load the fixed + adaptive mask CSVs of (model, key) and compare them -> (agg, scenes, static scenes)."""
    t = clean_threshold(load_thresholds(root), model, key)
    if t is None:
        notes.append(f"{model}: no clean {key} threshold - fixed vs adaptive skipped")
        return [], [], []
    fixed = load_mask_csvs(root, model, key, t, conds)
    adaptive = load_mask_csvs(root, model, key, t, conds, adaptive=True)
    if fixed is None or adaptive is None:
        notes.append(f"{model}: no clean {'fixed' if fixed is None else 'adaptive'} {key} mask CSV - fixed vs "
                     "adaptive skipped")
        return [], [], []
    static = static_scene_set(fixed[0], types.SimpleNamespace(static_scenes=static_scenes), [])
    agg, scenes = fixed_vs_adaptive(model, key, t, conds, fixed, adaptive, static)
    return agg, scenes, static


def geometry_rows(path, condition):
    out = {}
    if not os.path.exists(path):
        return None
    for r in read_csv(path):
        if r.get("scene") and r.get("condition", "") == condition and not str(r.get("status", "")).startswith("FAILED"):
            out.setdefault(r["scene"], r)
    return out


def compare_geometry(model, dataset, info, clean, deg):
    """-> (aggregate rows per partition, per-scene rows, degenerate scenes)."""
    metrics = [m for m in GEOMETRY_METRICS if dataset == "sintel" or m not in SINTEL_ONLY]
    scene_rows, degenerate = [], []
    for s in sorted(set(clean) & set(deg)):
        degen = bool(parse_bool(clean[s].get("pose_degenerate")) or parse_bool(deg[s].get("pose_degenerate")))
        if degen:
            degenerate.append(s)
        r = {"model": model, "dataset": dataset, "condition": info["condition"], "type": info["type"],
             "severity": info["severity"], "mode": info["mode"], "scene": s,
             "partition": row_partition(dataset, s, clean[s]), "unseen_type": info["unseen"], "pose_degenerate": degen}
        for m in metrics:
            a, b = to_float(clean[s].get(m)), to_float(deg[s].get(m))
            if degen and m in POSE_METRICS:
                a = b = float("nan")
            r[f"clean_{m}"], r[f"deg_{m}"], r[f"delta_{m}"] = a, b, b - a
        scene_rows.append(r)
    agg = []
    for p in PARTITIONS:
        rows = [r for r in scene_rows if r["partition"] == p]
        if not rows:
            continue
        r = {"model": model, "dataset": dataset, "condition": info["condition"], "type": info["type"],
             "severity": info["severity"], "mode": info["mode"], "group": p, "n_scenes": len(rows),
             "n_pose_degenerate": sum(x["pose_degenerate"] for x in rows), "unseen_type": info["unseen"]}
        for m in metrics:
            ok = [x for x in rows if math.isfinite(x[f"clean_{m}"]) and math.isfinite(x[f"deg_{m}"])]
            r[f"n_{m}"] = len(ok)
            r[f"clean_{m}"] = nanmean([x[f"clean_{m}"] for x in ok])
            r[f"deg_{m}"] = nanmean([x[f"deg_{m}"] for x in ok])
            r[f"delta_{m}"] = r[f"deg_{m}"] - r[f"clean_{m}"]
            r[f"median_scene_delta_{m}"] = nanmedian([x[f"delta_{m}"] for x in ok])
        agg.append(r)
    return agg, scene_rows, degenerate


# ----------------------------------------------------------------------------- regions (frame / patch modes)
def region_mask(cache_root, scene, condition, hw, names):
    """(S,H,W) bool degraded-region mask at the cache resolution (degrade_mask.npz: mask_vggt, else mask)."""
    p = os.path.join(condition_dir(cache_root, "sintel", scene, condition), MASK_FILE)
    with np.load(p, allow_pickle=False) as z:
        if "frame_names" in z.files and [str(n) for n in z["frame_names"]] != list(names):
            raise ValueError(f"{p}: frame_names differ from the cache's")
        m = z["mask_vggt"] if "mask_vggt" in z.files else z["mask"]
    m = np.asarray(m, bool)
    if m.shape[1:] != tuple(hw):
        from eval.run_realx3d_eval import vggt_like_resize      # lazy: scipy
        m = np.stack([vggt_like_resize(x.astype(np.uint8), hw) > 0 for x in m])
    return m


def binarize_score(z, score_key, prepared, thresh):
    from eval.mask_scores import load_score
    from eval.run_mask_eval import as_score
    s, binary = as_score(load_score(z, score_key, prepared), score_key)
    return s if binary else s > thresh


def region_counts(pc, pd, gt, valid, region):
    """Counts for one region (bool (S,H,W) each); pc / pd = clean / degraded predicted dynamic."""
    st, dy = valid & ~gt & region, valid & gt & region
    return {"n_static": int(st.sum()), "n_dyn": int(dy.sum()), "fp_clean": int((pc & st).sum()),
            "fp_deg": int((pd & st).sum()), "new_fp": int((pd & ~pc & st).sum()),
            "fn_clean": int((~pc & dy).sum()), "fn_deg": int((~pd & dy).sum()), "new_fn": int((pc & ~pd & dy).sum())}


def ratio(a, b):
    return a / b if b else float("nan")


def region_metrics(c):
    return {"fpr_clean": ratio(c["fp_clean"], c["n_static"]), "fpr_deg": ratio(c["fp_deg"], c["n_static"]),
            "new_fp_rate": ratio(c["new_fp"], c["n_static"]), "miss_clean": ratio(c["fn_clean"], c["n_dyn"]),
            "miss_deg": ratio(c["fn_deg"], c["n_dyn"]), "new_miss_rate": ratio(c["new_fn"], c["n_dyn"])}


def region_scene(cfg, args, model, score_key, prepared, thresh, info, deg_path):
    """One degraded cache of a frame / patch condition -> per-scene row (counts + metrics per region)."""
    from eval.run_dynamic_eval import sintel_gt_masks
    scene = split_sequence_name(os.path.splitext(os.path.basename(deg_path))[0])[0]
    clean_path = os.path.join(cfg["cache_root"], model, "sintel", scene + ".npz")
    with np.load(deg_path, allow_pickle=False) as zd, np.load(clean_path, allow_pickle=False) as zc:
        names = [str(n) for n in zd["frame_names"]]
        if [str(n) for n in zc["frame_names"]] != names:
            raise ValueError("clean and degraded caches have different frames")
        pd = binarize_score(zd, score_key, prepared, thresh)
        pc = binarize_score(zc, score_key, prepared, thresh)
        if pc.shape != pd.shape:
            raise ValueError(f"clean {pc.shape} vs degraded {pd.shape} score shapes")
        gt, valid, _ = sintel_gt_masks(cfg, zc, pd.shape[1:], args)
    reg = region_mask(cfg["cache_root"], scene, info["condition"], pd.shape[1:], names)
    if reg.shape != pd.shape:
        raise ValueError(f"region mask {reg.shape} vs score {pd.shape}")
    row = {"model": model, "score_key": score_key, "dyn_thresh": thresh, "condition": info["condition"],
           "type": info["type"], "severity": info["severity"], "mode": info["mode"], "scene": scene,
           "partition": partition("sintel", scene), "unseen_type": info["unseen"],
           "region_frac": float(reg[valid].mean()) if valid.any() else float("nan")}
    new_fp = pd & ~pc & valid & ~gt
    reg_v = reg & valid
    row["iou_newfp_region"] = ratio(int((new_fp & reg_v).sum()), int((new_fp | reg_v).sum()))
    row["newfp_inside_frac"] = ratio(int((new_fp & reg_v).sum()), int(new_fp.sum()))
    row["n_new_fp"] = int(new_fp.sum())
    for name, R in (("inside", reg), ("outside", ~reg)):
        c = region_counts(pc, pd, gt, valid, R)
        row.update({f"{name}_{k}": v for k, v in c.items()})
        row.update({f"{name}_{k}": v for k, v in region_metrics(c).items()})
    return row


def aggregate_regions(scene_rows):
    out = []
    keys = sorted({(r["model"], r["condition"]) for r in scene_rows})
    for model, cond in keys:
        rows_mc = [r for r in scene_rows if r["model"] == model and r["condition"] == cond]
        for p in PARTITIONS:
            rows = [r for r in rows_mc if r["partition"] == p]
            if not rows:
                continue
            first = rows[0]
            a = {k: first[k] for k in ("model", "score_key", "dyn_thresh", "condition", "type", "severity", "mode",
                                       "unseen_type")}
            a.update(group=p, n_scenes=len(rows))
            n_new = sum(r["n_new_fp"] for r in rows)
            inside_new = sum(r["inside_new_fp"] for r in rows)
            a["newfp_inside_frac"] = ratio(inside_new, n_new)
            a["iou_newfp_region"] = nanmean([r["iou_newfp_region"] for r in rows])
            a["region_frac"] = nanmean([r["region_frac"] for r in rows])
            for name in REGIONS:
                c = {k: sum(r[f"{name}_{k}"] for r in rows) for k in REGION_COUNTS}
                a.update({f"{name}_{k}": v for k, v in region_metrics(c).items()})
            out.append(a)
    return out


def analyse_regions(cfg, args, conds, notes):
    from data.degraded import cache_files
    from eval.mask_scores import prepare_score
    region_conds = [i for i in conds if i["mode"] != "all"]
    if not region_conds or args.no_regions:
        return [], []
    thresholds = load_thresholds(cfg["cache_root"])
    rows = []
    for model in [m for m in args.models if m in args.mask_scores]:
        key = args.mask_scores[model]
        t = clean_threshold(thresholds, model, key)
        if t is None:
            continue
        prepared = prepare_score(cfg, model, key, fit_if_missing=False, percentiles=None)
        if prepared is None:
            notes.append(f"regions: no saved {key} scale for {model} (run the clean mask eval first)")
            continue
        for info in region_conds:
            for f in cache_files(cfg["cache_root"], model, "sintel", info["condition"]):
                try:
                    rows.append(region_scene(cfg, args, model, key, prepared, t, info, f))
                except Exception as e:                # one bad scene must not stop the rest
                    notes.append(f"regions {model} {os.path.basename(f)}: {e}")
    return aggregate_regions(rows), rows


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def curve_data(agg, group, metric, extra=None):
    """{type: [(severity, value)]} with severity 0 = clean, for whole-sequence ("all") conditions."""
    rows = [r for r in agg if r["group"] == group and r["mode"] == "all"
            and all(r.get(k) == v for k, v in (extra or {}).items())]
    out = {}
    for r in sorted(rows, key=lambda r: r["severity"]):
        if not math.isfinite(r.get(f"deg_{metric}", float("nan"))):
            continue
        pts = out.setdefault(r["type"], [(0, r[f"clean_{metric}"])] if math.isfinite(r[f"clean_{metric}"]) else [])
        pts.append((r["severity"], r[f"deg_{metric}"]))
    return out


def plot_severity(agg, groups, metric, title, path, extra=None):
    data = {g: curve_data(agg, g, metric, extra) for g in groups}
    data = {g: d for g, d in data.items() if d}
    if not data:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.3), squeeze=False, sharey=True)
    for ax, (g, d) in zip(axes[0], data.items()):
        for t, pts in d.items():
            x, y = zip(*pts)
            unseen = is_unseen_degradation("synthetic", t)
            ax.plot(x, y, color=TYPE_COLORS.get(t, INK2), lw=2, ls="--" if unseen else "-", marker="o", ms=5,
                    label=type_label(t))
            ax.annotate(type_label(t), (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                        color=INK2, va="center")
        ax.set_title(f"{g} scenes", fontsize=9)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_xticks(range(0, 6))
        ax.set_xlim(-0.2, 6.2)
    axes[0][0].set_ylabel(metric)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def heat_grid(agg, group, metric, extra=None):
    rows = [r for r in agg if r["group"] == group and r["mode"] == "all"
            and all(r.get(k) == v for k, v in (extra or {}).items())]
    types_ = sorted({r["type"] for r in rows}, key=lambda t: list(TYPE_COLORS).index(t) if t in TYPE_COLORS else 99)
    sevs = sorted({r["severity"] for r in rows})
    grid = np.full((len(types_), len(sevs)), np.nan)
    for r in rows:
        grid[types_.index(r["type"]), sevs.index(r["severity"])] = r.get(f"delta_{metric}", np.nan)
    return types_, sevs, grid


def plot_heatmap(agg, groups, metric, title, path, extra=None):
    from matplotlib.colors import LinearSegmentedColormap
    data = {g: heat_grid(agg, g, metric, extra) for g in groups}
    data = {g: d for g, d in data.items() if d[0] and np.isfinite(d[2]).any()}
    if not data:
        return None
    plt = _plt()
    lim = max(float(np.nanmax(np.abs(d[2]))) for d in data.values()) or 1e-6
    colors = DIVERGING if HIGHER_IS_WORSE.get(metric, True) else DIVERGING[::-1]
    cmap = LinearSegmentedColormap.from_list("div", colors).with_extremes(bad="white")
    fig, axes = plt.subplots(1, len(data), figsize=(2.6 + 1.0 * max(len(d[1]) for d in data.values()) * len(data),
                                                     1.2 + 0.45 * max(len(d[0]) for d in data.values())),
                             squeeze=False, layout="constrained")
    im = None
    for k, (ax, (g, (types_, sevs, grid))) in enumerate(zip(axes[0], data.items())):
        im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
        ax.grid(False)
        ax.set_xticks(range(len(sevs)), [str(s) for s in sevs])
        ax.set_yticks(range(len(types_)), [type_label(t) for t in types_] if k == 0 or len(
            {tuple(d[0]) for d in data.values()}) > 1 else [])          # row labels once when panels share rows
        ax.set_xlabel("severity")
        ax.set_title(f"{g} scenes", fontsize=9)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                ax.text(j, i, "–" if not np.isfinite(v) else f"{v:+.3f}", ha="center", va="center", fontsize=7,
                        color=INK if not np.isfinite(v) or abs(v) < 0.6 * lim else "white")
    cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.9)
    cb.set_label(f"Δ {metric} (degraded − clean; red = worse)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_fva(rows, model, metric, path):
    """Pooled seen / unseen types vs severity, fixed (solid) vs adaptive (dashed), one panel per group."""
    rows = [r for r in rows if r["model"] == model and str(r["type"]).startswith("all")]
    groups = [g for g in PARTITIONS + ("static",) if any(r["group"] == g for r in rows)]
    if not groups:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.3), squeeze=False, sharey=True)
    colors = {"all seen": TYPE_COLORS["motion_blur"], "all unseen": TYPE_COLORS["haze"]}
    for ax, g in zip(axes[0], groups):
        for typ, col in colors.items():
            sub = sorted([r for r in rows if r["group"] == g and r["type"] == typ], key=lambda r: r["severity"])
            if not sub:
                continue
            for mode, ls in (("fixed", "-"), ("adaptive", "--")):
                x = [0] + [r["severity"] for r in sub]
                y = [sub[0][f"clean_{metric}_{mode}"]] + [r[f"deg_{metric}_{mode}"] for r in sub]
                ax.plot(x, y, color=col, ls=ls, lw=2, marker="o", ms=4, label=f"{typ}, {mode}")
        ax.set_title(f"{g} scenes", fontsize=9)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_xticks(range(0, 6))
    axes[0][0].set_ylabel(metric)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"{model} ({rows[0]['score_key']}) - {metric}: fixed vs adaptive threshold", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_figures(mask_agg, geom_agg, fig_dir, fva_agg=()):
    os.makedirs(fig_dir, exist_ok=True)
    paths = []
    for model in sorted({r["model"] for r in mask_agg}):
        rows = [r for r in mask_agg if r["model"] == model]
        key = rows[0]["score_key"]
        for metric in MASK_METRICS:
            title = f"{model} ({key}) - {metric}, moving scenes"
            paths.append(plot_severity(rows, PARTITIONS, metric, title,
                                       os.path.join(fig_dir, f"{model}_{metric}_severity.png")))
            paths.append(plot_heatmap(rows, PARTITIONS, metric, title,
                                      os.path.join(fig_dir, f"{model}_{metric}_heatmap.png")))
        for metric in STATIC_METRICS:
            title = f"{model} ({key}) - {metric} on the static scenes (degradation mistaken for motion)"
            paths.append(plot_severity(rows, ("static",), metric, title,
                                       os.path.join(fig_dir, f"{model}_static_{metric}_severity.png")))
            paths.append(plot_heatmap(rows, ("static",), metric, title,
                                      os.path.join(fig_dir, f"{model}_static_{metric}_heatmap.png")))
    for model, ds in sorted({(r["model"], r["dataset"]) for r in geom_agg}):
        rows = [r for r in geom_agg if r["model"] == model and r["dataset"] == ds]
        for metric in GEOMETRY_METRICS:
            if ds != "sintel" and metric in SINTEL_ONLY:
                continue
            title = f"{model} - {ds} {metric}"
            paths.append(plot_severity(rows, PARTITIONS, metric, title,
                                       os.path.join(fig_dir, f"{model}_{ds}_{metric}_severity.png")))
            paths.append(plot_heatmap(rows, PARTITIONS, metric, title,
                                      os.path.join(fig_dir, f"{model}_{ds}_{metric}_heatmap.png")))
    for model in sorted({r["model"] for r in fva_agg}):
        for metric in ("miss_rate", "fpr", "iou"):
            paths.append(plot_fva(fva_agg, model, metric, os.path.join(fig_dir, f"{model}_fixed_vs_adaptive_{metric}.png")))
    return [p for p in paths if p]


# ----------------------------------------------------------------------------- report
def fv(v, nd=3):
    if isinstance(v, bool) or isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{nd}f}" if math.isfinite(v) else "–"
    return str(v)


def vd(r, metric, nd=3):
    """'degraded (+delta)' cell."""
    d, x = r.get(f"deg_{metric}", float("nan")), r.get(f"delta_{metric}", float("nan"))
    if not math.isfinite(d):
        return "–"
    return f"{d:.{nd}f} ({x:+.{nd}f})" if math.isfinite(x) else f"{d:.{nd}f}"


def cond_cells(r):
    return [type_label(r["type"]), r["severity"], r["mode"]]


def clean_line(rows, metrics, nd=3):
    """Clean values of the rows' paired scenes; a range where conditions were paired on different scenes."""
    cells = []
    for m in metrics:
        vals = sorted({round(r.get(f"clean_{m}", float("nan")), 12) for r in rows
                       if math.isfinite(r.get(f"clean_{m}", float("nan")))})
        cells.append(f"{m} " + ("–" if not vals else fv(vals[0], nd) if len(vals) == 1
                                else f"{fv(vals[0], nd)}–{fv(vals[-1], nd)}"))
    varies = len({r["n_scenes"] for r in rows}) > 1
    return ("clean, same scenes" + (" (scene sets differ between conditions: ranges)" if varies else "")
            + ": " + ", ".join(cells))


def worst(rows, metric):
    ok = [r for r in rows if math.isfinite(r.get(f"delta_{metric}", float("nan")))]
    if not ok:
        return None
    sign = 1 if HIGHER_IS_WORSE.get(metric, True) else -1
    return max(ok, key=lambda r: sign * r[f"delta_{metric}"])


def headlines(mask_agg, geom_agg):
    out = []
    for model in sorted({r["model"] for r in mask_agg}):
        rows = [r for r in mask_agg if r["model"] == model]
        for group, metric, what in (("train", "miss_rate", "motion missed (train, moving scenes)"),
                                    ("heldout", "miss_rate", "motion missed (heldout, moving scenes)"),
                                    ("train", "fpr", "degradation mistaken for motion (train, moving scenes)"),
                                    ("static", "fpr", "degradation mistaken for motion (static scenes)")):
            w = worst([r for r in rows if r["group"] == group], metric)
            if w:
                out.append(f"- **{model}**, {what}: largest change {metric} {w[f'clean_{metric}']:.3f} -> "
                           f"{w[f'deg_{metric}']:.3f} ({w[f'delta_{metric}']:+.3f}) at `{w['condition']}`")
    for model, ds in sorted({(r["model"], r["dataset"]) for r in geom_agg}):
        rows = [r for r in geom_agg if r["model"] == model and r["dataset"] == ds and r["group"] == "train"]
        for metric in ("ate_rel", "depth_AbsRel"):
            w = worst(rows, metric)
            if w:
                out.append(f"- **{model}** {ds} train, {metric}: largest change {w[f'clean_{metric}']:.4f} -> "
                           f"{w[f'deg_{metric}']:.4f} ({w[f'delta_{metric}']:+.4f}) at `{w['condition']}`")
    return out


def mask_section(model, rows, static_scene_rows, static_scenes):
    key, t = rows[0]["score_key"], rows[0]["dyn_thresh"]
    out = [f"## Motion masks: {model} (`{key}`, clean threshold {fv(t, 4)})", ""]
    for g in PARTITIONS:
        sub = [r for r in rows if r["group"] == g]
        if not sub:
            continue
        out += [f"### {g} partition, moving scenes", "",
                "Cells: degraded value (change vs clean, same scenes). Pooled over scenes; ap / auroc = scene means.", "",
                md_table(["type", "severity", "mode", "n"] + [m for m in MASK_METRICS],
                         [cond_cells(r) + [r["n_scenes"]] + [vd(r, m) for m in MASK_METRICS] for r in sub]),
                "", clean_line(sub, MASK_METRICS), ""]
    sub = [r for r in rows if r["group"] == "static"]
    if sub:
        out += ["### Static scenes (no GT motion): degradation mistaken for motion", "",
                f"Scenes: {', '.join(static_scenes)}. fpr = GT-static pixels flagged; flagged = all valid pixels "
                "flagged. Per-scene columns: fpr degraded (change).", ""]
        per = {(r["condition"], r["scene"]): r for r in static_scene_rows}
        hdr = ["type", "severity", "mode", "pooled fpr", "pooled flagged"] + [f"{s} fpr" for s in static_scenes]
        body = []
        for r in sub:
            body.append(cond_cells(r) + [vd(r, "fpr", 4), vd(r, "flagged", 4)]
                        + [vd(per[(r["condition"], s)], "fpr", 4) if (r["condition"], s) in per else "–"
                           for s in static_scenes])
        out += [md_table(hdr, body), "", clean_line(sub, STATIC_METRICS, 4), ""]
    return out


def fa(r, m, nd=3):
    """'fixed -> adaptive' cell of the degraded values."""
    a, b = r.get(f"deg_{m}_fixed", float("nan")), r.get(f"deg_{m}_adaptive", float("nan"))
    return f"{fv(a, nd)} → {fv(b, nd)}"


def fva_table(rows, nd_fpr=4):
    hdr = ["type", "severity", "mode", "n", "miss fixed → adaptive", "recovered", "fpr fixed → adaptive",
           "iou fixed → adaptive", "flagged fixed → adaptive"]
    body = [[type_label(r["type"]) if not r["type"].startswith("all") else f"**{r['type']}**", r["severity"],
             r["mode"], r["n_scenes"], fa(r, "miss_rate"), fv(r["recovered_miss_rate"]), fa(r, "fpr", nd_fpr),
             fa(r, "iou"), fa(r, "flagged", nd_fpr)] for r in rows]
    return md_table(hdr, body)


def fva_clean_line(rows):
    cells = []
    for m, nd in (("miss_rate", 3), ("fpr", 4), ("iou", 3)):
        a = sorted({round(r[f"clean_{m}_fixed"], 12) for r in rows if math.isfinite(r[f"clean_{m}_fixed"])})
        b = sorted({round(r[f"clean_{m}_adaptive"], 12) for r in rows if math.isfinite(r[f"clean_{m}_adaptive"])})
        rng = lambda v: "–" if not v else fv(v[0], nd) if len(v) == 1 else f"{fv(v[0], nd)}–{fv(v[-1], nd)}"  # noqa
        cells.append(f"{m} {rng(a)} → {rng(b)}")
    return "clean, same scenes (fixed → adaptive): " + ", ".join(cells)


def fva_section(model, rows, describe_fit=None):
    """Fixed vs adaptive threshold tables of one model: per group, seen types (pooled first), then unseen."""
    key, t = rows[0]["score_key"], rows[0]["dyn_thresh"]
    out = [f"## Fixed vs adaptive threshold: {model} (`{key}`, t0 {fv(t, 4)})", ""]
    if describe_fit:
        out += [f"Adaptive: {describe_fit}.", ""]
    out += ["Cells: degraded value at the fixed → adaptive threshold (same scenes). recovered = share of the "
            "degradation-caused misses (degraded − clean miss, fixed) recovered by the adaptive threshold. "
            "**all seen** / **all unseen** = pooled over every whole-sequence condition of that severity.", ""]
    for g in PARTITIONS + ("static",):
        for unseen in (False, True):
            sub = [r for r in rows if r["group"] == g and bool(r["unseen_type"]) == unseen]
            if not sub:
                continue
            what = "static scenes (no GT motion)" if g == "static" else f"{g} partition, moving scenes"
            out += [f"### {what}" + (" - unseen type" if unseen else ""), "", fva_table(sub), "",
                    fva_clean_line(sub), ""]
    return out


def region_section(region_agg):
    if not region_agg:
        return []
    out = ["## Frame / patch conditions: inside vs outside the degraded region", "",
           "new fp = GT-static pixels flagged only when degraded (per GT-static pixel of the region); new miss = "
           "GT-moving pixels found on the clean frames, lost on the degraded ones. iou(new fp, region) and "
           "share inside: are the new false positives where the degradation is?", ""]
    hdr = ["model", "type", "severity", "mode", "partition", "n", "region frac", "iou(new fp, region)",
           "new fp inside share", "fpr in (clean->deg)", "fpr out (clean->deg)", "new fp in", "new fp out",
           "miss in (clean->deg)", "miss out (clean->deg)", "new miss in", "new miss out"]
    body = []
    for r in region_agg:
        body.append([r["model"]] + cond_cells(r) + [r["group"], r["n_scenes"], fv(r["region_frac"]),
                    fv(r["iou_newfp_region"]), fv(r["newfp_inside_frac"]),
                    f"{fv(r['inside_fpr_clean'], 4)}->{fv(r['inside_fpr_deg'], 4)}",
                    f"{fv(r['outside_fpr_clean'], 4)}->{fv(r['outside_fpr_deg'], 4)}",
                    fv(r["inside_new_fp_rate"], 4), fv(r["outside_new_fp_rate"], 4),
                    f"{fv(r['inside_miss_clean'])}->{fv(r['inside_miss_deg'])}",
                    f"{fv(r['outside_miss_clean'])}->{fv(r['outside_miss_deg'])}",
                    fv(r["inside_new_miss_rate"]), fv(r["outside_new_miss_rate"])])
    return out + [md_table(hdr, body), ""]


def geometry_section(model, ds, rows, degenerate):
    metrics = [m for m in GEOMETRY_METRICS if ds == "sintel" or m not in SINTEL_ONLY]
    out = [f"## Pose / depth: {model} on {ds}", ""]
    if degenerate:
        out += [f"Pose-degenerate scenes (left out of {', '.join(POSE_METRICS)}): {', '.join(sorted(degenerate))}", ""]
    for g in PARTITIONS:
        sub = [r for r in rows if r["group"] == g]
        if not sub:
            continue
        out += [f"### {g} partition", "", "Cells: degraded mean (change vs clean mean, same scenes).", "",
                md_table(["type", "severity", "mode", "n"] + metrics,
                         [cond_cells(r) + [r["n_scenes"]] + [vd(r, m, 4) for m in metrics] for r in sub]),
                "", clean_line(sub, metrics, 4), ""]
    return out


def fit_descriptions(root, args):
    """{model: description of its adaptive fit} for the report (adaptive runs only)."""
    if not args.adaptive_threshold:
        return {}
    from eval.adaptive_threshold import describe, get_entry
    out = {}
    for model, key in args.mask_scores.items():
        e = get_entry(root, model, key) if model in args.models else None
        if e:
            out[model] = describe(e) + ("" if e.get("feasible", True) else " (infeasible fit: k = 0)")
    return out


def fva_headlines(fva_agg):
    out = []
    for model in sorted({r["model"] for r in fva_agg}):
        for group in PARTITIONS:
            rows = [r for r in fva_agg if r["model"] == model and r["group"] == group and r["type"] == "all seen"
                    and math.isfinite(r["deg_miss_rate_fixed"])]
            if rows:
                w = max(rows, key=lambda r: r["deg_miss_rate_fixed"] - r["clean_miss_rate_fixed"])
                out.append(f"- **{model}** adaptive threshold ({group}, seen types, severity {w['severity']}): miss "
                           f"{w['deg_miss_rate_fixed']:.3f} → {w['deg_miss_rate_adaptive']:.3f} (clean "
                           f"{w['clean_miss_rate_fixed']:.3f}), fpr {w['deg_fpr_fixed']:.4f} → "
                           f"{w['deg_fpr_adaptive']:.4f}")
        rows = [r for r in fva_agg if r["model"] == model and r["group"] == "static" and r["type"] == "all seen"]
        if rows:
            w = max(rows, key=lambda r: r["deg_fpr_adaptive"] if math.isfinite(r["deg_fpr_adaptive"]) else -1)
            out.append(f"- **{model}** adaptive threshold, static scenes: worst pooled fpr "
                       f"{w['deg_fpr_fixed']:.4f} → {w['deg_fpr_adaptive']:.4f} at severity {w['severity']}")
    return out


def render(res, args, cfg):
    root = cfg["cache_root"]
    out = ["# Degradation and motion (Week 3)", "",
           "How each degraded condition changes motion detection (masks) and reconstruction (pose / depth) on the "
           "dynamic scenes, against the clean results of the same model on the same scenes. Two directions: "
           "**motion missed** (miss rate on GT-moving pixels up, IoU / AP down) and **degradation mistaken for "
           "motion** (FPR on GT-static pixels up; the static Sintel scenes are the cleanest test). Thresholds and "
           "score scales are the clean ones, never re-tuned. Train and heldout partitions are reported separately; "
           "`haze` is the unseen degradation type.", ""]
    out += ["Conditions: " + (", ".join(f"`{i['condition']}`" for i in res["conds"]) or "none found"), ""]
    if res["headlines"]:
        out += ["## Headlines", ""] + res["headlines"] + [""]
    for model in [m for m in args.models if m in args.mask_scores]:
        rows = [r for r in res["mask_agg"] if r["model"] == model]
        if rows:
            out += mask_section(model, rows, [r for r in res["mask_scenes"] if r["model"] == model
                                              and r["group"] == "static"], res["static"].get(model, []))
    for model in [m for m in args.models if m in args.mask_scores]:
        rows = [r for r in res.get("fva_agg", []) if r["model"] == model]
        if rows:
            out += fva_section(model, rows, res.get("fva_fit", {}).get(model))
    out += region_section(res["region_agg"])
    for model in [m for m in args.models if m in GEOMETRY_MODELS]:
        for ds in args.datasets:
            rows = [r for r in res["geom_agg"] if r["model"] == model and r["dataset"] == ds]
            if rows:
                out += geometry_section(model, ds, rows, res["degenerate"].get((model, ds), set()))
    if res["figures"]:
        out += ["## Figures", ""] + [f"- `{os.path.relpath(p, root)}`" for p in res["figures"]] + [""]
    if res["todo"]:
        out += ["## Missing inputs", "", "Run these (or rerun with `--run_missing`), then this script again:", "",
                "```bash"] + [command(m, a) for _, m, a in res["todo"]] + ["```", ""]
    if res["notes"]:
        out += ["## Notes", ""] + [f"- {n}" for n in res["notes"]] + [""]
    return "\n".join(out)


# ----------------------------------------------------------------------------- main
def analyse(cfg, args, conds, notes):
    root = cfg["cache_root"]
    thresholds = load_thresholds(root)
    res = {"mask_agg": [], "mask_scenes": [], "geom_agg": [], "geom_scenes": [], "static": {}, "degenerate": {},
           "fva_agg": [], "fva_scenes": []}
    for model in [m for m in args.models if m in args.mask_scores]:
        key = args.mask_scores[model]
        t = clean_threshold(thresholds, model, key)
        if t is None:
            continue
        p = mask_csv_path(root, model, key, t)
        if not os.path.exists(p):
            notes.append(f"{model}: no clean mask CSV {os.path.relpath(p, root)}")
            continue
        clean = sequence_rows(p, CLEAN_CONDITION)
        static = static_scene_set(clean, args, notes)
        res["static"][model] = static
        for info in conds:
            q = mask_csv_path(root, model, key, t, info["condition"])
            if not os.path.exists(q):
                continue
            agg, scenes = compare_masks(model, info, clean, sequence_rows(q, info["condition"]), static)
            res["mask_agg"] += agg
            res["mask_scenes"] += scenes
        if adaptive_ready(root, model, key, args, notes):
            agg, scenes, _ = fixed_vs_adaptive_for(root, model, key, conds, args.static_scenes, notes)
            res["fva_agg"] += agg
            res["fva_scenes"] += scenes
    for model in [m for m in args.models if m in GEOMETRY_MODELS]:
        for ds in args.datasets:
            clean = geometry_rows(dynamic_csv_path(root, model, ds), CLEAN_CONDITION)
            if clean is None:
                continue
            for info in conds:
                deg = geometry_rows(dynamic_csv_path(root, model, ds, info["condition"]), info["condition"])
                if deg is None:
                    continue
                agg, scenes, degen = compare_geometry(model, ds, info, clean, deg)
                res["geom_agg"] += agg
                res["geom_scenes"] += scenes
                res["degenerate"].setdefault((model, ds), set()).update(degen)
    return res


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml (cache_root, sintel_root, tum_root)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--datasets", nargs="+", default=list(GEOMETRY_DATASETS), choices=GEOMETRY_DATASETS,
                    help="pose / depth datasets (masks: Sintel only, the only GT motion masks)")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="degraded conditions to compare (default: every one found in results/ or the caches)")
    ap.add_argument("--static_scenes", nargs="+", default=list(STATIC_SCENES),
                    help="Sintel scenes without GT motion, reported on their own")
    ap.add_argument("--run_missing", action="store_true",
                    help="run eval/run_mask_eval.py / eval/run_dynamic_eval.py for missing CSVs whose caches exist")
    ap.add_argument("--list_commands", action="store_true", help="print the commands for missing CSVs and stop")
    ap.add_argument("--no_regions", action="store_true", help="skip the frame / patch region analysis (caches)")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--epe_thresh", type=float, default=None,
                    help="regions: Sintel GT masks when computed here (default data.sintel_masks.DEFAULT_EPE_THRESH)")
    ap.add_argument("--no_occlusions", action="store_true", help="regions: keep occluded pixels in the GT masks")
    ap.add_argument("--mask_scores", nargs="+", default=None, metavar="MODEL=KEY",
                    help="score key per mask model (default vggt4d=vggt4d_global easi3r=easi3r_global); e.g. "
                         "vggt4d=fused_rule_parallax (eval/fusion.py)")
    ap.add_argument("--adaptive_threshold", action="store_true",
                    help="also evaluate at the degradation-aware threshold (eval/adaptive_threshold.py) and report "
                         "fixed vs adaptive side by side (outputs suffixed __adaptive)")
    return ap


def parse_mask_scores(items):
    """["vggt4d=fused_lr", ...] -> {model: key} on top of MASK_SCORES; output suffix ("" for the defaults)."""
    out = dict(MASK_SCORES)
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--mask_scores takes MODEL=KEY, got {it!r}")
        m, k = it.split("=", 1)
        if m not in MODELS:
            raise SystemExit(f"--mask_scores: unknown model {m!r} ({', '.join(MODELS)})")
        out[m] = k
    changed = [f"{m}-{k}" for m, k in out.items() if MASK_SCORES.get(m) != k]
    return out, ("__" + "__".join(changed)) if changed else ""


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.mask_scores, suffix = parse_mask_scores(args.mask_scores)
    if args.adaptive_threshold:
        suffix += "__adaptive"
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    notes = []
    if args.conditions:
        conds = []
        for c in args.conditions:
            info = parse_degraded(c)
            if info is None:
                raise SystemExit(f"{c!r} is not a degraded dynamic condition (dynamic__<type>_<severity>[__<mode>])")
            conds.append(info)
        conds.sort(key=condition_order)
    else:
        conds = discover_conditions(root, args.models, ["sintel"] + list(args.datasets))
    print(f"{len(conds)} degraded conditions: {', '.join(i['condition'] for i in conds) or '-'}")

    todo = plan_inputs(cfg, args, conds, notes)
    if args.list_commands:
        for _, m, a in todo:
            print(command(m, a))
        return
    if todo and args.run_missing:
        failed = run_missing(todo)
        notes += [f"eval failed: {command(m, a)} ({e})" for _, m, a, e in failed]
        todo = plan_inputs(cfg, args, conds, [])
    elif todo:
        print(f"{len(todo)} evaluation CSVs missing (listed in the report; --run_missing runs them):")
        for _, m, a in todo:
            print("  " + command(m, a))

    res = analyse(cfg, args, conds, notes)
    region_agg, region_scenes = analyse_regions(cfg, args, conds, notes)
    res.update(conds=conds, todo=todo, notes=notes, region_agg=region_agg,
               headlines=headlines(res["mask_agg"], res["geom_agg"]) + fva_headlines(res["fva_agg"]), figures=[],
               fva_fit=fit_descriptions(root, args))
    if not args.no_figures:
        res["figures"] = make_figures(res["mask_agg"], res["geom_agg"],
                                      os.path.join(root, "figures", "degradation_motion" + suffix), res["fva_agg"])

    out_dir = results_dir(root)
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("masks", res["mask_agg"]), ("masks_scenes", res["mask_scenes"]),
                       ("geometry", res["geom_agg"]), ("geometry_scenes", res["geom_scenes"]),
                       ("regions", region_agg), ("regions_scenes", region_scenes),
                       ("fixed_vs_adaptive", res["fva_agg"]), ("fixed_vs_adaptive_scenes", res["fva_scenes"])):
        if rows:
            write_csv(rows, os.path.join(out_dir, f"degradation_motion{suffix}_{name}.csv"))
    md = os.path.join(out_dir, f"degradation_motion{suffix}.md")
    with open(md, "w") as fh:
        fh.write(render(res, args, cfg))
    print("\n".join(res["headlines"]))
    print(f"\n{len(res['mask_agg'])} mask, {len(res['geom_agg'])} geometry, {len(region_agg)} region rows; "
          f"{len(res['figures'])} figures -> {md}")


if __name__ == "__main__":
    main()
