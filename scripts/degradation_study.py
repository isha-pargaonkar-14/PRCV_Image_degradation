"""
Week 2 degradation study (static scenes): how each degradation changes pose / depth / geometry, and how often
it makes VGGT4D and Easi3R flag static pixels as moving. Reads the caches and eval CSVs; no GPU.

Usage (from repo root):
    python -m scripts.degradation_study --paths configs/paths_isha.yaml                    # every section
    python -m scripts.degradation_study --paths configs/paths_isha.yaml --sections real_masks patch
    python -m scripts.degradation_study --paths configs/paths_isha.yaml --specs vggt4d:dynamic_score@0.4
    python -m scripts.degradation_study --paths configs/paths_isha.yaml --include_heldout

Sections (each is skipped with a note when its inputs are missing):
    real_geometry  RealX3D, each real degradation vs the clean capture of the same views (val): pose (ATE,
                   RPE, AUC@30, RRA / RTA@15), depth (AbsRel, delta<1.25), geometry (accuracy, completeness,
                   Chamfer, F-score). Input: <cache_root>/results/realx3d_<model>.csv (eval/run_realx3d_eval.py)
                   for --geom_models (vggt, vggt4d).
    real_masks     RealX3D static conditions: false-positive rate (FPR = flagged / all pixels; every pixel is
                   GT-static) of each mask spec on the degraded capture vs the clean one, and the score shift
                   (shift_auroc below). Input: <cache_root>/<model>/realx3d/<cond>__<scene>__{train,val}.npz.
    sweep          Synthetic severity sweep on the clean captures (data/static_synth.py "sweep": whole
                   sequence, severities 1..5; severity 0 = the clean reference cache): mask FPR / shift per
                   (type, severity), and pose / depth / geometry from <cache_root>/results/realx3d_synth_<model>.csv
                   against the clean rows of realx3d_<model>.csv.
    temporal       One degraded frame ("temporal" study, static__<type>_<s>__frame<k>): FPR on the degraded frame
                   vs the other (clean) frames, against the clean reference and the whole-sequence condition at
                   the same severity (does the false motion stay on the bad frame or spill over?), and the
                   per-frame camera error of the degraded frame (Sim(3)-aligned, VGGT / VGGT4D poses).
    patch          A degraded patch on every frame ("patch" study): FPR inside vs outside the patch, IoU between
                   the false-positive mask and the patch (iou_fp_patch; the same IoU of the clean reference's
                   false positives is the baseline iou_fp_patch_ref), the fraction of false positives inside the
                   patch (chance = patch_frac), and patch_auroc (does the score rank patch pixels above the
                   rest; 0.5 = no localisation).

Mask specs (--specs, "model:score_key[@threshold]"): binary fields (VGGT4D dyn_mask_stage1 / dyn_mask_refined,
Easi3R dynamic_mask_easi3r) are used as they are; float scores (any cache field, or a derived key of
eval/mask_scores.py: easi3r_global / vggt4d_global / geometric / fused keys use their fitted scale) are thresholded at @threshold, else at the tuned value in
<cache_root>/results/thresholds.json (scripts/tune_mask_threshold.py); without either, only the threshold-free
columns are filled (FPR columns NaN). Default specs: DEFAULT_SPECS.
shift_auroc: P(a degraded pixel's score > a clean pixel's score) on the same views / frames - 0.5 = the
degradation does not move the score, 1 = every degraded pixel looks more "dynamic" than every clean one
(seeded subsample of --rank_pixels pixels per side).

Scenes: train-partition scenes only (configs/splits.yaml) unless --include_heldout; every row has a
partition column. Output: <cache_root>/analysis/degradation_study/<section>[_summary].csv and figures/*.png
(sweep curves), summaries also printed.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import yaml

from data import static_synth as ss
from data.degraded import MASK_FILE, condition_dir
from data.splits import partition

DEFAULT_SPECS = ("vggt4d:dyn_mask_stage1", "vggt4d:dyn_mask_refined", "vggt4d:dynamic_score",
                 "easi3r:dynamic_mask_easi3r", "easi3r:easi3r_global", "easi3r:dynamic_score_unnorm")
GEOM_MODELS = ("vggt", "vggt4d")
GEOM_METRICS = ("ATE", "RPE_trans", "RPE_rot_deg", "AUC@30", "RRA@15", "RTA@15", "depth_AbsRel",
                "depth_delta<1.25", "geom_Accuracy", "geom_Completeness", "geom_Chamfer", "geom_F-score")
HIGHER_IS_BETTER = {"AUC@30", "RRA@15", "RTA@15", "depth_delta<1.25", "geom_F-score"}
SECTIONS = ("real_geometry", "real_masks", "sweep", "temporal", "patch")
NAN = float("nan")


# ----------------------------------------------------------------------------- small helpers
def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v


def nanmean(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return float(np.mean(v)) if v else NAN


def nanmedian(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return float(np.median(v)) if v else NAN


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} rows)")


def fpr(flag, region=None):
    """Fraction of (region) pixels flagged; NaN for an empty region or no mask."""
    if flag is None:
        return NAN
    if region is None:
        return float(np.mean(flag))
    n = int(region.sum())
    return float(flag[region].sum() / n) if n else NAN


def iou(a, b):
    u = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / u) if u else NAN


def sample(x, n, rng):
    x = np.asarray(x, np.float32).ravel()
    x = x[np.isfinite(x)]
    return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]


def auroc_two(pos, neg, n=200_000, seed=0):
    """P(pos > neg) (+ ties / 2) on seeded subsamples of two score sets; NaN if either is empty/None."""
    if pos is None or neg is None:
        return NAN
    from eval.mask import auroc
    rng = np.random.default_rng(seed)
    p, q = sample(pos, n, rng), sample(neg, n, rng)
    if not len(p) or not len(q):
        return NAN
    return auroc(np.r_[p, q], np.r_[np.ones(len(p), bool), np.zeros(len(q), bool)])


def keep_scene(scene, args):
    part = partition("realx3d", scene)
    return part, (args.include_heldout or part == "train")


# ----------------------------------------------------------------------------- mask specs
class Spec:
    """One model:score_key[@threshold]. load(path) -> (float score or None, bool flag mask or None)."""

    def __init__(self, text, cfg, thresholds):
        from eval.mask_scores import needs_scale, prepare_score
        body, _, t = text.partition("@")
        self.model, _, self.key = body.partition(":")
        if not self.model or not self.key:
            raise ValueError(f"spec {text!r} is not model:score_key[@threshold]")
        self.thresh = float(t) if t else thresholds.get(self.model, {}).get(self.key)
        self.thresh = None if self.thresh is None else float(self.thresh)
        self.prepared, self.skip = None, None
        if needs_scale(self.key):          # easi3r_global, vggt4d_global, geometric, fused keys
            try:
                self.prepared = prepare_score(cfg, self.model, self.key, fit_if_missing=False, percentiles=None)
            except Exception as e:                        # e.g. no score_scales.json
                self.prepared = None
                self.skip = str(e)
            if self.prepared is None and self.skip is None:
                self.skip = f"no fitted {self.key} scale (run eval.run_mask_eval / tune_mask_threshold first)"
        self.name = f"{self.model}:{self.key}"

    @property
    def label(self):
        return self.name + ("" if self.thresh is None else f"@{self.thresh:g}")

    def load(self, path):
        from eval.mask_scores import has_score, load_score
        with np.load(path, allow_pickle=False) as z:
            if not has_score(z, self.key):
                raise KeyError(f"{os.path.basename(path)} has no {self.key}")
            x = np.asarray(load_score(z, self.key, self.prepared))
        if x.dtype == bool or np.issubdtype(x.dtype, np.integer):
            return None, x.astype(bool)                   # binary mask, used as is
        x = x.astype(np.float32)
        return x, (x > self.thresh if self.thresh is not None else None)

    def base_row(self):
        return {"model": self.model, "score_key": self.key, "threshold": NAN if self.thresh is None else self.thresh}


def load_thresholds(cache_root):
    p = os.path.join(cache_root, "results", "thresholds.json")
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return json.load(fh)


def build_specs(cfg, args):
    th = load_thresholds(cfg["cache_root"])
    out = []
    for text in args.specs:
        s = Spec(text, cfg, th)
        if s.skip:
            print(f"  spec {s.name}: skipped ({s.skip})")
            continue
        if s.thresh is None and s.key not in ("dyn_mask_stage1", "dyn_mask_refined", "dynamic_mask_easi3r"):
            print(f"  spec {s.name}: no threshold (thresholds.json / @t) - threshold-free columns only")
        out.append(s)
    return out


# ----------------------------------------------------------------------------- summaries
def summarize(rows, keys, values, extra=None):
    """Group rows by `keys`, mean / median of each value column (+ n)."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        s = dict(zip(keys, g))
        s["n"] = len(rs)
        for v in values:
            vals = [fnum(r.get(v)) for r in rs]
            s[f"{v}_mean"] = nanmean(vals)
            s[f"{v}_median"] = nanmedian(vals)
        if extra:
            s.update(extra(rs))
        out.append(s)
    return out


def print_table(rows, cols, title):
    print(f"\n{title}")
    widths = [max(len(c), 8) for c in cols]
    print("  " + " ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        cells = []
        for c, w in zip(cols, widths):
            v = r.get(c, "")
            cells.append((f"{v:.4g}" if isinstance(v, float) else str(v)).rjust(w))
        print("  " + " ".join(cells))


# ----------------------------------------------------------------------------- 1. real geometry
def real_geometry(cfg, args, out_dir):
    rows = []
    for model in args.geom_models:
        p = os.path.join(cfg["cache_root"], "results", f"realx3d_{model}.csv")
        if not os.path.exists(p):
            print(f"  real_geometry: no {p} (python -m eval.run_realx3d_eval --model {model})")
            continue
        by = {}
        for r in read_csv(p):
            by.setdefault((r["condition"], r["scene"]), {})[r["split"]] = r
        for (cond, scene), d in sorted(by.items()):
            part, keep = keep_scene(scene, args)
            if not keep or "train" not in d or "val" not in d:
                continue
            for m in GEOM_METRICS:
                c, g = fnum(d["val"].get(m)), fnum(d["train"].get(m))
                if math.isnan(c) and math.isnan(g):
                    continue
                worse = (g < c) if m in HIGHER_IS_BETTER else (g > c)
                rows.append({"model": model, "condition": cond, "scene": scene, "partition": part,
                             "static": cond not in ss.NOT_STATIC, "metric": m, "clean": c, "degraded": g,
                             "delta": g - c, "rel_change": (g - c) / abs(c) if c else NAN,
                             "worse": bool(worse) if not (math.isnan(c) or math.isnan(g)) else ""})
    if not rows:
        return
    write_csv(rows, os.path.join(out_dir, "real_geometry.csv"))
    summ = summarize(rows, ("model", "condition", "metric"), ("clean", "degraded", "delta", "rel_change"),
                     extra=lambda rs: {"frac_worse": nanmean([float(r["worse"]) for r in rs if r["worse"] != ""])})
    write_csv(summ, os.path.join(out_dir, "real_geometry_summary.csv"))
    for model in args.geom_models:
        wide = {}
        for s in summ:
            if s["model"] == model and s["metric"] in ("ATE", "AUC@30", "depth_AbsRel", "geom_Chamfer"):
                w = wide.setdefault(s["condition"], {"condition": s["condition"], "n": s["n"]})
                w[f"d_{s['metric']}"] = s["delta_median"]
        if wide:
            print_table(list(wide.values()), ["condition", "n", "d_ATE", "d_AUC@30", "d_depth_AbsRel",
                                              "d_geom_Chamfer"],
                        f"real degradations, {model}: median change vs clean capture (degraded - clean)")


# ----------------------------------------------------------------------------- 2. real masks
def compare_pair(spec, p_clean, p_deg, args, region=None):
    sc, fc = spec.load(p_clean)
    sd, fd = spec.load(p_deg)
    if (fc if fc is not None else sc).shape != (fd if fd is not None else sd).shape:
        raise ValueError(f"{os.path.basename(p_clean)} and {os.path.basename(p_deg)} have different shapes")
    return {"fpr_clean": fpr(fc), "fpr_deg": fpr(fd), "delta_fpr": fpr(fd) - fpr(fc),
            "score_mean_clean": NAN if sc is None else float(np.nanmean(sc)),
            "score_mean_deg": NAN if sd is None else float(np.nanmean(sd)),
            "shift_auroc": auroc_two(sd, sc, args.rank_pixels)}


def real_masks(cfg, specs, args, out_dir):
    rows = []
    for spec in specs:
        files = sorted(glob.glob(os.path.join(cfg["cache_root"], spec.model, "realx3d", "*__train.npz")))
        for p_deg in files:
            cond, scene, _ = os.path.basename(p_deg)[:-4].split("__")
            part, keep = keep_scene(scene, args)
            p_clean = p_deg[:-len("__train.npz")] + "__val.npz"
            if not keep or cond in ss.NOT_STATIC or not os.path.exists(p_clean):
                continue
            try:
                rows.append({**spec.base_row(), "condition": cond, "scene": scene, "partition": part,
                             **compare_pair(spec, p_clean, p_deg, args)})
            except (KeyError, ValueError) as e:
                print(f"  real_masks {spec.name} {cond}/{scene}: {e}")
    if not rows:
        print("  real_masks: no clean/degraded RealX3D cache pairs")
        return
    write_csv(rows, os.path.join(out_dir, "real_masks.csv"))
    summ = summarize(rows, ("model", "score_key", "threshold", "condition"),
                     ("fpr_clean", "fpr_deg", "delta_fpr", "shift_auroc"))
    write_csv(summ, os.path.join(out_dir, "real_masks_summary.csv"))
    print_table(summ, ["model", "score_key", "condition", "n", "fpr_clean_mean", "fpr_deg_mean",
                       "delta_fpr_mean", "shift_auroc_mean"],
                "real degradations: false-positive rate on static scenes (clean capture -> degraded)")


# ----------------------------------------------------------------------------- synthetic caches
def synth_items(cache_root, model, modes, args):
    """-> list of dicts (path, scene, cond info, source, ref path, partition) of a model's synthetic caches."""
    out = []
    for p in ss.synth_cache_files(cache_root, model):
        scene, cond = ss.split_sequence_name(os.path.splitext(os.path.basename(p))[0])
        try:
            c = ss.parse_static_condition(cond)
        except ValueError:
            continue
        if c["mode"] not in modes:
            continue
        part, keep = keep_scene(scene, args)
        if not keep:
            continue
        with np.load(p, allow_pickle=False) as z:
            src = str(z["source_condition"])
        out.append({**c, "path": p, "scene": scene, "source_condition": src, "partition": part,
                    "ref": ss.clean_ref_path(cache_root, model, src, scene)})
    return out


# ----------------------------------------------------------------------------- 3. sweep
def sweep(cfg, specs, args, out_dir):
    rows = []
    for spec in specs:
        for it in synth_items(cfg["cache_root"], spec.model, ("all",), args):
            if not os.path.exists(it["ref"]):
                print(f"  sweep {spec.name}: no clean reference {it['ref']}")
                continue
            try:
                r = compare_pair(spec, it["ref"], it["path"], args)
            except (KeyError, ValueError) as e:
                print(f"  sweep {spec.name} {it['condition']}/{it['scene']}: {e}")
                continue
            rows.append({**spec.base_row(), "type": it["type"], "severity": it["severity"],
                         "condition": it["condition"], "scene": it["scene"],
                         "source_condition": it["source_condition"], "partition": it["partition"], **r})
    geo = sweep_geometry(cfg, args)
    if rows:
        write_csv(rows, os.path.join(out_dir, "sweep_masks.csv"))
        summ = sweep_mask_summary(rows)
        write_csv(summ, os.path.join(out_dir, "sweep_masks_summary.csv"))
        print_table(summ, ["model", "score_key", "type", "severity", "n", "fpr_mean", "delta_fpr_mean",
                           "shift_auroc_mean"], "synthetic sweep: false-positive rate vs severity (0 = clean)")
        plot_sweep(summ, "fpr_mean", lambda s: f"{s['model']}:{s['score_key']}", "false-positive rate",
                   os.path.join(out_dir, "figures"), "sweep_fpr")
    else:
        print("  sweep: no synthetic whole-sequence caches (run/cache_static_synth.py --studies sweep)")
    if geo:
        write_csv(geo, os.path.join(out_dir, "sweep_geometry.csv"))
        summ = summarize(geo, ("model", "type", "severity", "metric"), ("value", "delta"))
        summ.sort(key=lambda s: (s["model"], s["metric"], s["type"], s["severity"]))
        write_csv(summ, os.path.join(out_dir, "sweep_geometry_summary.csv"))
        for m in ("ATE", "depth_AbsRel", "geom_Chamfer"):
            sel = [s for s in summ if s["metric"] == m]
            if sel:
                plot_sweep(sel, "value_median", lambda s: s["model"], m, os.path.join(out_dir, "figures"),
                           f"sweep_{m}")
        tab = [s for s in summ if s["metric"] in ("ATE", "depth_AbsRel")]
        print_table(tab, ["model", "metric", "type", "severity", "n", "value_median", "delta_median"],
                    "synthetic sweep: pose / depth vs severity (median over scenes; 0 = clean)")


def sweep_mask_summary(rows):
    """Per (spec, type, severity) means, plus a severity-0 row per (spec, type) from the clean references."""
    out = summarize(rows, ("model", "score_key", "threshold", "type", "severity"),
                    ("fpr_deg", "delta_fpr", "shift_auroc", "score_mean_deg"))
    for s in out:
        s["fpr_mean"] = s.pop("fpr_deg_mean")
        s["fpr_median"] = s.pop("fpr_deg_median")
    zero = {}
    for r in rows:
        k = (r["model"], r["score_key"], r["threshold"], r["type"])
        zero.setdefault(k, {})[(r["scene"], r["source_condition"])] = r
    for (model, key, th, typ), d in zero.items():
        f = [r["fpr_clean"] for r in d.values()]
        out.append({"model": model, "score_key": key, "threshold": th, "type": typ, "severity": 0, "n": len(d),
                    "fpr_mean": nanmean(f), "fpr_median": nanmedian(f), "delta_fpr_mean": 0.0,
                    "shift_auroc_mean": NAN if all(math.isnan(fnum(r["shift_auroc"])) for r in d.values()) else 0.5,
                    "score_mean_deg_mean": nanmean([r["score_mean_clean"] for r in d.values()])})
    out.sort(key=lambda s: (s["model"], s["score_key"], s["type"], s["severity"]))
    return out


def sweep_geometry(cfg, args):
    """Long rows (model, type, severity, scene, metric, value, delta vs clean) from the eval CSVs."""
    rows = []
    for model in args.geom_models:
        ps = os.path.join(cfg["cache_root"], "results", f"realx3d_synth_{model}.csv")
        pc = os.path.join(cfg["cache_root"], "results", f"realx3d_{model}.csv")
        if not (os.path.exists(ps) and os.path.exists(pc)):
            print(f"  sweep geometry {model}: needs {ps} and {pc} "
                  f"(python -m eval.run_realx3d_eval --model {model} [--dataset realx3d_synth])")
            continue
        clean = {(r["condition"], r["scene"]): r for r in read_csv(pc) if r["split"] == "val"}
        seen = set()
        for r in read_csv(ps):
            if r.get("synth_mode") != "all":
                continue
            part, keep = keep_scene(r["scene"], args)
            c = clean.get((r["source_condition"], r["scene"]))
            if not keep or c is None:
                continue
            for m in GEOM_METRICS:
                v, v0 = fnum(r.get(m)), fnum(c.get(m))
                if math.isnan(v) and math.isnan(v0):
                    continue
                rows.append({"model": model, "type": r["synth_type"], "severity": int(r["synth_severity"]),
                             "scene": r["scene"], "partition": part, "metric": m, "value": v, "delta": v - v0})
                key = (model, r["synth_type"], r["scene"], m)
                if key not in seen:                    # severity 0 = the clean capture, once per type
                    seen.add(key)
                    rows.append({"model": model, "type": r["synth_type"], "severity": 0, "scene": r["scene"],
                                 "partition": part, "metric": m, "value": v0, "delta": 0.0})
    return rows


def plot_sweep(summ, value, series, ylabel, fig_dir, stem):
    """One panel per series (spec / model), one line per degradation type, value vs severity."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = sorted({series(s) for s in summ})
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        sel = [s for s in summ if series(s) == name]
        for typ in sorted({s["type"] for s in sel}):
            pts = sorted((int(s["severity"]), s[value]) for s in sel if s["type"] == typ)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=typ)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, f"{stem}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  -> {path}")


# ----------------------------------------------------------------------------- 4. temporal
def frame_pose_errors(path):
    """Per-frame camera-centre error (GT units) and rotation error (deg) after Sim(3) alignment; None
    without poses."""
    from eval.pose import align_poses, rot_angle_deg, w2c_to_c2w
    with np.load(path, allow_pickle=False) as z:
        if "extrinsic" not in z.files:
            return None
        pred, gt = w2c_to_c2w(z["extrinsic"]), z["gt_c2w"]
    al, _ = align_poses(pred, gt)
    t = np.linalg.norm(al[:, :3, 3] - gt[:, :3, 3], axis=1)
    r = np.array([rot_angle_deg(a[:3, :3].T @ g[:3, :3]) for a, g in zip(al, gt)])
    return t, r


def temporal(cfg, specs, args, out_dir):
    rows, pose_rows = [], []
    for spec in specs:
        for it in synth_items(cfg["cache_root"], spec.model, ("frame",), args):
            if not os.path.exists(it["ref"]):
                continue
            try:
                sc, fc = spec.load(it["ref"])
                sd, fd = spec.load(it["path"])
            except (KeyError, ValueError) as e:
                print(f"  temporal {spec.name} {it['condition']}/{it['scene']}: {e}")
                continue
            S = len(fd if fd is not None else sd)
            k = it["frame"] % S
            on = np.zeros(S, bool)
            on[k] = True
            r = {**spec.base_row(), "type": it["type"], "severity": it["severity"], "frame": k,
                 "condition": it["condition"], "scene": it["scene"], "source_condition": it["source_condition"],
                 "partition": it["partition"],
                 "fpr_frame": NAN if fd is None else fpr(fd[on]), "fpr_others": NAN if fd is None else fpr(fd[~on]),
                 "ref_fpr_frame": NAN if fc is None else fpr(fc[on]),
                 "ref_fpr_others": NAN if fc is None else fpr(fc[~on]),
                 "shift_auroc_frame": auroc_two(None if sd is None else sd[on], None if sc is None else sc[on],
                                                args.rank_pixels),
                 "shift_auroc_others": auroc_two(None if sd is None else sd[~on], None if sc is None else sc[~on],
                                                 args.rank_pixels)}
            r["spill_fpr_others"] = r["fpr_others"] - r["ref_fpr_others"]
            # the same degradation on every frame, at the same severity (sweep study)
            p_all = ss.synth_cache_path(cfg["cache_root"], spec.model, it["scene"],
                                        it["condition"].rsplit("__", 1)[0])
            if os.path.exists(p_all):
                _, fa = spec.load(p_all)
                r["all_fpr_frame"] = NAN if fa is None else fpr(fa[on])
                r["all_fpr_others"] = NAN if fa is None else fpr(fa[~on])
            rows.append(r)
    for model in args.geom_models:
        for it in synth_items(cfg["cache_root"], model, ("frame",), args):
            e, e0 = frame_pose_errors(it["path"]), (frame_pose_errors(it["ref"]) if os.path.exists(it["ref"]) else None)
            if e is None:
                continue
            k = it["frame"] % len(e[0])
            others = np.arange(len(e[0])) != k
            pr = {"model": model, "type": it["type"], "severity": it["severity"], "frame": k, "scene": it["scene"],
                  "partition": it["partition"], "trans_err_frame": float(e[0][k]),
                  "trans_err_others_median": float(np.median(e[0][others])), "rot_err_frame": float(e[1][k]),
                  "rot_err_others_median": float(np.median(e[1][others]))}
            if e0 is not None:
                pr.update(ref_trans_err_frame=float(e0[0][k]), ref_rot_err_frame=float(e0[1][k]))
            pose_rows.append(pr)
    if rows:
        write_csv(rows, os.path.join(out_dir, "temporal_masks.csv"))
        summ = summarize(rows, ("model", "score_key", "threshold", "type", "severity"),
                         ("fpr_frame", "fpr_others", "ref_fpr_frame", "ref_fpr_others", "spill_fpr_others",
                          "all_fpr_frame", "all_fpr_others", "shift_auroc_frame", "shift_auroc_others"))
        write_csv(summ, os.path.join(out_dir, "temporal_masks_summary.csv"))
        print_table(summ, ["model", "score_key", "type", "severity", "n", "ref_fpr_frame_mean", "fpr_frame_mean",
                           "fpr_others_mean", "spill_fpr_others_mean", "all_fpr_frame_mean"],
                    "temporal: FPR on the single degraded frame vs the other (clean) frames")
    else:
        print("  temporal: no single-frame caches (run/cache_static_synth.py --studies temporal)")
    if pose_rows:
        write_csv(pose_rows, os.path.join(out_dir, "temporal_pose.csv"))
        summ = summarize(pose_rows, ("model", "type", "severity"),
                         ("trans_err_frame", "ref_trans_err_frame", "trans_err_others_median", "rot_err_frame",
                          "ref_rot_err_frame"))
        write_csv(summ, os.path.join(out_dir, "temporal_pose_summary.csv"))


# ----------------------------------------------------------------------------- 5. patch
def patch_region(cache_root, scene, condition, shape):
    p = os.path.join(condition_dir(cache_root, ss.DATASET, scene, condition), MASK_FILE)
    with np.load(p, allow_pickle=False) as z:
        m = z["mask_vggt"].astype(bool)
    if m.shape != tuple(shape):
        raise ValueError(f"{p}: mask_vggt {m.shape} vs cache {tuple(shape)}")
    return m


def patch_metrics(sc, fc, sd, fd, region, n_rank):
    """Inside / outside FPR, FP-vs-patch IoU and localisation of one degraded cache vs its clean reference."""
    out = {"patch_frac": float(region.mean()),
           "fpr_in": fpr(fd, region), "fpr_out": fpr(fd, ~region),
           "ref_fpr_in": fpr(fc, region), "ref_fpr_out": fpr(fc, ~region)}
    if fd is not None:
        out["iou_fp_patch"] = iou(fd, region)
        has = region.reshape(len(region), -1).any(1)
        out["iou_fp_patch_frame_mean"] = nanmean([iou(fd[i], region[i]) for i in np.flatnonzero(has)])
        n_fp = int(fd.sum())
        out["frac_fp_in_patch"] = float(fd[region].sum() / n_fp) if n_fp else NAN
    if fc is not None:
        out["iou_fp_patch_ref"] = iou(fc, region)
    out["patch_auroc"] = NAN if sd is None else auroc_two(sd[region], sd[~region], n_rank)
    out["patch_auroc_ref"] = NAN if sc is None else auroc_two(sc[region], sc[~region], n_rank)
    out["shift_auroc_in"] = NAN if sd is None or sc is None else auroc_two(sd[region], sc[region], n_rank)
    return out


def patch(cfg, specs, args, out_dir):
    rows = []
    for spec in specs:
        for it in synth_items(cfg["cache_root"], spec.model, ("patch",), args):
            if not os.path.exists(it["ref"]):
                continue
            try:
                sc, fc = spec.load(it["ref"])
                sd, fd = spec.load(it["path"])
                region = patch_region(cfg["cache_root"], it["scene"], it["condition"],
                                      (fd if fd is not None else sd).shape)
            except (KeyError, ValueError, FileNotFoundError) as e:
                print(f"  patch {spec.name} {it['condition']}/{it['scene']}: {e}")
                continue
            rows.append({**spec.base_row(), "type": it["type"], "severity": it["severity"],
                         "condition": it["condition"], "scene": it["scene"],
                         "source_condition": it["source_condition"], "partition": it["partition"],
                         **patch_metrics(sc, fc, sd, fd, region, args.rank_pixels)})
    if not rows:
        print("  patch: no patch caches (run/cache_static_synth.py --studies patch)")
        return
    write_csv(rows, os.path.join(out_dir, "patch.csv"))
    summ = summarize(rows, ("model", "score_key", "threshold", "type", "severity"),
                     ("fpr_in", "fpr_out", "ref_fpr_in", "ref_fpr_out", "iou_fp_patch", "iou_fp_patch_ref",
                      "iou_fp_patch_frame_mean", "frac_fp_in_patch", "patch_frac", "patch_auroc",
                      "patch_auroc_ref", "shift_auroc_in"))
    write_csv(summ, os.path.join(out_dir, "patch_summary.csv"))
    print_table(summ, ["model", "score_key", "type", "severity", "n", "ref_fpr_in_mean", "fpr_in_mean",
                       "fpr_out_mean", "iou_fp_patch_mean", "iou_fp_patch_ref_mean", "frac_fp_in_patch_mean",
                       "patch_auroc_mean"],
                "local patch: false positives inside vs outside the degraded patch")


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Week 2 degradation study on static scenes (no GPU).")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS), help="model:score_key[@threshold]")
    ap.add_argument("--geom_models", nargs="+", default=list(GEOM_MODELS))
    ap.add_argument("--include_heldout", action="store_true", help="also use held-out scenes")
    ap.add_argument("--rank_pixels", type=int, default=200_000, help="pixels per side for the AUROC columns")
    ap.add_argument("--out_dir", default=None, help="default <cache_root>/analysis/degradation_study")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    out_dir = args.out_dir or os.path.join(cfg["cache_root"], "analysis", "degradation_study")
    specs = build_specs(cfg, args) if set(args.sections) - {"real_geometry"} else []
    print(f"scenes: {'train + held-out' if args.include_heldout else 'train partition only'}; "
          f"specs: {', '.join(s.label for s in specs) or '-'}")
    for sec in args.sections:
        print(f"\n=== {sec} ===")
        if sec == "real_geometry":
            real_geometry(cfg, args, out_dir)
        else:
            globals()[sec](cfg, specs, args, out_dir)
    return out_dir


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
