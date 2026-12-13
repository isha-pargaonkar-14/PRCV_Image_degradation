"""
Week 3 confusion analysis, degradation side: how often DEGRADED STATIC regions are labelled as motion, for each
degradation type and severity, on the real RealX3D degradations and on the synthetic static scenes - one table.

Reads the per-scene CSVs of scripts/degradation_study.py (run it first) and puts every study on the same
columns, so real and synthetic, whole-sequence, single-frame and local-patch degradations can be compared:

    source        realx3d (real degraded capture vs its clean capture) | synthetic (degraded copy of the clean
                  capture vs the clean capture itself)
    mode          all (every pixel of every frame degraded) | frame (one frame) | patch (a patch on every frame)
    region        the pixels the rate is measured on:
                      all            every pixel                      (realx3d, synthetic "all")
                      degraded_frame / other_frames                   (synthetic "frame": the bad frame / the rest)
                      patch / outside_patch                           (synthetic "patch")
                  The degraded region is region "all", "degraded_frame" or "patch" (degraded = True); the other
                  rows show whether false motion spills onto clean pixels.
    type          degradation family: degrade/ op names; real conditions map through REAL_TYPES
                  (lowlight -> low_light, motion_strong -> motion_blur, smoke -> haze, ...)
    severity      1..5 (synthetic) | mild / strong / - (real; severity_rank 2 / 4 / NaN for sorting)
    fpr_clean     fraction of the region flagged as moving on the clean frames (baseline)
    fpr_deg       same on the degraded frames = how often the degraded static region is labelled as motion
    delta_fpr     fpr_deg - fpr_clean (the part caused by the degradation)
    frac_scenes_worse   fraction of scenes with delta_fpr > --worse_eps
    shift_auroc   threshold-free: P(degraded score > clean score) on the region (NaN for binary masks)
    unseen        the type is a held-out degradation type (configs/splits.yaml unseen_degradations)
Means and medians are over scenes, one row per (spec, source, mode, region, type, severity).

Usage (from repo root, CPU):
    python -m scripts.degradation_study --paths configs/paths_isha.yaml      # makes the input CSVs
    python -m scripts.confusion_degradation --paths configs/paths_isha.yaml
    python -m scripts.confusion_degradation --paths configs/paths_isha.yaml --specs vggt4d:dyn_mask_stage1
Output: <cache_root>/analysis/confusion/degradation_as_motion.csv (+ _scenes.csv, the per-scene rows) and
figures/degradation_as_motion_<spec>.png (rate heatmaps: synthetic type x severity, real conditions).
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

from scripts.degradation_study import NAN, fnum, nanmean, nanmedian, print_table, read_csv, write_csv

REAL_TYPES = {                               # RealX3D condition -> (degradation family, severity label)
    "lowlight": ("low_light", "-"), "varyexp": ("exposure", "-"), "smoke": ("haze", "-"),
    "motion_mild": ("motion_blur", "mild"), "motion_strong": ("motion_blur", "strong"),
    "defocus_mild": ("defocus_blur", "mild"), "defocus_strong": ("defocus_blur", "strong"),
    "reflection": ("reflection", "-"),
}
REAL_RANK = {"mild": 2, "strong": 4, "-": NAN}
# (csv, source, mode, [(region, degraded?, clean column, degraded column, shift column)])
STUDIES = (
    ("real_masks.csv", "realx3d", "all", [("all", True, "fpr_clean", "fpr_deg", "shift_auroc")]),
    ("sweep_masks.csv", "synthetic", "all", [("all", True, "fpr_clean", "fpr_deg", "shift_auroc")]),
    ("temporal_masks.csv", "synthetic", "frame",
     [("degraded_frame", True, "ref_fpr_frame", "fpr_frame", "shift_auroc_frame"),
      ("other_frames", False, "ref_fpr_others", "fpr_others", "shift_auroc_others")]),
    ("patch.csv", "synthetic", "patch",
     [("patch", True, "ref_fpr_in", "fpr_in", "shift_auroc_in"),
      ("outside_patch", False, "ref_fpr_out", "fpr_out", None)]),
)
KEYS = ("model", "score_key", "threshold", "source", "mode", "region", "degraded", "type", "severity")


def spec_of(r):
    return f"{r['model']}:{r['score_key']}"


def long_rows(study_dir, specs=None):
    """Per-scene rows of every study on the common columns (KEYS + scene, condition, fpr_*, shift_auroc)."""
    from data.splits import is_unseen_degradation
    out, missing = [], []
    for fname, source, mode, regions in STUDIES:
        p = os.path.join(study_dir, fname)
        if not os.path.exists(p):
            missing.append(fname)
            continue
        for r in read_csv(p):
            if specs and spec_of(r) not in specs:
                continue
            if source == "realx3d":
                if r["condition"] not in REAL_TYPES:
                    continue
                typ, sev = REAL_TYPES[r["condition"]]
                rank = REAL_RANK[sev]
                unseen = is_unseen_degradation("realx3d", r["condition"])
            else:
                typ, sev = r["type"], int(r["severity"])
                rank = sev
                unseen = is_unseen_degradation("synthetic", typ)
            for region, degraded, c_col, d_col, s_col in regions:
                c, d = fnum(r.get(c_col)), fnum(r.get(d_col))
                out.append({"model": r["model"], "score_key": r["score_key"], "threshold": r.get("threshold", ""),
                            "source": source, "mode": mode, "region": region, "degraded": degraded,
                            "type": typ, "severity": sev, "severity_rank": rank,
                            "condition": r.get("condition", ""), "scene": r["scene"],
                            "partition": r.get("partition", ""), "unseen": unseen,
                            "fpr_clean": c, "fpr_deg": d, "delta_fpr": d - c,
                            "shift_auroc": fnum(r.get(s_col)) if s_col else NAN})
    return out, missing


def summarize(rows, worse_eps):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in KEYS), []).append(r)
    out = []
    for g, rs in groups.items():
        s = dict(zip(KEYS, g))
        s.update(severity_rank=rs[0]["severity_rank"], unseen=rs[0]["unseen"],
                 conditions=" ".join(sorted({r["condition"] for r in rs if r["condition"]})),
                 n_scenes=len({r["scene"] for r in rs}))
        for v in ("fpr_clean", "fpr_deg", "delta_fpr", "shift_auroc"):
            vals = [r[v] for r in rs]
            s[f"{v}_mean"], s[f"{v}_median"] = nanmean(vals), nanmedian(vals)
        d = [r["delta_fpr"] for r in rs if not math.isnan(r["delta_fpr"])]
        s["frac_scenes_worse"] = float(np.mean([x > worse_eps for x in d])) if d else NAN
        out.append(s)
    order = {"realx3d": 0, "synthetic": 1}
    modes = {"all": 0, "frame": 1, "patch": 2}
    out.sort(key=lambda s: (s["model"], s["score_key"], order[s["source"]], modes[s["mode"]], not s["degraded"],
                            s["region"], s["type"],
                            99 if math.isnan(fnum(s["severity_rank"])) else fnum(s["severity_rank"])))
    return out


def plot(summ, fig_dir, value="fpr_deg_mean"):
    """Per spec: synthetic type x severity heatmap (severity 0 = clean) + a real-condition column chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    for spec in sorted({spec_of(s) for s in summ}):
        sel = [s for s in summ if spec_of(s) == spec and s["degraded"]]
        syn = [s for s in sel if s["source"] == "synthetic" and s["mode"] == "all"]
        real = [s for s in sel if s["source"] == "realx3d"]
        if not syn and not real:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
        vmax = max([fnum(s[value]) for s in sel if not math.isnan(fnum(s[value]))] + [1e-6])
        ax = axes[0]
        if syn:
            types = sorted({s["type"] for s in syn})
            sevs = sorted({int(s["severity"]) for s in syn})
            grid = np.full((len(types), len(sevs) + 1), np.nan)
            for s in syn:
                grid[types.index(s["type"]), sevs.index(int(s["severity"])) + 1] = s[value]
                grid[types.index(s["type"]), 0] = s["fpr_clean_mean"]
            im = ax.imshow(grid, cmap="magma", vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(sevs) + 1), ["0"] + [str(v) for v in sevs])
            ax.set_yticks(range(len(types)), types)
            for (i, j), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v < 0.6 * vmax else "black")
            ax.set_xlabel("severity (0 = clean)")
            fig.colorbar(im, ax=ax, fraction=0.04)
        ax.set_title("synthetic, whole sequence", fontsize=9)
        ax = axes[1]
        if real:
            labels = [s["conditions"] or s["type"] for s in real]
            x = np.arange(len(real))
            ax.bar(x - 0.2, [s["fpr_clean_mean"] for s in real], 0.4, label="clean capture", color="#999999")
            ax.bar(x + 0.2, [s[value] for s in real], 0.4, label="degraded capture", color="#D55E00")
            ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
            ax.legend(fontsize=7)
        ax.set_title("real RealX3D degradations", fontsize=9)
        ax.set_ylabel("fraction of static pixels flagged")
        fig.suptitle(f"degraded static pixels labelled as motion - {spec}", fontsize=10)
        fig.tight_layout()
        os.makedirs(fig_dir, exist_ok=True)
        p = os.path.join(fig_dir, f"degradation_as_motion_{spec.replace(':', '_')}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print(f"  -> {p}")
        paths.append(p)
    return paths


def build_parser():
    ap = argparse.ArgumentParser(description="Degradation mistaken for motion: one table over all studies.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--study_dir", default=None, help="default <cache_root>/analysis/degradation_study")
    ap.add_argument("--out_dir", default=None, help="default <cache_root>/analysis/confusion")
    ap.add_argument("--specs", nargs="+", default=None, help="model:score_key (default: every spec in the CSVs)")
    ap.add_argument("--worse_eps", type=float, default=0.01, help="delta_fpr above this counts as worse")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    study_dir = args.study_dir or os.path.join(cfg["cache_root"], "analysis", "degradation_study")
    out_dir = args.out_dir or os.path.join(cfg["cache_root"], "analysis", "confusion")
    rows, missing = long_rows(study_dir, set(args.specs) if args.specs else None)
    if missing:
        print(f"  not found in {study_dir}: {', '.join(missing)} (python -m scripts.degradation_study)")
    if not rows:
        print("  no rows: run scripts.degradation_study first")
        return None
    write_csv(rows, os.path.join(out_dir, "degradation_as_motion_scenes.csv"))
    summ = summarize(rows, args.worse_eps)
    write_csv(summ, os.path.join(out_dir, "degradation_as_motion.csv"))
    print_table([s for s in summ if s["degraded"]],
                ["model", "score_key", "source", "mode", "type", "severity", "n_scenes", "fpr_clean_mean",
                 "fpr_deg_mean", "delta_fpr_mean", "frac_scenes_worse", "shift_auroc_mean"],
                "degraded static regions labelled as motion (mean over scenes)")
    plot(summ, os.path.join(out_dir, "figures"))
    return summ


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
