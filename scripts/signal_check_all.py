"""
Signal check over ALL RealX3D conditions: does degradation alone raise VGGT4D's dynamic score on static
scenes? (scripts/signal_check.py is the per-scene figure; this is the numbers table.)

For every scene with BOTH captures cached (val = clean reference, train = degraded, same viewpoints),
compares degraded against its own clean capture:
    score_mean_{clean,deg}     mean dynamic_score
    frac_above_clean_p90       fraction of degraded pixels above the clean capture's 90th percentile
                               (0.10 = no shift; higher = degradation pushes scores up)
    stage1_{clean,deg}         fraction flagged by VGGT4D's own stage-1 mask (all false positives here)
    refined_{clean,deg}        same for the refined mask
and, if the caches have them (cache_version >= 2), per-layer effect sizes
    d_<pair>_<stat>_L<l>       (mean_deg - mean_clean) / std_clean of each per-layer attention statistic
    d_term_<name>              same for VGGT4D's five raw terms

Only train-partition scenes are used by default (configs/splits.yaml), so the held-out scenes stay unseen.
The RealX3D 'dynamic' condition has real moving objects, so it is reported but not a static-scene check.

Usage:
    python scripts/signal_check_all.py --paths configs/paths_isha.yaml
    python scripts/signal_check_all.py --paths configs/paths_isha.yaml --include_heldout
Output: <cache_root>/analysis/signal_check_all.csv (one row per scene x condition)
        <cache_root>/analysis/signal_check_by_condition.csv (means over scenes) - also printed
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.splits import partition  # noqa: E402

NOT_STATIC = {"dynamic"}


def effect(deg, clean):
    """Standardised mean difference of two arrays (pooled over all pixels and frames)."""
    sd = float(clean.std())
    return float((deg.mean() - clean.mean()) / (sd + 1e-8))


def compare(zc, zd):
    sc = zc["dynamic_score"].astype(np.float32)
    sd = zd["dynamic_score"].astype(np.float32)
    row = {
        "score_mean_clean": float(sc.mean()), "score_mean_deg": float(sd.mean()),
        "frac_above_clean_p90": float(np.mean(sd > np.percentile(sc, 90))),
        "stage1_clean": float(zc["dyn_mask_stage1"].mean()), "stage1_deg": float(zd["dyn_mask_stage1"].mean()),
        "refined_clean": float(zc["dyn_mask_refined"].mean()), "refined_deg": float(zd["dyn_mask_refined"].mean()),
    }
    deg_keys = set(zd.files if hasattr(zd, "files") else zd.keys())
    for key in (zc.files if hasattr(zc, "files") else zc.keys()):
        if key.startswith("layer_") and key in deg_keys:                 # (S, L, h, w)
            c, d = zc[key].astype(np.float32), zd[key].astype(np.float32)
            name = key[len("layer_"):]
            for layer in range(c.shape[1]):
                row[f"d_{name}_L{layer}"] = effect(d[:, layer], c[:, layer])
        elif key.startswith("term_") and key in deg_keys:
            row[f"d_{key}"] = effect(zd[key].astype(np.float32), zc[key].astype(np.float32))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt4d")
    ap.add_argument("--include_heldout", action="store_true")
    args = ap.parse_args()
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    cache_dir = os.path.join(cfg["cache_root"], args.model, "realx3d")

    rows = []
    for p_deg in sorted(glob.glob(os.path.join(cache_dir, "*__train.npz"))):
        cond, scene, _ = os.path.basename(p_deg)[:-4].split("__")
        part = partition("realx3d", scene)
        if part != "train" and not args.include_heldout:
            continue
        p_clean = p_deg.replace("__train.npz", "__val.npz")
        if not os.path.exists(p_clean):
            print(f"no clean capture cached for {cond}/{scene}, skipped")
            continue
        with np.load(p_clean) as zc, np.load(p_deg) as zd:
            rows.append({"condition": cond, "scene": scene, "partition": part,
                         "static": cond not in NOT_STATIC, **compare(zc, zd)})
    if not rows:
        sys.exit(f"no clean/degraded pairs found in {cache_dir}")

    out_dir = os.path.join(cfg["cache_root"], "analysis")
    os.makedirs(out_dir, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out_dir, "signal_check_all.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    # ---- per-condition summary ----
    num = [k for k in keys if k not in ("condition", "scene", "partition", "static")]
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    summary = []
    for cond, rs in sorted(by_cond.items()):
        s = {"condition": cond, "n_scenes": len(rs), "static": cond not in NOT_STATIC}
        for k in num:
            vals = [r[k] for r in rs if k in r]
            s[k] = float(np.mean(vals)) if vals else float("nan")
        summary.append(s)
    with open(os.path.join(out_dir, "signal_check_by_condition.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"{'condition':16s} {'n':>3s} {'score c->d':>15s} {'>clean p90':>10s} "
          f"{'stage1 c->d':>15s} {'refined c->d':>15s}  top layers (|d| of qq_mean)")
    for s in summary:
        layer_d = {k: v for k, v in s.items() if k.startswith("d_qq_mean_L")}
        top = sorted(layer_d, key=lambda k: -abs(layer_d[k]))[:3]
        tops = " ".join(f"{k.split('_L')[-1]}:{layer_d[k]:+.2f}" for k in top) or "-"
        flag = "" if s["static"] else "  (not static)"
        print(f"{s['condition']:16s} {s['n_scenes']:3d} "
              f"{s['score_mean_clean']:6.3f} -> {s['score_mean_deg']:5.3f} {s['frac_above_clean_p90']:10.3f} "
              f"{s['stage1_clean']:6.3f} -> {s['stage1_deg']:5.3f} {s['refined_clean']:6.3f} -> "
              f"{s['refined_deg']:5.3f}  {tops}{flag}")
    print(f"saved {out_dir}/signal_check_all.csv and signal_check_by_condition.csv")


if __name__ == "__main__":
    main()
