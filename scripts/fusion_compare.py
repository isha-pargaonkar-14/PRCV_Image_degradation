"""
Per-scene comparison of the fused motion scores (eval/fusion.py) with the single cues they fuse, and the
per-scene ORACLE "best of attention and geometric": how much of the gap between the better single cue and
picking the right cue for every scene each fusion closes. Threshold-free (AP / AUROC on GT-valid pixels), so it
needs no tuned threshold; thresholded IoU / FPR come from eval/run_mask_eval.py --score_key fused_*.

Usage (from repo root):
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model easi3r --keys fused_rule_parallax fused_lr
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d --condition dynamic__haze_3
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d --recompute_loso
    python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d --no_loso
Output (results_dir: <cache_root>/results, or results/<condition>/ for a degraded condition):
    fusion_compare_<dataset>_<model>.csv          one row per scene: partition, unseen_type, parallax_seq (from
                                                  the predicted poses), ap_* / auroc_* of attention, geometric and
                                                  every fused key, oracle_ap / oracle_auroc (max of attention and
                                                  geometric for the scene) and oracle_pick
    fusion_compare_<dataset>_<model>_summary.csv  per group (partition x unseen_type, and all): scene-mean of every
                                                  column, best_single_ap (the better single cue on the mean), and
                                                  gap_closed_ap_<key> = (mean ap_key - best_single_ap) /
                                                  (mean oracle_ap - best_single_ap)
    fusion_compare_<dataset>_<model>_loso.csv     one row per key (attention / geometric unfitted, every fused key
                                                  of the fit): train_ap / loso_ap / train_auroc / loso_auroc (scene
                                                  means over the train-partition scenes, eval.fusion.loso_fusion),
                                                  selected, and heldout_ap / heldout_auroc / n_heldout (the scene
                                                  means of this run's heldout rows; NOT used for selection)
Printed: the per-group table; then the leave-one-scene-out table over the clean train-partition scenes (each
scene scored by a fusion refitted without it: cue CDFs, gates, regressions) and the key SELECTED from it alone
(eval.fusion.select_key: best LOSO AP); then heldout AP / AUROC of every key, labelled as not used for selection.
The LOSO result is cached in results/fusion/<model>_loso.json for the current fit (--recompute_loso redoes it);
it is always the clean fit's LOSO, also with --condition.
Report held-out rows; the fusion was fitted on the train partition (clean Sintel) only.
Per-scene AP / AUROC on a seeded uniform subsample of --rank_max_pixels valid pixels (the same pixels for
every score). Seed 0.
"""
import argparse
import csv
import math
import os

import numpy as np
import yaml

SINGLES = ("attention", "geometric")


def nanmean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def scene_row(path, dataset, cfg, prep, keys, max_pixels, seed=0):
    """One cache -> per-scene row."""
    from eval.fusion import fuse, raw_cues
    from eval.geometric_score import default_gt_args
    from eval.mask import ranking_metrics
    from eval.run_mask_eval import gt_for_cache, split_columns
    params, ctx = prep["fusion"], prep["ctx"]
    want = set(params["cues"]) - ({"degradation"} if "fused_lr_deg" not in keys else set())
    with np.load(path, allow_pickle=False) as z:
        cues = raw_cues(z, ctx, want)
        shape = next(v.shape for k, v in cues.items() if not k.startswith("parallax"))
        gt, valid = gt_for_cache(z, dataset, cfg, default_gt_args(), shape=shape)
        scene, cond = str(z["scene"]), str(z["condition"]) if "condition" in z.files else ""
    scores = {c: cues[c] for c in SINGLES if c in cues}
    scores.update({k: fuse(cues, k, params) for k in keys})
    idx = np.flatnonzero(np.asarray(valid, bool).ravel())
    if len(idx) > max_pixels:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_pixels, replace=False))
    lab = np.asarray(gt, bool).ravel()[idx]
    row = {"dataset": dataset, "model": params["model"], "scene": scene, "condition": cond,
           **split_columns(dataset, scene, cond), "n_frames": shape[0], "n_pixels": len(idx),
           "dyn_frac": float(lab.mean()) if len(lab) else float("nan"),
           "parallax_seq": float(cues["parallax_seq"]) if "parallax_seq" in cues else float("nan")}
    for k, s in scores.items():
        v = np.asarray(s, np.float32).ravel()[idx]
        ok = np.isfinite(v)
        row[f"ap_{k}"], row[f"auroc_{k}"] = ranking_metrics(v[ok], lab[ok])
    if all(f"ap_{c}" in row for c in SINGLES):
        for m in ("ap", "auroc"):
            a, g = row[f"{m}_attention"], row[f"{m}_geometric"]
            row[f"oracle_{m}"] = float(np.nanmax([a, g])) if np.isfinite([a, g]).any() else float("nan")
        a, g = row["ap_attention"], row["ap_geometric"]
        row["oracle_pick"] = "" if not np.isfinite([a, g]).all() else ("geometric" if g > a else "attention")
    return row


def summarize(rows, keys):
    """Scene-mean per (partition, unseen_type) group and over all rows."""
    groups = {}
    for r in rows:
        groups.setdefault((r["partition"], bool(r["unseen_type"])), []).append(r)
    groups[("all", "")] = list(rows)
    cols = [c for c in rows[0] if c.startswith(("ap_", "auroc_", "oracle_ap", "oracle_auroc"))] if rows else []
    cols += [c for r in rows for c in r if c.startswith(("ap_", "auroc_")) and c not in cols]
    out = []
    for (part, unseen), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] == "all", str(kv[0]))):
        s = {"partition": part, "unseen_type": unseen, "n_scenes": len(rs),
             "mean_parallax_seq": nanmean([r.get("parallax_seq") for r in rs])}
        for c in dict.fromkeys(cols):
            s[c] = nanmean([r.get(c) for r in rs])
        if "oracle_ap" in s:
            s["n_geometric_wins"] = sum(r.get("oracle_pick") == "geometric" for r in rs)
            best = np.nanmax([s.get("ap_attention", np.nan), s.get("ap_geometric", np.nan)])
            s["best_single_ap"] = float(best)
            gap = s["oracle_ap"] - best
            for k in keys:
                s[f"gap_closed_ap_{k}"] = (s[f"ap_{k}"] - best) / gap if gap > 1e-12 else float("nan")
        out.append(s)
    return out


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3f}" if isinstance(x, float)
                                                                              else str(x))


def build_parser():
    from eval.fusion import FUSED_KEYS
    ap = argparse.ArgumentParser(description="Per-scene AP of the fused scores vs the single cues + oracle.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt4d")
    ap.add_argument("--dataset", default="sintel", choices=["sintel"])
    ap.add_argument("--condition", default=None, help="degraded condition (clean fusion fit, never refitted)")
    ap.add_argument("--keys", nargs="+", default=None, choices=FUSED_KEYS,
                    help="fused keys (default: every key the model's fit offers)")
    ap.add_argument("--rank_max_pixels", type=int, default=2_000_000)
    ap.add_argument("--no_loso", action="store_true", help="skip the leave-one-scene-out table / selection")
    ap.add_argument("--recompute_loso", action="store_true", help="recompute the cached LOSO result")
    return ap


def main(argv=None):
    from data.degraded import cache_files, is_degraded, results_dir
    from eval.fusion import LR_KEY, available_keys, get_fusion
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    files = cache_files(root, args.model, args.dataset, args.condition)
    if not files:
        raise SystemExit(f"no {args.model} {args.dataset} caches" + (f" for {args.condition}" if args.condition else ""))
    prep = get_fusion(cfg, args.model, LR_KEY, fit_if_missing=not is_degraded(args.condition))
    if prep is None:
        raise SystemExit(f"no fusion fit for {args.model}: run the clean comparison (or python -m eval.fusion) first")
    keys = args.keys or available_keys(prep["fusion"])
    for k in keys:
        get_fusion(cfg, args.model, k, fit_if_missing=False)        # clear error for a key the fit lacks
    rows = []
    for f in files:
        try:
            rows.append(scene_row(f, args.dataset, cfg, prep, keys, args.rank_max_pixels))
        except Exception as e:                                       # one bad sequence must not stop the rest
            print(f"FAILED {os.path.basename(f)}: {e}")
    if not rows:
        raise SystemExit("no scene evaluated")
    out = results_dir(root, args.condition)
    base = os.path.join(out, f"fusion_compare_{args.dataset}_{args.model}")
    summary = summarize(rows, keys)
    write_csv(rows, base + ".csv")
    write_csv(summary, base + "_summary.csv")
    show = [c for c in ("ap_attention", "ap_geometric", "oracle_ap") if c in summary[0]] + [f"ap_{k}" for k in keys]
    print(f"{'group':18s} {'n':>3s} " + " ".join(f"{c[3:] if c.startswith('ap_') else c:>22s}" for c in show))
    for s in summary:
        print(f"{s['partition'] + (' unseen' if s['unseen_type'] is True else ''):18s} {s['n_scenes']:3d} "
              + " ".join(f"{fmt(s.get(c)):>22s}" for c in show))
    print(f"-> {base}.csv, {base}_summary.csv")
    if args.no_loso:
        return
    from eval.fusion import loso_fusion, print_loso
    doc = loso_fusion(cfg, args.model, recompute=args.recompute_loso, prep=prep)
    print()
    print_loso(doc)
    table = loso_table(doc, rows)
    write_csv(table, base + "_loso.csv")
    print_heldout(table, args.condition)
    print(f"-> {base}_loso.csv")


def loso_table(doc, rows):
    """LOSO summary (train-partition scenes) + the heldout scene means of this run's rows, one row per key."""
    held = [r for r in rows if r["partition"] == "heldout"]
    out = []
    for s in doc["summary"]:
        k = s["key"]
        out.append({**s, "selected": k == doc["selected"],
                    "heldout_ap": nanmean([r.get(f"ap_{k}") for r in held]),
                    "heldout_auroc": nanmean([r.get(f"auroc_{k}") for r in held]),
                    "n_heldout": sum(f"ap_{k}" in r and np.isfinite(r[f"ap_{k}"]) for r in held)})
    return out


def print_heldout(table, condition=None):
    print()
    print("HELDOUT" + (f" ({condition})" if condition else "") + " -- reported only, NOT used for selection")
    print(f"  {'key':24s} {'heldout AP':>11s} {'heldout AUROC':>14s} {'n':>3s}")
    for t in table:
        tag = " (single)" if t["kind"] == "single" else (" <- selected on LOSO" if t["selected"] else "")
        print(f"  {t['key']:24s} {fmt(t['heldout_ap']):>11s} {fmt(t['heldout_auroc']):>14s} {t['n_heldout']:3d}{tag}")


if __name__ == "__main__":
    main()
