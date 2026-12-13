"""
Fixed vs degradation-aware (adaptive) threshold across score keys (Week 4, missed motion): for every
model:score_key spec, the clean / degraded Sintel mask evaluations at the clean fixed threshold t0 and at the
adaptive t0 * g(d) (eval/adaptive_threshold.py), side by side - miss rate, FPR, IoU per degradation type and
severity, train / heldout partition, static scenes, the unseen type (haze) separately. Includes fused_lr_deg
(eval/fusion.py --include_degraded: the regression that SEES the degradation score), the learned alternative to
adapting the threshold, at its fixed and (if fitted) its adaptive threshold.

Usage (from repo root):
    python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml                 # what exists
    python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml --run_missing   # + mask evals
    python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml --list_commands
    python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml \
        --specs vggt4d:vggt4d_global easi3r:easi3r_global --conditions dynamic__motion_blur_3

Prerequisites per spec (missing ones are listed with the exact command, in order):
    fused_lr_deg      python -m eval.fusion --model vggt4d --include_degraded          (fit, train-only)
    clean threshold   python -m scripts.tune_mask_threshold --model <m> --score_key <k> (thresholds.json)
    adaptive fit      python -m eval.adaptive_threshold --model <m> --score_key <k>     (thresholds_adaptive.json)
    mask CSVs         python -m eval.run_mask_eval ... [--condition <c>] [--adaptive_threshold]
                      (--run_missing runs these; the fits and the tuning are never run implicitly)
A spec without an adaptive fit is reported at its fixed threshold only.

Specs (--specs, default DEFAULT_SPECS): vggt4d:vggt4d_global, vggt4d:fused_rule_mean, vggt4d:fused_lr_deg,
easi3r:easi3r_global. Conditions: every degraded dynamic condition found (scripts/degradation_motion.py
discover_conditions) or --conditions. Paired scenes only (a scene enters a cell if it is in every CSV of it).

Outputs (<cache_root>/results/):
    adaptive_threshold_compare.md     per group (train / heldout / static): one table per metric (miss_rate, fpr,
                                      iou), rows = spec x {fixed, adaptive}, columns = clean, then the seen types
                                      pooled per severity, then the unseen type per severity; then per spec the
                                      per-type tables of scripts/degradation_motion.py --adaptive_threshold
    adaptive_threshold_compare.csv    the side-by-side rows (scripts.degradation_motion.fixed_vs_adaptive) of
                                      every spec (spec column); _scenes.csv per scene
Deterministic. Lazy imports.
"""
import argparse
import math
import os

import yaml

DEFAULT_SPECS = ("vggt4d:vggt4d_global", "vggt4d:fused_rule_mean", "vggt4d:fused_lr_deg", "easi3r:easi3r_global")
METRICS = (("miss_rate", 3), ("fpr", 4), ("iou", 3))


def parse_specs(items):
    out = []
    for it in items:
        m, sep, k = it.partition(":")
        if not sep or not m or not k:
            raise SystemExit(f"--specs takes MODEL:SCORE_KEY, got {it!r}")
        out.append((m, k))
    return out


def prerequisites(cfg, paths, model, key, notes):
    """-> (t0 or None, has adaptive fit); missing fits / thresholds become notes with their commands."""
    from eval.adaptive_threshold import get_entry
    from eval.run_mask_eval import clean_threshold, load_thresholds
    root = cfg["cache_root"]
    if key == "fused_lr_deg":
        from eval.fusion import load_fusion
        try:
            fit = load_fusion(root, model)
        except Exception:
            fit = None
        if not fit or not fit.get("lr", {}).get(key) or not fit.get("include_degraded"):
            notes.append(f"{model}:{key}: not fitted with degraded train sequences - "
                         f"`python -m eval.fusion --paths {paths} --model {model} --include_degraded`")
    t = clean_threshold(load_thresholds(root), model, key)
    if t is None:
        notes.append(f"{model}:{key}: no clean threshold - `python -m scripts.tune_mask_threshold --paths {paths} "
                     f"--model {model} --score_key {key}`")
        return None, False
    ad = get_entry(root, model, key) is not None
    if not ad:
        notes.append(f"{model}:{key}: no adaptive fit (fixed threshold only) - `python -m eval.adaptive_threshold "
                     f"--paths {paths} --model {model} --score_key {key}`")
    return t, ad


def plan(cfg, paths, specs, conds, notes):
    """Missing mask CSVs (path, module, argv) whose caches exist, fixed and (if fitted) adaptive, clean first."""
    from scripts.degradation_motion import has_caches, mask_csv_path, mask_eval_argv
    root, todo, ready = cfg["cache_root"], [], {}
    for model, key in specs:
        t, ad = prerequisites(cfg, paths, model, key, notes)
        ready[(model, key)] = (t, ad)
        if t is None:
            continue
        for adaptive in [False] + ([True] if ad else []):
            for c in [None] + [i["condition"] for i in conds]:
                p = mask_csv_path(root, model, key, t, c, adaptive)
                if not os.path.exists(p) and has_caches(root, model, "sintel", c):
                    todo.append((p, "eval.run_mask_eval", mask_eval_argv(paths, model, key, t, c, adaptive)))
    return todo, ready


def fixed_only(root, model, key, t, conds, static_scenes):
    """Fixed-threshold rows in the side-by-side layout (adaptive columns NaN) for a spec without a fit."""
    import types
    from scripts import degradation_motion as dm
    fixed = dm.load_mask_csvs(root, model, key, t, conds)
    if fixed is None:
        return [], []
    static = dm.static_scene_set(fixed[0], types.SimpleNamespace(static_scenes=static_scenes), [])
    agg, scenes = dm.fixed_vs_adaptive(model, key, t, conds, fixed, fixed, static)
    for r in agg + scenes:
        for m in dm.FVA_METRICS:
            r[f"clean_{m}_adaptive"] = r[f"deg_{m}_adaptive"] = r[f"gain_{m}"] = float("nan")
        r["recovered_miss_rate"] = float("nan")
    return agg, scenes


def collect(cfg, specs, ready, conds, static_scenes, notes):
    from scripts import degradation_motion as dm
    root = cfg["cache_root"]
    agg, scenes = [], []
    for model, key in specs:
        t, ad = ready[(model, key)]
        if t is None:
            continue
        if ad:
            a, s, _ = dm.fixed_vs_adaptive_for(root, model, key, conds, static_scenes, notes)
        else:
            a, s = fixed_only(root, model, key, t, conds, static_scenes)
        spec = f"{model}:{key}"
        agg += [{"spec": spec, "has_adaptive": ad, **r} for r in a]
        scenes += [{"spec": spec, "has_adaptive": ad, **r} for r in s]
    return agg, scenes


def summary_tables(agg, specs):
    """Per group x metric: rows = spec x threshold mode; columns clean, seen s1..s5, unseen s1..s5."""
    from scripts.degradation_motion import PARTITIONS, fv
    from scripts.motion_analysis import md_table
    out = []
    pooled = [r for r in agg if str(r["type"]).startswith("all")]
    for g in PARTITIONS + ("static",):
        rows_g = [r for r in pooled if r["group"] == g]
        if not rows_g:
            continue
        out += [f"## {'Static scenes (no GT motion)' if g == 'static' else f'{g} partition, moving scenes'}", ""]
        cols = [(typ, sev) for typ in ("all seen", "all unseen")
                for sev in sorted({r["severity"] for r in rows_g if r["type"] == typ})]
        for m, nd in METRICS:
            if g == "static" and m != "fpr":
                continue
            hdr = ["spec", "threshold", "clean"] + [f"{'seen' if t == 'all seen' else 'unseen'} s{s}" for t, s in cols]
            body = []
            for model, key in specs:
                spec = f"{model}:{key}"
                sub = {(r["type"], r["severity"]): r for r in rows_g if r["spec"] == spec}
                if not sub:
                    continue
                for mode in ("fixed", "adaptive"):
                    first = next(iter(sub.values()))
                    if mode == "adaptive" and not first["has_adaptive"]:
                        continue
                    body.append([f"`{spec}`", mode, fv(first[f"clean_{m}_{mode}"], nd)]
                                + [fv(sub[c][f"deg_{m}_{mode}"], nd) if c in sub else "–" for c in cols])
            if body:
                out += [f"**{m}** (pooled over the conditions of each severity; seen / unseen types)", "",
                        md_table(hdr, body), ""]
    return out


def render(agg, specs, conds, todo, notes, cache_root):
    from eval.adaptive_threshold import describe, get_entry
    from scripts.degradation_motion import command, fva_section
    out = ["# Fixed vs adaptive motion threshold (Week 4)", "",
           "Week 3: under degradation the motion scores shrink, so the clean threshold misses motion while AUROC "
           "barely changes (calibration). The adaptive threshold t0 * g(d) lowers the threshold where Isha's "
           "degradation score d is high (eval/adaptive_threshold.py, fitted on train-partition Sintel, clean + "
           "seen degraded types, min miss rate s.t. static-scene FPR <= 0.1). `fused_lr_deg` is the learned "
           "alternative: the degradation score as a regression feature (eval.fusion --include_degraded). "
           "Heldout scenes and the unseen type (haze) were never used for any fit.", "",
           "Conditions: " + (", ".join(f"`{i['condition']}`" for i in conds) or "none found"), ""]
    fits = []
    for model, key in specs:
        e = get_entry(cache_root, model, key)
        if e:
            fits.append(f"- `{model}:{key}`: {describe(e)}" + ("" if e.get("feasible", True) else " (infeasible: k=0)")
                        + f"; train fit: miss {e['fixed']['miss_rate']:.3f} → {e['fit']['miss_rate']:.3f}, static "
                          f"FPR {e['fixed']['static_fpr']:.4f} → {e['fit']['static_fpr']:.4f}")
    if fits:
        out += ["## Adaptive fits", ""] + fits + [""]
    out += summary_tables(agg, specs)
    for model, key in specs:
        rows = [r for r in agg if r["spec"] == f"{model}:{key}" and r["has_adaptive"]]
        if rows:
            out += fva_section(model, rows)
    if todo:
        out += ["## Missing inputs", "", "Run these (or rerun with `--run_missing`), then this script again:", "",
                "```bash"] + [command(m, a) for _, m, a in todo] + ["```", ""]
    if notes:
        out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", required=True)
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS), metavar="MODEL:KEY")
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--static_scenes", nargs="+", default=None,
                    help="default scripts.degradation_motion.STATIC_SCENES")
    ap.add_argument("--run_missing", action="store_true", help="run the missing mask evaluations (not the fits)")
    ap.add_argument("--list_commands", action="store_true")
    return ap


def main(argv=None):
    from eval.run_mask_eval import write_csv
    from scripts import degradation_motion as dm
    args = build_parser().parse_args(argv)
    specs = parse_specs(args.specs)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    static_scenes = args.static_scenes or list(dm.STATIC_SCENES)
    if args.conditions:
        conds = [dm.parse_degraded(c) for c in args.conditions]
        if any(c is None for c in conds):
            raise SystemExit("--conditions: degraded dynamic conditions only (dynamic__<type>_<severity>[__<mode>])")
        conds.sort(key=dm.condition_order)
    else:
        conds = dm.discover_conditions(root, sorted({m for m, _ in specs}), ["sintel"])
    notes = []
    todo, ready = plan(cfg, args.paths, specs, conds, notes)
    if args.list_commands:
        for n in notes:
            print("# " + n)
        for _, m, a in todo:
            print(dm.command(m, a))
        return
    if todo and args.run_missing:
        failed = dm.run_missing(todo)
        notes += [f"eval failed: {dm.command(m, a)} ({e})" for _, m, a, e in failed]
        todo, ready = plan(cfg, args.paths, specs, conds, [])
    agg, scenes = collect(cfg, specs, ready, conds, static_scenes, notes)
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    if agg:
        write_csv(agg, os.path.join(out_dir, "adaptive_threshold_compare.csv"))
        write_csv(scenes, os.path.join(out_dir, "adaptive_threshold_compare_scenes.csv"))
    md = os.path.join(out_dir, "adaptive_threshold_compare.md")
    with open(md, "w") as fh:
        fh.write(render(agg, specs, conds, todo, notes, root))
    for r in agg:
        if r["type"] == "all seen" and r["group"] == "train" and math.isfinite(r["deg_miss_rate_fixed"]):
            print(f"{r['spec']:28s} s{r['severity']} train miss {r['deg_miss_rate_fixed']:.3f} -> "
                  f"{r['deg_miss_rate_adaptive']:.3f}")
    print(f"{len(agg)} rows, {len(todo)} missing evaluations -> {md}")


if __name__ == "__main__":
    main()
