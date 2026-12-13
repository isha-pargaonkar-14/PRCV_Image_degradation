"""
Week 4 final evaluation of the degradation-aware masking, on the HELD-OUT split (configs/splits.yaml) across
every degradation type and severity, with the cue ablations (degscore/scorer.py variants: full, rule, -<cue>,
only_<cue>). Unseen degradation types (smoke, haze) are reported separately (unseen column). No GPU.

Sections (--sections; each is skipped with a note when its inputs are missing):
    score       Does the degradation score find degraded pixels? AUROC of each variant: degraded pixels of a
                group (source, type, severity) vs the clean pixels of the same domain (static: RealX3D clean
                captures + outside synthetic patches / frames; dynamic: clean Sintel / TUM + outside their
                patches). Rows per group plus all / seen / unseen.          -> score_auroc.csv
    masks       Does the correction remove degradation false positives without removing motion? For each mask
                spec (--specs) and variant (its tuned tau, scripts/fit_degscore.py), before -> after
                correct_mask:
                    static sequences (every pixel GT-static): FPR
                    Sintel (clean + degraded, GT from data/sintel_masks.py): IoU, miss rate, static FPR
                Per sequence + summary.                                     -> masks.csv, masks_summary.csv
    downstream  Does feeding the corrected mask back into VGGT4D help pose / depth / geometry? Paired per
                sequence: <cache_root>/results/*_vggt4d_<tag>.csv vs *_vggt4d_rerun.csv (eval/run_realx3d_eval.py
                --dataset realx3d / realx3d_synth, eval/run_dynamic_eval.py [--condition c]) for --tags.
                                                                            -> downstream.csv, downstream_summary.csv
Usage (from repo root):
    python -m scripts.final_degradation_eval --paths configs/paths_isha.yaml
    python -m scripts.final_degradation_eval --paths configs/paths_isha.yaml --sections score --partitions train
    python -m scripts.final_degradation_eval --paths configs/paths_isha.yaml --tags da da_noblur
Output: <cache_root>/analysis/final_degradation/ (+ figures/ablation_auroc.png). --partitions train gives the
same tables on the training scenes, for sanity only: report held-out numbers.
"""
import argparse
import glob
import math
import os
import sys
import types

import numpy as np
import yaml

from degscore.data import DATASETS, item_labels, labelled_sequences, load_cues, sample_pixels
from degscore.scorer import load_model
from scripts.degradation_study import NAN, fnum, nanmean, print_table, read_csv, summarize, write_csv

SECTIONS = ("score", "masks", "downstream")
DEFAULT_SPECS = ("vggt4d:dyn_mask_stage1", "easi3r:dynamic_mask_easi3r")
STATIC_SOURCES = ("realx3d", "synthetic_static")
DOWN_METRICS = ("ATE", "RPE_trans", "RPE_rot_deg", "AUC@30", "RRA@15", "RTA@15", "depth_AbsRel",
                "depth_delta<1.25", "geom_Chamfer", "geom_F-score", "static_depth_AbsRel", "dynamic_depth_AbsRel")
HIGHER_IS_BETTER = {"AUC@30", "RRA@15", "RTA@15", "depth_delta<1.25", "geom_F-score"}


def domain(item):
    return "static" if item["source"] in STATIC_SOURCES else "dynamic"


# ----------------------------------------------------------------------------- 1. score
def score_section(cfg, items, doc, args, out_dir):
    from eval.mask import auroc
    rng = np.random.default_rng(args.seed)
    scorers = doc["scorers"]
    pos, neg = {}, {}                        # (variant, group key) -> list of arrays; (variant, domain) -> list
    meta = {}
    for it in items:
        cues = load_cues(it["path"])
        if not cues:
            continue
        try:
            lab = item_labels(it, next(iter(cues.values())).shape)
        except (FileNotFoundError, ValueError) as e:
            print(f"  score {it['name']}: {e}")
            continue
        idx_seed = int(rng.integers(1 << 31))
        for v, sc in scorers.items():
            try:
                s = sc.score(cues)
            except KeyError:
                continue
            f, y = sample_pixels({"s": s}, lab, args.pixels_per_class, np.random.default_rng(idx_seed))
            d = domain(it)
            neg.setdefault((v, d), []).append(f["s"][~y])
            if y.any():
                g = (d, it["source"], it["type"], str(it["severity"]), it["unseen"])
                meta[g] = meta.get(g, set()) | {it["scene"]}
                pos.setdefault((v, g), []).append(f["s"][y])
    if not pos:
        print("  score: no labelled held-out sequences with cue files")
        return []
    rows = []

    def add(v, d, src, typ, sev, unseen, p, n_scenes):
        q = np.concatenate(neg.get((v, d), [np.zeros(0)]))
        p, q = p[np.isfinite(p)], q[np.isfinite(q)]
        a = auroc(np.r_[p, q], np.r_[np.ones(len(p), bool), np.zeros(len(q), bool)]) if len(p) and len(q) else NAN
        rows.append({"variant": v, "domain": d, "source": src, "type": typ, "severity": sev, "unseen": unseen,
                     "n_scenes": n_scenes, "n_pos": len(p), "n_neg": len(q), "auroc": a})

    for v in scorers:
        for g, scenes in sorted(meta.items(), key=lambda t: str(t[0])):
            if (v, g) in pos:
                add(v, *g, np.concatenate(pos[(v, g)]), len(scenes))
        for d in ("static", "dynamic"):
            for label, sel in (("all", None), ("seen", False), ("unseen", True)):
                ps = [np.concatenate(a) for (vv, g), a in pos.items()
                      if vv == v and g[0] == d and (sel is None or g[4] == sel)]
                if ps:
                    add(v, d, "ALL", label, "", sel if sel is not None else "", np.concatenate(ps), NAN)
    write_csv(rows, os.path.join(out_dir, "score_auroc.csv"))
    wide = {}
    for r in rows:
        if r["source"] == "ALL":
            wide.setdefault(r["variant"], {"variant": r["variant"]})[f"{r['domain']}_{r['type']}"] = r["auroc"]
    order = {v: i for i, v in enumerate(scorers)}
    tab = sorted(wide.values(), key=lambda w: order.get(w["variant"], 99))
    print_table(tab, ["variant", "static_all", "static_seen", "static_unseen", "dynamic_all", "dynamic_unseen"],
                "degradation score: AUROC degraded vs clean pixels (cue ablations)")
    plot_ablation(tab, os.path.join(out_dir, "figures"))
    return rows


def plot_ablation(tab, fig_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cols = [c for c in ("static_seen", "static_unseen", "dynamic_all") if any(c in t for t in tab)]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(tab) * len(cols)), 3.4))
    x = np.arange(len(tab))
    for i, c in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * 0.8 / len(cols), [fnum(t.get(c)) for t in tab], 0.8 / len(cols),
               label=c)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xticks(x, [t["variant"] for t in tab], rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC (degraded vs clean pixels)")
    ax.set_title("degradation score cue ablations (held-out)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, "ablation_auroc.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"  -> {p}")


# ----------------------------------------------------------------------------- 2. masks
def mask_rates(flag, dyn=None, valid=None):
    if dyn is None:
        return {"fpr": float(flag.mean())}
    v = valid
    tp = int((flag & dyn & v).sum())
    fp = int((flag & ~dyn & v).sum())
    fn = int((~flag & dyn & v).sum())
    tn = int((~flag & ~dyn & v).sum())
    return {"iou": tp / (tp + fp + fn) if tp + fp + fn else NAN, "miss": fn / (tp + fn) if tp + fn else NAN,
            "fpr": fp / (fp + tn) if fp + tn else NAN}


def masks_section(cfg, items, doc, args, out_dir):
    from degscore.data import correct_mask
    from eval.run_mask_eval import gt_for_cache
    from scripts.degradation_study import Spec, load_thresholds
    root = cfg["cache_root"]
    th = load_thresholds(root)
    gt_args = types.SimpleNamespace(epe_thresh=args.epe_thresh, no_occlusions=args.no_occlusions,
                                    score_key="dyn_mask_stage1")
    rows = []
    for text in args.specs:
        spec = Spec(text, cfg, th)
        if spec.skip:
            print(f"  masks {spec.name}: skipped ({spec.skip})")
            continue
        variants = {v: t[text] for v, t in doc.get("tau", {}).items() if text in t and v in doc["scorers"]}
        if not variants:
            print(f"  masks {text}: no tuned tau (scripts.fit_degscore --specs {text})")
            continue
        for it in items:
            if not (it["source"] in STATIC_SOURCES or it["dataset"] == "sintel"):
                continue
            p = os.path.join(root, spec.model, it["dataset"], it["name"] + ".npz")
            if not os.path.exists(p):
                continue
            try:
                _, flag = spec.load(p)
                if flag is None:
                    break
                cues = load_cues(it["path"])
                gt = (None, None)
                if it["dataset"] == "sintel":
                    with np.load(p, allow_pickle=False) as z:
                        gt = gt_for_cache(z, "sintel", cfg, gt_args, shape=flag.shape)
            except (KeyError, ValueError, FileNotFoundError) as e:
                print(f"  masks {text} {it['name']}: {e}")
                continue
            before = mask_rates(flag, *gt)
            for v, tau in variants.items():
                try:
                    deg = doc["scorers"][v].score(cues)
                except KeyError:
                    continue
                after = mask_rates(correct_mask(flag, deg, tau), *gt)
                r = {"spec": spec.label, "variant": v, "tau": tau, "dataset": it["dataset"], "source": it["source"],
                     "type": it["type"], "severity": it["severity"], "mode": it["mode"], "unseen": it["unseen"],
                     "degraded": it["label"] != 0, "scene": it["scene"], "condition": it["condition"],
                     "partition": it["partition"]}
                for k in before:
                    r[f"{k}_before"], r[f"{k}_after"] = before[k], after[k]
                    r[f"{k}_delta"] = after[k] - before[k]
                rows.append(r)
    if not rows:
        print("  masks: no sequences (mask caches + cue files + tuned tau needed)")
        return []
    write_csv(rows, os.path.join(out_dir, "masks.csv"))
    summ = summarize(rows, ("spec", "variant", "dataset", "source", "degraded", "type", "severity", "unseen"),
                     ("fpr_before", "fpr_after", "fpr_delta", "iou_before", "iou_after", "miss_before", "miss_after"))
    write_csv(summ, os.path.join(out_dir, "masks_summary.csv"))
    over = summarize(rows, ("spec", "variant", "dataset", "degraded", "unseen"),
                     ("fpr_before", "fpr_after", "iou_before", "iou_after", "miss_before", "miss_after"))
    write_csv(over, os.path.join(out_dir, "masks_overall.csv"))
    print_table([s for s in over if s["variant"] in ("full", "rule")],
                ["spec", "variant", "dataset", "degraded", "unseen", "n", "fpr_before_mean", "fpr_after_mean",
                 "iou_before_mean", "iou_after_mean", "miss_before_mean", "miss_after_mean"],
                "motion masks before -> after degradation correction (held-out)")
    return rows


# ----------------------------------------------------------------------------- 3. downstream
def result_tables(root, model):
    """{(table kind, key tuple): row} from the eval CSVs of one model folder."""
    out = {}
    res = os.path.join(root, "results")
    for ds in ("realx3d", "realx3d_synth"):
        p = os.path.join(res, f"{ds}_{model}.csv")
        if os.path.exists(p):
            for r in read_csv(p):
                out[(ds, r["condition"], r["scene"], r.get("split", ""))] = r
    for p in glob.glob(os.path.join(res, "**", f"dynamic_*_{model}.csv"), recursive=True):
        for r in read_csv(p):
            out[(r["dataset"], r.get("condition", ""), r["scene"], "")] = r
    return out


def downstream_section(cfg, args, out_dir):
    from data.splits import is_unseen_degradation, partition
    from degscore.data import split_dataset
    from degrade import parse_condition
    root = cfg["cache_root"]
    base = result_tables(root, "vggt4d_rerun")
    if not base:
        print("  downstream: no results/*_vggt4d_rerun.csv (run/cache_vggt4d_corrected.py, then the eval scripts "
              "with --model vggt4d_rerun / vggt4d_<tag>)")
        return []
    rows = []
    for tag in args.tags:
        corr = result_tables(root, f"vggt4d_{tag}")
        if not corr:
            print(f"  downstream: no results for vggt4d_{tag}")
            continue
        for key in sorted(set(base) & set(corr)):
            ds, cond, scene, split = key
            part = partition(split_dataset(ds), scene)
            if args.partitions and part not in args.partitions:
                continue
            b, c = base[key], corr[key]
            if ds == "realx3d":
                typ, unseen = cond, is_unseen_degradation("realx3d", cond)
                sev = "clean" if split == "val" else ""
            elif ds == "realx3d_synth":
                typ, sev = b.get("synth_type", ""), b.get("synth_severity", "")
                unseen = is_unseen_degradation("synthetic", typ)
            else:
                _, typ, sev = parse_condition(cond) if cond and "__" in cond else (None, "clean", 0)
                unseen = bool(typ) and is_unseen_degradation("synthetic", typ)
            for m in DOWN_METRICS:
                vb, vc = fnum(b.get(m)), fnum(c.get(m))
                if math.isnan(vb) or math.isnan(vc):
                    continue
                better = vc > vb if m in HIGHER_IS_BETTER else vc < vb
                rows.append({"tag": tag, "dataset": ds, "condition": cond, "scene": scene, "split": split,
                             "type": typ, "severity": sev, "unseen": unseen, "partition": part, "metric": m,
                             "baseline": vb, "corrected": vc, "delta": vc - vb, "better": better,
                             "same": vc == vb})
    if not rows:
        print("  downstream: no paired sequences in the chosen partitions")
        return []
    write_csv(rows, os.path.join(out_dir, "downstream.csv"))
    summ = summarize(rows, ("tag", "dataset", "type", "severity", "unseen", "metric"),
                     ("baseline", "corrected", "delta"),
                     extra=lambda rs: {"frac_better": nanmean([float(r["better"]) for r in rs if not r["same"]]),
                                       "frac_unchanged": nanmean([float(r["same"]) for r in rs])})
    write_csv(summ, os.path.join(out_dir, "downstream_summary.csv"))
    over = summarize(rows, ("tag", "dataset", "unseen", "metric"), ("baseline", "corrected", "delta"),
                     extra=lambda rs: {"frac_better": nanmean([float(r["better"]) for r in rs if not r["same"]])})
    print_table([s for s in over if s["metric"] in ("ATE", "AUC@30", "depth_AbsRel", "geom_Chamfer")],
                ["tag", "dataset", "unseen", "metric", "n", "baseline_median", "corrected_median", "delta_median",
                 "frac_better"], "VGGT4D with the corrected mask vs its own mask (paired, median over sequences)")
    return rows


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Final held-out evaluation of degradation-aware masking + ablations.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    ap.add_argument("--partitions", nargs="+", default=["heldout"], help="heldout (report) | train (sanity)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS))
    ap.add_argument("--tags", nargs="+", default=["da"], help="vggt4d_<tag> folders to compare with vggt4d_rerun")
    ap.add_argument("--pixels_per_class", type=int, default=5000, help="score section, per sequence and label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epe_thresh", type=float, default=None)
    ap.add_argument("--no_occlusions", action="store_true")
    ap.add_argument("--out_dir", default=None, help="default <cache_root>/analysis/final_degradation")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    out_dir = args.out_dir or os.path.join(root, "analysis", "final_degradation")
    print(f"partitions: {', '.join(args.partitions)}")
    if "heldout" not in args.partitions:
        print("  NOTE: not the held-out split - sanity numbers only, do not report")
    done = {}
    need_model = {"score", "masks"} & set(args.sections)
    doc = items = None
    if need_model:
        try:
            doc = load_model(root)
        except FileNotFoundError as e:
            print(f"  {e}")
        items = labelled_sequences(root, args.datasets, partitions=tuple(args.partitions), include_unseen=True)
        print(f"  {len(items)} labelled sequences with cue files")
    for sec in args.sections:
        print(f"\n=== {sec} ===")
        if sec == "downstream":
            done[sec] = downstream_section(cfg, args, out_dir)
        elif doc is None:
            print(f"  {sec}: needs the fitted model (python -m scripts.fit_degscore)")
        elif sec == "score":
            done[sec] = score_section(cfg, items, doc, args, out_dir)
        else:
            done[sec] = masks_section(cfg, items, doc, args, out_dir)
    return done if any(done.values()) else None


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
