"""
Pick one motion-mask threshold per (model, score_key) on TRAIN-partition scenes, then evaluate every
scene (train + held-out) at it.

Usage (from repo root):
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key dynamic_score_unnorm
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global \
        --condition dynamic__jpeg_3        # lite degraded VGGT4D caches, clean scale + thresholds
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_unnorm  # deprecated
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --static_datasets none --rule max_iou
    python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global \
        --condition dynamic__haze_3        # degraded caches at the CLEAN thresholds (no tuning)

Which scenes tune: only sequences data.splits.use_for_tuning accepts (partition "train" and a seen
degradation type; eval/run_mask_eval.py split_columns). Held-out and unseen-type sequences are only
evaluated, after the threshold is fixed: the candidate grid, the objective and the constraint are
computed from tuning sequences alone (select_thresholds never receives the others).

Inputs: <cache_root>/<model>/<dataset>/*.npz (--dataset, default sintel: GT motion masks from
data/sintel_masks.py) plus the static datasets (--static_datasets, default: realx3d when
<cache_root>/<model>/realx3d exists; every RealX3D pixel is GT-static). --score_key is any float cache
field or a derived key (eval/mask_scores.py: easi3r_global, vggt4d_global; vggt4d_unnorm is
deprecated). Binary masks have nothing to tune.

Rules (both always reported in threshold_summary.csv; --rule picks the one that is saved, default
fpr_constrained):
    max_iou        threshold maximising the mean over tuning --dataset sequences WITH GT motion (not
                   static scenes, see below) of the sequence IoU (counts pooled over the sequence's frames;
                   NaN-skipping). Static scenes are left out because their IoU is 0 whenever anything is
                   flagged and undefined otherwise; they enter through the static-scene FPR instead.
    fpr_constrained  the best mean IoU among thresholds whose static-scene FPR <= --max_static_fpr (0.1)
                   on tuning static sequences; NaN if there are none or no threshold satisfies it (then
                   --rule fpr_constrained stops with an error before writing anything: add static scenes
                   or pass --rule max_iou)
Why fpr_constrained is the default: on Sintel's moving scenes flagging EVERY pixel already scores a mean
IoU of ~0.26, so max_iou can be degenerate (real Easi3R easi3r_global: threshold 0.0, FPR 0.93-0.97).
Compare every IoU against the all_dynamic baseline rows of threshold_summary.csv. A warning is raised
when the saved threshold flags more than --warn_flagged_frac (0.8) of the valid pixels of the tuning
--dataset sequences (train_flagged_frac in threshold_tuning.json, for both rules), and when its train
mean IoU does not beat all_dynamic's (all_dynamic_train_mean_iou in threshold_tuning.json).
Static scenes: every --static_datasets sequence, plus --dataset sequences whose GT-dynamic fraction of
valid pixels is <= --static_max_dyn_frac (default 0.001: "fully static" Sintel scenes up to GT noise).
static-scene FPR = FP / (FP + TN) pooled over the static sequences.
Candidates: --n_thresh quantiles of a seeded sample (--sample_per_seq valid pixels per tuning sequence)
of the tuning scores; counts at all candidates come from one pass over each sequence (eval/mask.py
threshold_counts), and every sequence is loaded exactly once and freed before the next.

Degraded conditions (--condition, data/degraded.py): nothing is tuned. The degraded caches
<cache_root>/<model>/<dataset>/<scene>__<condition>.npz are evaluated at both clean thresholds of
threshold_tuning.json (and the clean max_static_fpr / static_max_dyn_frac; --rule defaults to the clean run's
saved rule), and the __tuned.csv + threshold_summary.csv (with condition and threshold_source=clean columns)
go to <cache_root>/results/<condition>/. thresholds.json / threshold_tuning.json are not written. Static
scenes are the condition's near-static Sintel sequences (RealX3D has no synthetic conditions). Without
--condition, degraded caches are never read (clean caches only).

Outputs (<cache_root>/results/):
    thresholds.json        {"<model>": {"<score_key>": threshold}} - merged: other models / keys are kept
                           (read by scripts/mask_figures.py); the --rule threshold
    threshold_tuning.json  {"<model>": {"<score_key>": {"rule": the saved rule, both thresholds,
                           objective values, train_flagged_frac, the tuning sequences, the static
                           sequences, the candidate grid size, ...}}} (merged)
    masks_<dataset>_<model>__<score_key>__tuned.csv   per-frame + per-sequence rows at the --rule
                           threshold, same columns as eval/run_mask_eval.py (+ threshold_rule), so
                           scripts/motion_analysis.py picks them up like other per-scene mask CSVs
    threshold_summary.csv  one row per (model, score_key, dataset, partition, unseen_type, rule): the
                           partition rows use seen degradation types only (unseen_type=False); unseen
                           types get their own rows. rule is max_iou, fpr_constrained, or all_dynamic:
                           the trivial baseline that flags every valid pixel (threshold NaN, fpr 1,
                           miss_rate 0, flagged_frac 1, iou = GT-dynamic fraction; ap = prevalence and
                           auroc 0.5, what a constant score gets). selected = the rule is --rule.
                           Columns: threshold, n_sequences, flagged_frac (pooled n_pred_dyn / n_valid), iou_mean (the
                           tuning objective on that group: mean sequence IoU over non-static scenes), iou / fpr / miss_rate (pooled counts),
                           ap / auroc (pooled sample, --pool_frac), ap_seq_mean / auroc_seq_mean,
                           static_fpr + n_static_sequences, n_tuning_sequences. Rows for the same
                           (model, score_key) are replaced on re-runs, others kept.
"""
import argparse
import csv
import datetime
import json
import os
import warnings

import numpy as np
import yaml

from data.degraded import cache_files, is_degraded, results_dir as condition_results_dir
from eval.mask import COUNTS, RankPool, summarize_counts, threshold_counts
from eval.mask_scores import DERIVED_KEYS, has_score, load_score, needs_scale, prepare_score
from eval.run_mask_eval import (DEFAULT_SCORE_KEY, add_rank_args, as_score, build_rows, gt_for_cache,
                                sequence_rank, split_columns, write_csv)

RULES = ("max_iou", "fpr_constrained")
DEFAULT_RULE = "fpr_constrained"
BASELINE = "all_dynamic"                 # trivial baseline row: every valid pixel flagged
SUMMARY_NAME = "threshold_summary.csv"


# ----------------------------------------------------------------------------- inputs
def results_dir(cfg):
    return os.path.join(cfg["cache_root"], "results")


def list_sequences(cfg, model, dataset, condition=None):
    """-> [{path, dataset, scene, condition, partition, unseen_type, tune}] (metadata only). Clean caches
    only, or exactly the <scene>__<condition>.npz caches of a degraded condition."""
    out = []
    for f in cache_files(cfg["cache_root"], model, dataset, condition):
        try:
            with np.load(f, allow_pickle=False) as z:
                scene = str(z["scene"])
                cond = str(z["condition"]) if "condition" in z.files else ""
        except Exception as e:
            print(f"FAILED {os.path.basename(f)}: {e}")
            continue
        s = split_columns(dataset, scene, cond)
        out.append({"path": f, "dataset": dataset, "scene": scene, "condition": cond, **s,
                    "tune": s["partition"] == "train" and not s["unseen_type"]})
    return out


def read_score(path, score_key, prepared):
    with np.load(path, allow_pickle=False) as z:
        if not has_score(z, score_key):
            if score_key in DERIVED_KEYS:
                load_score(z, score_key, prepared)               # raises the specific error
            raise KeyError(f"no {score_key} in cache")
        score, binary = as_score(load_score(z, score_key, prepared), score_key)
    if binary:
        raise ValueError(f"{score_key} is a binary mask: nothing to tune")
    return score.astype(np.float32, copy=False)


def candidate_thresholds(seqs, args, prepared):
    """Quantile grid from a seeded sample of TUNING sequences' scores only."""
    rng = np.random.default_rng(0)
    samples = []
    for q in seqs:
        if not q["tune"]:
            continue
        try:
            s = read_score(q["path"], args.score_key, prepared)
        except Exception as e:
            print(f"FAILED {os.path.basename(q['path'])}: {e}")
            continue
        s = s[np.isfinite(s)]
        if s.size > args.sample_per_seq:
            s = rng.choice(s, args.sample_per_seq, replace=False)
        samples.append(s.astype(np.float64))
        del s
    if not samples:
        raise RuntimeError("no tuning (train-partition, seen-type) sequences with a usable score")
    x = np.concatenate(samples)
    return np.unique(np.quantile(x, np.linspace(0, 1, args.n_thresh)))


# ----------------------------------------------------------------------------- one pass per sequence
def evaluate_sequences(seqs, cands, args, cfg, prepared, pools):
    """Load each sequence once: per-frame counts at every candidate, AP / AUROC. -> list of records."""
    recs = []
    for q in seqs:
        try:
            score = read_score(q["path"], args.score_key, prepared)
            with np.load(q["path"], allow_pickle=False) as z:
                gt, valid = gt_for_cache(z, q["dataset"], cfg, args, shape=score.shape)
                names = [str(n) for n in z["frame_names"]]
        except Exception as e:                                   # one bad sequence shouldn't kill the run
            print(f"FAILED {os.path.basename(q['path'])}: {e}")
            continue
        counts = threshold_counts(score, gt, valid, cands)
        rank = sequence_rank(score, gt, valid, False, args, pools.get(q["dataset"]),
                             (q["partition"], q["unseen_type"]))
        del score, gt, valid
        n_valid, n_dyn = int(counts["n_valid"][:, 0].sum()), int(counts["n_gt_dyn"][:, 0].sum())
        static = q["dataset"] != args.dataset or (n_valid > 0 and n_dyn / n_valid <= args.static_max_dyn_frac)
        recs.append({**q, "names": names, "counts": counts, "rank": rank, "static": bool(static),
                     "main": q["dataset"] == args.dataset})
    return recs


def seq_iou(counts):
    """(S, K) counts -> (K,) IoU of the sequence (pooled over frames), NaN where undefined."""
    tp, fp, fn = (counts[k].sum(0).astype(np.float64) for k in ("tp", "fp", "fn"))
    den = tp + fp + fn
    return np.divide(tp, den, out=np.full_like(tp, np.nan), where=den > 0)


def pooled_fpr(recs):
    """(K,) FPR pooled over the given records (NaN if they have no GT-static pixels)."""
    if not recs:
        return None
    fp = sum(r["counts"]["fp"].sum(0) for r in recs).astype(np.float64)
    neg = sum(r["counts"]["n_gt_static"].sum(0) for r in recs).astype(np.float64)
    return np.divide(fp, neg, out=np.full_like(fp, np.nan), where=neg > 0)


def seq_all_dynamic_iou(counts):
    """IoU of the sequence when every valid pixel is flagged: n_gt_dyn / n_valid (NaN if no valid)."""
    nd, nv = int(counts["n_gt_dyn"][:, 0].sum()), int(counts["n_valid"][:, 0].sum())
    return nd / nv if nv else float("nan")


def flagged_fraction(recs):
    """(K,) fraction of valid pixels flagged (n_pred_dyn / n_valid) pooled over recs (None if empty)."""
    if not recs:
        return None
    pred = sum(r["counts"]["n_pred_dyn"].sum(0) for r in recs).astype(np.float64)
    nv = sum(r["counts"]["n_valid"].sum(0) for r in recs).astype(np.float64)
    return np.divide(pred, nv, out=np.full_like(pred, np.nan), where=nv > 0)


def nanmean_rows(a):
    a = np.asarray(a, np.float64)
    ok = np.isfinite(a)
    n = ok.sum(0)
    return np.divide(np.where(ok, a, 0).sum(0), n, out=np.full(a.shape[1], np.nan), where=n > 0)


def select_thresholds(recs, cands, max_static_fpr=0.1):
    """Choose thresholds from TUNING records only (r["tune"]). -> dict with both rules.

    max_iou: argmax of the mean sequence IoU over tuning main-dataset records with GT motion
    (r["static"] False; lowest threshold on ties).
    fpr_constrained: the same among candidates with pooled static FPR <= max_static_fpr on tuning
    static records (NaN if none).
    train_flagged_frac (both rules): pooled flagged fraction over the tuning main-dataset records
    (moving and static scenes)."""
    tune = [r for r in recs if r["tune"]]
    main = [r for r in tune if r["main"] and not r["static"]]
    if not main:
        raise RuntimeError("no tuning sequences with GT motion")
    iou = nanmean_rows([seq_iou(r["counts"]) for r in main])
    if not np.isfinite(iou).any():
        raise RuntimeError("IoU undefined on every tuning sequence")
    k = int(np.nanargmax(iou))
    static = [r for r in tune if r["static"]]
    sfpr = pooled_fpr(static)
    flag = flagged_fraction([r for r in tune if r["main"]])
    out = {"max_iou": {"threshold": float(cands[k]), "train_mean_iou": float(iou[k]),
                       "train_static_fpr": float(sfpr[k]) if sfpr is not None else float("nan"),
                       "train_flagged_frac": float(flag[k])},
           "fpr_constrained": {"threshold": float("nan"), "train_mean_iou": float("nan"),
                               "train_static_fpr": float("nan"), "train_flagged_frac": float("nan"),
                               "max_static_fpr": max_static_fpr},
           "tuning_sequences": sorted(os.path.splitext(os.path.basename(r["path"]))[0] for r in main),
           "static_sequences": sorted(f"{r['dataset']}/{os.path.splitext(os.path.basename(r['path']))[0]}"
                                      for r in static),
           "all_dynamic_train_mean_iou": float(nanmean_rows([[seq_all_dynamic_iou(r["counts"])] for r in main])[0]),
           "n_candidates": int(len(cands)), "_k": {"max_iou": k, "fpr_constrained": None}}
    if sfpr is None:
        warnings.warn("no static tuning sequences: the FPR-constrained threshold is undefined", stacklevel=2)
        return out
    ok = np.isfinite(iou) & (sfpr <= max_static_fpr)
    if ok.any():
        kc = int(np.flatnonzero(ok)[np.argmax(iou[ok])])
        out["fpr_constrained"].update(threshold=float(cands[kc]), train_mean_iou=float(iou[kc]),
                                      train_static_fpr=float(sfpr[kc]), train_flagged_frac=float(flag[kc]))
        out["_k"]["fpr_constrained"] = kc
    else:
        warnings.warn(f"no candidate threshold has static FPR <= {max_static_fpr} on the train scenes",
                      stacklevel=2)
    return out


def warn_if_flags_most(sel, rule, limit=0.8):
    """Warn (and return True) if `rule`'s threshold flags more than `limit` of the tuning scenes' valid
    pixels: a sign the rule picked a near-trivial "everything moves" threshold."""
    f = sel[rule]["train_flagged_frac"]
    if np.isfinite(f) and f > limit:
        warnings.warn(f"{rule} threshold {sel[rule]['threshold']:.4g} flags {f:.1%} of the valid pixels of "
                      f"the tuning scenes (> {limit:.0%}): close to the all_dynamic baseline", stacklevel=2)
        return True
    return False


def warn_if_not_above_baseline(sel, rule):
    """Warn (and return True) if `rule`'s train mean IoU does not beat flagging every pixel."""
    m, b = sel[rule]["train_mean_iou"], sel["all_dynamic_train_mean_iou"]
    if np.isfinite(m) and np.isfinite(b) and m <= b:
        warnings.warn(f"{rule} threshold {sel[rule]['threshold']:.4g}: train mean IoU {m:.3f} does not beat "
                      f"the all_dynamic baseline ({b:.3f})", stacklevel=2)
        return True
    return False


# ----------------------------------------------------------------------------- outputs
def write_json_merged(path, model, score_key, value):
    """{model: {score_key: value}} merged into path; a bare number under model (the old
    {"<model>": threshold} form for dynamic_score) is kept as {"dynamic_score": number}."""
    data = {}
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
    entry = data.get(model)
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        entry = {DEFAULT_SCORE_KEY: float(entry)}
    elif not isinstance(entry, dict):
        entry = {}
    entry[score_key] = value
    data[model] = entry
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def column(counts, k):
    return {name: counts[name][:, k] for name in COUNTS}


def tuned_csv_name(dataset, model, score_key):
    return f"masks_{dataset}_{model}__{score_key}__tuned.csv"


def per_scene_rows(recs, k, thresh, args, dataset, rule):
    rows = []
    for r in recs:
        if r["dataset"] != dataset:
            continue
        per_frame, per_seq = summarize_counts(column(r["counts"], k))
        base = {"dataset": dataset, "model": args.model, "scene": r["scene"], "condition": r["condition"],
                "score_key": args.score_key, "dyn_thresh": thresh,
                "epe_thresh": args.epe_thresh if dataset == "sintel" else float("nan"),
                "threshold_rule": rule}
        rows.extend(build_rows(base, r["names"], per_frame, per_seq, r["rank"],
                               {"partition": r["partition"], "unseen_type": r["unseen_type"]}))
    return rows


def _ratio(num, den):
    return num / den if den else float("nan")


def all_dynamic_counts(counts):
    """(S, K) counts of any threshold -> (S,) counts of the all_dynamic baseline (every valid pixel
    flagged): tp = n_gt_dyn, fp = n_gt_static, fn = tn = 0."""
    nd, ns = counts["n_gt_dyn"][:, 0], counts["n_gt_static"][:, 0]
    z = np.zeros_like(nd)
    return {"n_valid": nd + ns, "n_gt_dyn": nd, "n_gt_static": ns, "n_pred_dyn": nd + ns,
            "tp": nd, "fp": ns, "fn": z, "tn": z}


def group_row(g, cnt, args, ds, key, rule, threshold, n_tune, rank):
    """One threshold_summary.csv row for records g; cnt(r) -> that record's (S,) counts.
    rank(g) -> (ap, auroc, n_rank_pixels, per-sequence aps, per-sequence aurocs)."""
    per = [cnt(r) for r in g]
    c = {n: int(sum(p[n].sum() for p in per)) for n in COUNTS}
    ious = []
    for r, p in zip(g, per):                                        # as the objective: non-static only
        den = int(p["tp"].sum() + p["fp"].sum() + p["fn"].sum())
        if not r["static"] and den:
            ious.append(p["tp"].sum() / den)
    st = [p for r, p in zip(g, per) if r["static"]]
    st_fp, st_neg = sum(int(p["fp"].sum()) for p in st), sum(int(p["n_gt_static"].sum()) for p in st)
    ap, au, n_px, aps, aus = rank(g)
    return {"model": args.model, "score_key": args.score_key, "dataset": ds, "partition": key[0],
            "unseen_type": key[1], "rule": rule, "selected": rule == args.rule, "threshold": threshold,
            "n_sequences": len(g), "n_tuning_sequences": n_tune,
            "flagged_frac": _ratio(c["n_pred_dyn"], c["n_valid"]),
            "iou_mean": float(np.mean(ious)) if ious else float("nan"),
            "iou": _ratio(c["tp"], c["tp"] + c["fp"] + c["fn"]),
            "fpr": _ratio(c["fp"], c["n_gt_static"]), "miss_rate": _ratio(c["fn"], c["n_gt_dyn"]),
            "ap": ap, "auroc": au, "n_rank_pixels": n_px,
            "ap_seq_mean": float(np.mean(aps)) if aps else float("nan"),
            "auroc_seq_mean": float(np.mean(aus)) if aus else float("nan"),
            "static_fpr": _ratio(st_fp, st_neg), "n_static_sequences": len(st),
            "max_static_fpr": args.max_static_fpr, "epe_thresh": args.epe_thresh}


def constant_score_rank(g):
    """AP / AUROC of a constant score (what all_dynamic is): AP = prevalence, AUROC = 0.5, NaN without
    both classes (as eval/mask.py ranking_metrics gives for tied scores). Pooled over all valid pixels."""
    def one(nd, ns):
        return (nd / (nd + ns), 0.5) if nd and ns else (float("nan"), float("nan"))
    nd = [int(r["counts"]["n_gt_dyn"][:, 0].sum()) for r in g]
    ns = [int(r["counts"]["n_gt_static"][:, 0].sum()) for r in g]
    per = [one(a, b) for a, b in zip(nd, ns)]
    ap, au = one(sum(nd), sum(ns))
    return (ap, au, 0, [p[0] for p in per if np.isfinite(p[0])], [p[1] for p in per if np.isfinite(p[1])])


def summary_rows(recs, sel, cands, args, pools):
    """Rows per (dataset, partition, unseen_type): one per rule with a threshold, then all_dynamic."""
    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in recs))
    n_tune = len(sel["tuning_sequences"])

    def score_rank(ds, key):
        def rank(g):
            pool = pools.get(ds)
            ap, au, n_px = pool.metrics(lambda gk: gk == key) if pool is not None \
                else (float("nan"), float("nan"), 0)
            aps = [r["rank"]["ap"] for r in g if np.isfinite(r["rank"]["ap"])]
            aus = [r["rank"]["auroc"] for r in g if np.isfinite(r["rank"]["auroc"])]
            return ap, au, n_px, aps, aus
        return rank

    for ds in datasets:
        sub = [r for r in recs if r["dataset"] == ds]
        for key in sorted({(r["partition"], r["unseen_type"]) for r in sub}):
            g = [r for r in sub if (r["partition"], r["unseen_type"]) == key]
            for rule in RULES:
                k = sel["_k"][rule]
                if k is None:
                    continue
                out.append(group_row(g, lambda r, k=k: column(r["counts"], k), args, ds, key, rule,
                                     float(cands[k]), n_tune, score_rank(ds, key)))
            out.append(group_row(g, lambda r: all_dynamic_counts(r["counts"]), args, ds, key, BASELINE,
                                 float("nan"), n_tune, constant_score_rank))
    return out


def merge_summary(path, rows, model, score_key):
    """Replace this (model, score_key)'s rows in path, keep every other row."""
    old = []
    if os.path.exists(path):
        with open(path) as fh:
            old = [r for r in csv.DictReader(fh) if not (r["model"] == model and r["score_key"] == score_key)]
    all_rows = old + rows
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(all_rows)


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", required=True, help="vggt4d | easi3r | vggt (cache dir name)")
    ap.add_argument("--score_key", default=DEFAULT_SCORE_KEY,
                    help="float cache field or derived key (" + ", ".join(DERIVED_KEYS) + ")")
    ap.add_argument("--dataset", default="sintel", choices=["sintel"], help="dataset with GT motion masks")
    ap.add_argument("--static_datasets", nargs="*", default=None,
                    help="all-static datasets for the static-scene FPR (default: realx3d if cached; "
                         "'none' for none)")
    ap.add_argument("--static_max_dyn_frac", type=float, default=0.001,
                    help="--dataset sequences with at most this GT-dynamic fraction count as static scenes")
    ap.add_argument("--rule", choices=("fpr_constrained", "max_iou"), default=None,
                    help="rule whose threshold is saved to thresholds.json and used for the __tuned.csv "
                         f"(both are reported in threshold_summary.csv). Default {DEFAULT_RULE}; with "
                         "--condition, the rule saved by the clean run")
    ap.add_argument("--condition", default=None,
                    help="degraded condition (e.g. dynamic__haze_3): no tuning; evaluate its caches at the CLEAN "
                         "thresholds from threshold_tuning.json and write to <cache_root>/results/<condition>/")
    ap.add_argument("--max_static_fpr", type=float, default=0.1, help="constraint of the fpr_constrained rule")
    ap.add_argument("--warn_flagged_frac", type=float, default=0.8,
                    help="warn if the saved threshold flags more than this fraction of the tuning scenes' "
                         "valid pixels")
    ap.add_argument("--n_thresh", type=int, default=256, help="candidate thresholds (score quantiles)")
    ap.add_argument("--sample_per_seq", type=int, default=20000,
                    help="scores sampled per tuning sequence to place the candidates")
    ap.add_argument("--epe_thresh", type=float, default=None,
                    help="sintel GT: px at native resolution (default data.sintel_masks.DEFAULT_EPE_THRESH)")
    ap.add_argument("--no_occlusions", action="store_true", help="sintel: keep occluded pixels in GT")
    add_rank_args(ap)
    return ap


def clean_tuning(cfg, model, score_key):
    """The clean run's threshold_tuning.json entry for (model, score_key)."""
    p = os.path.join(results_dir(cfg), "threshold_tuning.json")
    entry = None
    if os.path.exists(p):
        with open(p) as fh:
            entry = (json.load(fh).get(model) or {}).get(score_key)
    if not isinstance(entry, dict):
        raise RuntimeError(f"no clean thresholds for {model} [{score_key}] in {p}: run "
                           f"python -m scripts.tune_mask_threshold --model {model} --score_key {score_key} "
                           "on the clean caches first")
    return entry


def evaluate_condition(args, cfg):
    """--condition: evaluate the degraded caches at the clean thresholds (both rules); nothing is tuned and
    thresholds.json / threshold_tuning.json are not touched. Outputs go to <cache_root>/results/<condition>/:
    the __tuned.csv (at --rule's clean threshold) and threshold_summary.csv (same columns + condition)."""
    entry = clean_tuning(cfg, args.model, args.score_key)
    args.rule = args.rule or entry.get("rule", DEFAULT_RULE)
    rules = [r for r in RULES if np.isfinite(entry.get(r, {}).get("threshold", float("nan")))]
    if args.rule not in rules:
        raise RuntimeError(f"the clean run has no {args.rule} threshold for {args.model} [{args.score_key}]")
    if entry.get("epe_thresh") is not None and float(entry["epe_thresh"]) != float(args.epe_thresh):
        warnings.warn(f"--epe_thresh {args.epe_thresh} differs from the clean run's {entry['epe_thresh']}",
                      stacklevel=2)
    args.max_static_fpr = entry.get("fpr_constrained", {}).get("max_static_fpr", args.max_static_fpr)
    args.static_max_dyn_frac = entry.get("static_max_dyn_frac", args.static_max_dyn_frac)
    cands = np.array([float(entry[r]["threshold"]) for r in rules])
    sel = {"_k": {r: (rules.index(r) if r in rules else None) for r in RULES},
           "tuning_sequences": entry.get("tuning_sequences", [])}

    seqs = list_sequences(cfg, args.model, args.dataset, args.condition)
    print(f"{len(seqs)} sequences of {args.model} [{args.score_key}] in {args.dataset} [{args.condition}], "
          f"clean thresholds: " + ", ".join(f"{r}={cands[i]:.4g}" for i, r in enumerate(rules)))
    if not seqs:
        raise RuntimeError(f"no {args.condition} caches of {args.model} in {args.dataset}")
    prepared = prepare_score(cfg, args.model, args.score_key, args.scale_dataset, False, fit_if_missing=False,
                             percentiles=args.scale_percentiles)
    if prepared is None and needs_scale(args.score_key):
        raise RuntimeError(f"no saved {args.score_key} scale for {args.model}: tune on the clean caches first")
    pools = {} if args.no_rank else {args.dataset: RankPool(args.pool_frac, seed=0)}
    recs = evaluate_sequences(seqs, cands, args, cfg, prepared, pools)
    if not recs:
        raise RuntimeError("no sequence could be evaluated (see FAILED lines)")

    out = condition_results_dir(cfg["cache_root"], args.condition)
    os.makedirs(out, exist_ok=True)
    k = sel["_k"][args.rule]
    p = os.path.join(out, tuned_csv_name(args.dataset, args.model, args.score_key))
    write_csv(per_scene_rows(recs, k, float(cands[k]), args, args.dataset, args.rule), p)
    print(f"per-scene results at the clean {args.rule} threshold {cands[k]:.4g} -> {p}")
    rows = [{**r, "condition": args.condition, "threshold_source": "clean"}
            for r in summary_rows(recs, sel, cands, args, pools)]
    merge_summary(os.path.join(out, SUMMARY_NAME), rows, args.model, args.score_key)
    for r in rows:
        print(f"  {r['rule']:15s} {r['partition']:7s} unseen={r['unseen_type']!s:5s} n={r['n_sequences']:2d} "
              f"IoU(mean)={r['iou_mean']:.3f} FPR={r['fpr']:.4f} miss={r['miss_rate']:.3f} "
              f"flagged={r['flagged_frac']:.3f} AP={r['ap']:.3f} AUROC={r['auroc']:.3f}")
    print(f"{SUMMARY_NAME} -> {out}")
    return rows


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    if is_degraded(args.condition):
        if args.recompute_scale:
            raise SystemExit("--recompute_scale with --condition: fit the scale on the clean caches")
        return evaluate_condition(args, cfg)
    args.rule = args.rule or DEFAULT_RULE
    if args.static_datasets is None:
        args.static_datasets = [d for d in ("realx3d",)
                                if os.path.isdir(os.path.join(cfg["cache_root"], args.model, d))]
    elif args.static_datasets == ["none"]:
        args.static_datasets = []

    seqs = list_sequences(cfg, args.model, args.dataset)
    for d in args.static_datasets:
        seqs += list_sequences(cfg, args.model, d)
    print(f"{len(seqs)} sequences ({sum(q['tune'] for q in seqs)} used for tuning) of {args.model} "
          f"[{args.score_key}] in {[args.dataset] + list(args.static_datasets)}")

    prepared = prepare_score(cfg, args.model, args.score_key, args.scale_dataset, args.recompute_scale,
                             percentiles=args.scale_percentiles)
    cands = candidate_thresholds(seqs, args, prepared)
    pools = {} if args.no_rank else {d: RankPool(args.pool_frac, seed=0)
                                     for d in [args.dataset] + list(args.static_datasets)}
    recs = evaluate_sequences(seqs, cands, args, cfg, prepared, pools)
    sel = select_thresholds(recs, cands, args.max_static_fpr)
    k = sel["_k"][args.rule]
    if k is None:                                                # nothing written: no silent fallback
        raise RuntimeError(
            f"--rule {args.rule}: no threshold (no static tuning scenes, or none with static FPR <= "
            f"{args.max_static_fpr}); max_iou would give {sel['max_iou']['threshold']:.4g} "
            f"(train static FPR {sel['max_iou']['train_static_fpr']:.3f}). Add --static_datasets, raise "
            "--max_static_fpr, or pass --rule max_iou.")
    warn_if_flags_most(sel, args.rule, args.warn_flagged_frac)
    warn_if_not_above_baseline(sel, args.rule)

    out = results_dir(cfg)
    os.makedirs(out, exist_ok=True)
    thresh = sel[args.rule]["threshold"]
    write_json_merged(os.path.join(out, "thresholds.json"), args.model, args.score_key, thresh)
    details = {k: v for k, v in sel.items() if not k.startswith("_")}
    details.update(rule=args.rule, dataset=args.dataset, static_datasets=list(args.static_datasets),
                   static_max_dyn_frac=args.static_max_dyn_frac, epe_thresh=args.epe_thresh,
                   created=datetime.datetime.now().isoformat(timespec="seconds"))
    write_json_merged(os.path.join(out, "threshold_tuning.json"), args.model, args.score_key, details)

    for ds in dict.fromkeys(r["dataset"] for r in recs):
        p = os.path.join(out, tuned_csv_name(ds, args.model, args.score_key))
        write_csv(per_scene_rows(recs, k, thresh, args, ds, args.rule), p)
        print(f"per-scene results at {thresh:.4g} ({args.rule}) -> {p}")
    rows = summary_rows(recs, sel, cands, args, pools)
    merge_summary(os.path.join(out, SUMMARY_NAME), rows, args.model, args.score_key)

    print(f"\nall_dynamic baseline: train mean IoU={sel['all_dynamic_train_mean_iou']:.3f}")
    for rule in RULES:
        c = sel[rule]
        print(f"{rule + ':':16s} threshold={c['threshold']:.4g}  train mean IoU={c['train_mean_iou']:.3f}  "
              f"train static FPR={c['train_static_fpr']:.3f}  flagged={c['train_flagged_frac']:.3f}"
              + ("  <- saved" if rule == args.rule else "")
              + (f"  (static FPR <= {args.max_static_fpr})" if rule == "fpr_constrained" else ""))
    for r in rows:
        if r["dataset"] == args.dataset and r["unseen_type"] is False:
            print(f"  {r['rule']:15s} {r['partition']:7s} n={r['n_sequences']:2d} IoU(mean)={r['iou_mean']:.3f} "
                  f"FPR={r['fpr']:.4f} miss={r['miss_rate']:.3f} flagged={r['flagged_frac']:.3f} "
                  f"AP={r['ap']:.3f} AUROC={r['auroc']:.3f} static FPR={r['static_fpr']:.3f}")
    print(f"thresholds.json, threshold_tuning.json, {SUMMARY_NAME} -> {out}")


if __name__ == "__main__":
    main()
