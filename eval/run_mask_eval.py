"""
Evaluate cached motion masks (dynamic_score) against GT dynamic masks, per frame and per sequence.

Usage (from repo root):
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --dataset sintel
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --dataset realx3d
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --score_key dynamic_score_unnorm --dyn_thresh 0.1
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --score_key dynamic_mask_easi3r
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global --dyn_thresh 0.05
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global --dyn_thresh 0.05
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --condition dynamic__jpeg_3 \
        --score_key vggt4d_global                       # lite degraded caches keep term_*; clean scale + threshold
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_unnorm --dyn_thresh 0   # deprecated
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --condition dynamic__haze_3 \
        --score_key easi3r_global                       # clean threshold read from results/thresholds.json
    python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global \
        --condition dynamic__motion_blur_3 --adaptive_threshold   # t0 * g(degradation), eval/adaptive_threshold.py
Output: <cache_root>/results/masks_<dataset>_<model>[__<score_key>][__t<dyn_thresh>].csv
    --condition <c> (degraded Sintel, data/degraded.py): reads only <cache_root>/<model>/<dataset>/<scene>__<c>.npz
    and writes the same file names to <cache_root>/results/<c>/. Without it only the clean caches (no "__" in
    the name) are read, so degraded caches in the same folder never mix into the clean CSVs. Thresholds are
    not re-tuned: without --dyn_thresh the clean one is read from <cache_root>/results/thresholds.json
    (scripts/tune_mask_threshold.py, {"<model>": {"<score_key>": t}}; an error if it has none for the model
    and score key, unless the field is a binary mask); --dyn_thresh overrides it. Degraded rows get a
    threshold_source column ("thresholds.json", "--dyn_thresh" or "binary"). A derived score's scale
    (easi3r_global, vggt4d_global) must already be fitted on the clean caches.
    the suffixes appear only when they differ from the defaults (dynamic_score, 0.5), so the default name is
    unchanged; binary masks (bool, or 0/1 integer such as VGGT4D's uint8 dyn_mask_stage1 / dyn_mask_refined)
    are used as is and get no __t suffix (dyn_thresh column = NaN).
    --adaptive_threshold (clean or --condition; eval/adaptive_threshold.py): every pixel is thresholded at
    t0 * g(d) with the fit saved in results/thresholds_adaptive.json (t0 = the clean thresholds.json value, which
    must still match the fit's; --dyn_thresh is refused) and d = Isha's degradation score of the sequence
    (<cache_root>/degscore/sintel/<sequence>.npz). The file name gets the suffix __adaptive after __t<t0>
    (masks_sintel_<model>__<key>__t<t0>__adaptive.csv), dyn_thresh = t0, and its rows get threshold_mode
    ("adaptive"; fixed-threshold CSVs keep their columns), threshold_source, adaptive_family, adaptive_k, adaptive_d0, deg_level, deg_mean (mean d
    over the valid pixels) and thresh_mean (mean threshold over them). A sequence without a cue file fails.
    one row per frame (level="frame") and one per sequence (level="sequence"); NaN = undefined
    (e.g. miss_rate on a frame with no GT-dynamic pixels). Columns: see eval/mask.py, plus the
    held-out split columns appended to every row (split_columns below):
        partition    "train" | "heldout"  - data.splits.partition(dataset, scene): tune thresholds on
                                            "train" rows only, report "heldout" rows as held-out results
        unseen_type  bool                 - the degradation is a held-out type (configs/splits.yaml
                                            unseen_degradations: RealX3D smoke, synthetic haze). These
                                            rows are never used for tuning (use_for_tuning is False),
                                            whatever their partition.

Threshold-free metrics (float scores only, NaN for binary masks; eval/mask.py ranking_metrics):
    ap, auroc       sequence rows: on the sequence's valid GT pixels (uniform seeded subsample above
                    --rank_max_pixels; n_rank_pixels = pixels used, rank_sampled = True if subsampled)
                    pooled rows: on a uniform --pool_frac sample of every sequence's valid pixels
                    (eval/mask.py RankPool), so memory stays bounded on all of Sintel. Frame rows: NaN.
    Sequences are loaded one at a time and freed before the next.
Score keys: any stored (S,H,W) field, or a derived key (eval/mask_scores.py): easi3r_global (Easi3R's
    four raw terms, one fixed train-only scale, saved in <cache_root>/results/score_scales.json),
    vggt4d_global (VGGT4D's five raw terms, the same kind of fixed train-only scale, then VGGT4D's
    combination; no per-frame min-max), vggt4d_unnorm (DEPRECATED: the five raw terms combined unscaled;
    the real terms are far outside [0, 1], so its factors change sign and the score is meaningless).

Pooled output: <cache_root>/results/pooled_<same name as above>.csv (separate file, so per-scene
    readers such as scripts/motion_analysis.py never see it; it does not match masks_*). level="pooled",
    scene="": one row over every sequence (partition="all", unseen_type=""), then one per
    (partition, unseen_type) present. Counts are summed over those sequences and iou / fpr / miss_rate
    recomputed from them; ap / auroc on the pooled pixel sample (n_rank_pixels).

Trivial baseline: every row (frame, sequence, pooled) also has iou_all_dynamic = n_gt_dyn / n_valid, the
    IoU of flagging every valid pixel (its fpr is 1, miss_rate 0), so each iou can be read against it
    (on Sintel's moving scenes it is ~0.26 on average). NaN without valid pixels.

GT:
    sintel  : data/sintel_masks.py (GT flow vs. rigid flow from GT depth + poses, --epe_thresh)
    realx3d : static scenes, every valid pixel is GT-static (so only fpr is defined)
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import yaml

from data.degraded import cache_files, is_degraded, results_dir
from data.splits import is_unseen_degradation, partition
from degrade.pipeline import parse_condition
from eval.mask import COUNTS, METRICS, RANK_METRICS, RankPool, mask_metrics, metrics_from_counts, \
    rank_inputs, ranking_metrics
from eval.mask_scores import DEFAULT_PERCENTILES, DEFAULT_SCALE_DATASET, DERIVED_KEYS, has_score, load_score, \
    needs_scale, prepare_score

GT_DATASETS = ("sintel", "realx3d")
DEFAULT_SCORE_KEY = "dynamic_score"
DEFAULT_THRESH = 0.5
THRESHOLDS_FILE = "thresholds.json"
ADAPTIVE_SOURCE = "thresholds_adaptive.json"
ADAPTIVE_SUFFIX = "__adaptive"


def thresholds_path(cache_root):
    """The clean run's tuned thresholds (scripts/tune_mask_threshold.py)."""
    return os.path.join(results_dir(cache_root), THRESHOLDS_FILE)


def load_thresholds(cache_root):
    """<cache_root>/results/thresholds.json -> dict ({} if absent)."""
    p = thresholds_path(cache_root)
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return json.load(fh)


def clean_threshold(thresholds, model, score_key):
    """Threshold of (model, score_key) in a thresholds.json dict, or None. {"<model>": t} (the old form)
    applies to dynamic_score only."""
    entry = thresholds.get(model)
    if isinstance(entry, dict):
        entry = entry.get(score_key)
    elif score_key != DEFAULT_SCORE_KEY:
        entry = None
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return float(entry)
    return None


def stored_binary(files, score_key):
    """True if score_key is a stored bool / integer field of the first readable cache (a mask: no threshold)."""
    if score_key in DERIVED_KEYS:
        return False
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as z:
                if score_key not in z.files:
                    continue
                dt = z[score_key].dtype
                return dt == bool or np.issubdtype(dt, np.integer)
        except Exception:
            continue
    return False


def resolve_threshold(cfg, args, files):
    """Sets args.dyn_thresh; returns its source. Clean: --dyn_thresh or DEFAULT_THRESH. Degraded: --dyn_thresh,
    else the clean thresholds.json entry (SystemExit if it has none and the field is not a binary mask)."""
    if getattr(args, "adaptive_threshold", False):
        if args.dyn_thresh is not None:
            raise SystemExit("--adaptive_threshold reads t0 from thresholds.json: drop --dyn_thresh")
        t = clean_threshold(load_thresholds(cfg["cache_root"]), args.model, args.score_key)
        if t is None:
            raise SystemExit(f"--adaptive_threshold: no clean threshold for {args.model} / {args.score_key} in "
                             f"{thresholds_path(cfg['cache_root'])}")
        args.dyn_thresh = t
        return ADAPTIVE_SOURCE
    if args.dyn_thresh is not None:
        return "--dyn_thresh"
    if not is_degraded(args.condition):
        args.dyn_thresh = DEFAULT_THRESH
        return "default"
    t = clean_threshold(load_thresholds(cfg["cache_root"]), args.model, args.score_key)
    if t is not None:
        args.dyn_thresh = t
        return THRESHOLDS_FILE
    args.dyn_thresh = DEFAULT_THRESH
    if files and stored_binary(files, args.score_key):
        return "binary"
    if not files:
        return "default"
    raise SystemExit(
        f"--condition {args.condition}: no clean threshold for model {args.model!r}, score_key "
        f"{args.score_key!r} in {thresholds_path(cfg['cache_root'])}; tune it on the clean caches first "
        f"(python -m scripts.tune_mask_threshold --model {args.model} --score_key {args.score_key}) or pass "
        "--dyn_thresh")


def parse_cache_condition(condition):
    """Cache `condition` -> (base, synthetic op or None): "dynamic__haze_3" -> ("dynamic", "haze"),
    "lowlight" -> ("lowlight", None). A "__" suffix without a severity is not a synthetic op, but the
    part before "__" is still the base."""
    condition = str(condition or "")
    try:
        base, op, _ = parse_condition(condition)
    except ValueError:
        base, op = condition.split("__", 1)[0], None
    return base, op


def is_dynamic_condition(condition):
    """True for "dynamic" and its degraded variants ("dynamic__haze_3", ...)."""
    return parse_cache_condition(condition)[0] == "dynamic"


def split_columns(dataset, scene, condition=""):
    """{"partition": "train" | "heldout", "unseen_type": bool} for one cached sequence.

    condition is the cache's `condition`: a RealX3D condition ("lowlight", "smoke", ...), "dynamic" for
    Sintel / TUM, optionally with a synthetic degradation suffix "<base>__<op>_<severity>"
    (degrade.condition_name). unseen_type uses the same rule as data.splits.use_for_tuning (RealX3D
    condition and synthetic op checked against unseen_degradations), independent of the partition, so
    for a train-partition scene use_for_tuning(...) == (not unseen_type).
    """
    base, op = parse_cache_condition(condition)
    unseen = bool(dataset == "realx3d" and base and is_unseen_degradation("realx3d", base))
    unseen = unseen or bool(op and is_unseen_degradation("synthetic", op))
    return {"partition": partition(dataset, scene), "unseen_type": unseen}


def gt_for_cache(z, dataset, cfg, args, shape=None):
    """-> gt dynamic (S,H,W) bool, valid (S,H,W) bool, matched to the cache's frames + resolution
    (shape = the score's (S,H,W); default: the stored --score_key field's shape)."""
    S, H, W = shape if shape is not None else z[args.score_key].shape
    if dataset == "sintel":
        from data.sintel_masks import gt_dynamic_masks
        names = [str(n) for n in z["frame_names"]]
        return gt_dynamic_masks(cfg["sintel_root"], str(z["scene"]), names, (H, W),
                                epe_thresh=args.epe_thresh, use_occlusions=not args.no_occlusions)
    if dataset == "realx3d":
        if is_dynamic_condition(z["condition"]):          # "dynamic" and e.g. "dynamic__haze_3"
            raise ValueError(f"realx3d cache marked condition='{z['condition']}' (a dynamic scene); "
                             "no GT masks for it")
        return np.zeros((S, H, W), bool), np.ones((S, H, W), bool)
    raise ValueError(f"no GT dynamic masks for dataset '{dataset}' (supported: {GT_DATASETS})")


def as_score(score, score_key):
    """-> (score, binary): bool / 0-1 integer fields become bool masks (used as is, no threshold)."""
    score = np.asarray(score)                                    # (S, H, W) float score, or bool / 0-1 int mask
    binary = score.dtype == bool or np.issubdtype(score.dtype, np.integer)
    if binary and score.dtype != bool:                           # e.g. VGGT4D's uint8 dyn_mask_* fields
        if not np.isin(np.unique(score), (0, 1)).all():
            raise ValueError(f"{score_key} is an integer field but not a 0/1 mask")
        score = score.astype(bool)                               # masks are used as is (eval/mask.py)
    return score, binary


def load_inputs(npz_path, dataset, cfg, args, prepared=None):
    """One cached sequence -> dict(meta, names, score, binary, gt, valid). The npz is closed on return."""
    with np.load(npz_path, allow_pickle=False) as z:
        if not has_score(z, args.score_key):
            if args.score_key in DERIVED_KEYS:
                load_score(z, args.score_key, prepared)          # raises the specific missing-field error
            raise KeyError(f"no {args.score_key} in cache")
        score, binary = as_score(load_score(z, args.score_key, prepared), args.score_key)
        gt, valid = gt_for_cache(z, dataset, cfg, args, shape=score.shape)
        meta = {"scene": str(z["scene"]), "condition": str(z["condition"])}
        names = [str(n) for n in z["frame_names"]]
    if len(names) != len(score):
        raise ValueError(f"{len(names)} frame_names but {args.score_key} has {len(score)} frames")
    return {"meta": meta, "names": names, "score": score, "binary": binary, "gt": gt, "valid": valid}


def nan_rank():
    return {"ap": float("nan"), "auroc": float("nan"), "n_rank_pixels": 0, "rank_sampled": False}


def sequence_rank(score, gt, valid, binary, args, pool=None, group=None):
    """Sequence-level AP / AUROC (NaN for binary masks / --no_rank); feeds the pooled sample."""
    if binary or getattr(args, "no_rank", False):
        return nan_rank()
    s1, y1, n, _ = rank_inputs(score, gt, valid)                 # every valid pixel, for the pool ...
    if pool is not None:
        pool.add(s1, y1, group)
    sampled = n > args.rank_max_pixels
    if sampled:                                                  # ... capped for the sequence's own value
        s1, y1, n, _ = rank_inputs(score, gt, valid, args.rank_max_pixels, np.random.default_rng(0))
    ap, au = ranking_metrics(s1, y1)
    del s1, y1
    return {"ap": ap, "auroc": au, "n_rank_pixels": int(n), "rank_sampled": bool(sampled)}


def iou_all_dynamic(n_gt_dyn, n_valid):
    """IoU of the trivial all_dynamic baseline (every valid pixel flagged): n_gt_dyn / n_valid."""
    return float(n_gt_dyn) / float(n_valid) if n_valid else float("nan")


def build_rows(base, names, per_frame, per_seq, rank, split):
    """run_mask_eval CSV rows: one per frame, then the sequence row (split columns last)."""
    rows = []
    for i, n in enumerate(names):
        r = {**base, "level": "frame", "frame": n}
        r.update({k: int(per_frame[k][i]) for k in COUNTS})
        r.update({k: float(per_frame[k][i]) for k in METRICS})
        r["iou_all_dynamic"] = iou_all_dynamic(per_frame["n_gt_dyn"][i], per_frame["n_valid"][i])
        r.update({k: float("nan") for k in RANK_METRICS})
        rows.append(r)
    rows.append({**base, "level": "sequence", "frame": "", **per_seq,
                 "iou_all_dynamic": iou_all_dynamic(per_seq["n_gt_dyn"], per_seq["n_valid"]), **rank})
    return [{**r, **split} for r in rows]


def adaptive_columns(npz_path, adaptive, shape, valid):
    """-> (threshold (S,H,W), per-frame column lists, sequence columns) of eval/adaptive_threshold.py."""
    from eval.adaptive_threshold import adaptive_threshold
    with np.load(npz_path, allow_pickle=False) as z:
        t, d = adaptive_threshold(z, adaptive, shape, valid)
    e = adaptive["entry"]
    fixed = {"threshold_mode": "adaptive", "adaptive_family": e["family"], "adaptive_k": float(e["params"]["k"]),
             "adaptive_d0": float(e["params"].get("d0", 0.0)), "deg_level": e["deg_level"]}

    def mean(x, m):
        return float(x[m].mean()) if m.any() else float("nan")
    frames = [{**fixed, "deg_mean": mean(d[i], valid[i]), "thresh_mean": mean(t[i], valid[i])}
              for i in range(len(t))]
    return t, frames, {**fixed, "deg_mean": mean(d, valid), "thresh_mean": mean(t, valid)}


def evaluate_one(npz_path, dataset, cfg, args, prepared=None, pool=None, adaptive=None):
    """-> list of row dicts: one per frame, then one for the sequence. pool: RankPool for pooled AP.
    adaptive: eval.adaptive_threshold.prepare_adaptive(...) to threshold at t0 * g(degradation)."""
    x = load_inputs(npz_path, dataset, cfg, args, prepared)
    meta, names, binary = x["meta"], x["names"], x["binary"]
    score, gt, valid = x.pop("score"), x.pop("gt"), x.pop("valid")
    thresh, extra = args.dyn_thresh, None
    if adaptive is not None and not binary:
        thresh, f_cols, s_cols = adaptive_columns(npz_path, adaptive, score.shape, np.asarray(valid, bool))
        extra = f_cols + [s_cols]
    per_frame, per_seq = mask_metrics(score, gt, valid=valid, thresh=thresh)
    split = split_columns(dataset, meta["scene"], meta["condition"])
    rank = sequence_rank(score, gt, valid, binary, args, pool, (split["partition"], split["unseen_type"]))
    del score, gt, valid, thresh                                 # free the (S,H,W) arrays before the next sequence

    base = {"dataset": dataset, "model": args.model, "scene": meta["scene"],
            "condition": meta["condition"], "score_key": args.score_key,
            "dyn_thresh": float("nan") if binary else args.dyn_thresh,
            "epe_thresh": args.epe_thresh if dataset == "sintel" else float("nan")}
    rows = build_rows(base, names, per_frame, per_seq, rank, split)
    if extra is not None:                                        # one per frame row, then the sequence row
        rows = [{**r, **e} for r, e in zip(rows, extra)]
    return rows


def pooled_rows(seq_rows, pool=None):
    """level="pooled" rows from sequence rows (+ RankPool): all sequences, then each
    (partition, unseen_type) group present. Counts are summed, metrics recomputed from them."""
    seq_rows = [r for r in seq_rows if r["level"] == "sequence"]
    if not seq_rows:
        return []
    groups = [("all", "", lambda g: True, seq_rows)]
    for key in sorted({(r["partition"], r["unseen_type"]) for r in seq_rows}):
        groups.append((key[0], key[1], lambda g, key=key: g == key,
                       [r for r in seq_rows if (r["partition"], r["unseen_type"]) == key]))
    out = []
    first = seq_rows[0]
    for part, unseen, select, rows in groups:
        c = {k: int(sum(r[k] for r in rows)) for k in COUNTS}
        m = {k: float(v) for k, v in metrics_from_counts(c).items()}
        if pool is not None and pool.parts:
            ap, au, n = pool.metrics(select)
        else:
            ap, au, n = float("nan"), float("nan"), 0
        r = {k: first[k] for k in ("dataset", "model", "score_key", "dyn_thresh", "epe_thresh")}
        r.update({"condition": "", "scene": "", "level": "pooled", "frame": "",
                  "n_sequences": len(rows), "n_frames": int(sum(r_["n_frames"] for r_ in rows)), **c, **m,
                  "iou_all_dynamic": iou_all_dynamic(c["n_gt_dyn"], c["n_valid"]),
                  "ap": ap, "auroc": au, "n_rank_pixels": n, "rank_sampled": bool(pool is not None),
                  "partition": part, "unseen_type": unseen})
        out.append(r)
    return out


def csv_name(args, binary=False):
    """masks_<dataset>_<model>[__<score_key>][__t<thresh>].csv - suffixes only for non-default settings,
    so different score keys / thresholds never overwrite each other and the default name is unchanged."""
    name = f"masks_{args.dataset}_{args.model}"
    if args.score_key != DEFAULT_SCORE_KEY:
        name += f"__{args.score_key}"
    t = DEFAULT_THRESH if args.dyn_thresh is None else args.dyn_thresh    # None: not resolved yet
    if not binary and t != DEFAULT_THRESH:
        name += f"__t{t:g}"
    if not binary and getattr(args, "adaptive_threshold", False):
        name += ADAPTIVE_SUFFIX
    return name + ".csv"


def pooled_csv_name(per_scene_name):
    """masks_<...>.csv -> pooled_masks_<...>.csv (never matched by masks_<dataset>_<model>*.csv globs)."""
    return "pooled_" + per_scene_name


SPLIT_COLUMNS = ("partition", "unseen_type")


def write_csv(rows, out_csv):
    keys = list(dict.fromkeys(k for r in rows for k in r))      # union of columns, in order ...
    keys = [k for k in keys if k not in SPLIT_COLUMNS] + [k for k in SPLIT_COLUMNS if k in keys]  # ... split last
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--model", default="vggt4d", help="reads <cache_root>/<model>/<dataset>/*.npz")
    ap.add_argument("--dataset", default="sintel", choices=GT_DATASETS)
    ap.add_argument("--score_key", default=DEFAULT_SCORE_KEY,
                    help="cache field to score, e.g. dynamic_score_raw, dynamic_score_unnorm, "
                         "dynamic_mask_easi3r, dyn_mask_refined (bool / 0-1 integer masks are used as is, "
                         "--dyn_thresh ignored), or a derived key: " + ", ".join(DERIVED_KEYS)
                         + " (eval/mask_scores.py)")
    ap.add_argument("--dyn_thresh", type=float, default=None,
                    help=f"dynamic where score > this (default {DEFAULT_THRESH}; with --condition: the clean "
                         "threshold from results/thresholds.json)")
    ap.add_argument("--epe_thresh", type=float, default=None,
                    help="sintel: px at native resolution (default data.sintel_masks.DEFAULT_EPE_THRESH)")
    ap.add_argument("--no_occlusions", action="store_true", help="sintel: keep occluded pixels in GT")
    ap.add_argument("--condition", default=None,
                    help="degraded condition (e.g. dynamic__haze_3): read <scene>__<condition>.npz, write to "
                         "<cache_root>/results/<condition>/. Default: clean caches")
    ap.add_argument("--adaptive_threshold", action="store_true",
                    help="threshold at t0 * g(degradation score) (eval/adaptive_threshold.py, "
                         "results/thresholds_adaptive.json); output suffix __adaptive")
    add_rank_args(ap)
    return ap


def add_rank_args(ap):
    """AP / AUROC and derived-score options (shared with scripts/tune_mask_threshold.py)."""
    ap.add_argument("--rank_max_pixels", type=int, default=4_000_000,
                    help="per-sequence AP / AUROC on a uniform seeded subsample above this many valid pixels")
    ap.add_argument("--pool_frac", type=float, default=0.02,
                    help="pooled AP / AUROC on this uniform fraction of every sequence's valid pixels "
                         "(all of Sintel at 0.02: ~3M pixels, ~15 MB)")
    ap.add_argument("--no_rank", action="store_true", help="skip AP / AUROC")
    ap.add_argument("--scale_dataset", default=DEFAULT_SCALE_DATASET,
                    help="easi3r_global / vggt4d_global: dataset whose train-partition caches fit the fixed term scale "
                         "(only if <cache_root>/results/score_scales.json has none for the model yet)")
    ap.add_argument("--recompute_scale", action="store_true", help="easi3r_global / vggt4d_global: refit and overwrite the scale")
    ap.add_argument("--scale_percentiles", nargs=2, type=float, default=list(DEFAULT_PERCENTILES),
                    metavar=("LO", "HI"),
                    help="easi3r_global / vggt4d_global: per-term scale = these percentiles of the train values (default 1 99; "
                         "0 100 = plain min / max); must match a saved scale unless --recompute_scale")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    files = cache_files(cfg["cache_root"], args.model, args.dataset, args.condition)
    print(f"{len(files)} cached sequences" + (f" [{args.condition}]" if is_degraded(args.condition) else ""))

    if is_degraded(args.condition) and args.recompute_scale:
        raise SystemExit("--recompute_scale with --condition: fit the scale on the clean caches")
    prepared = prepare_score(cfg, args.model, args.score_key, args.scale_dataset, args.recompute_scale,
                             fit_if_missing=not is_degraded(args.condition),
                             percentiles=args.scale_percentiles) if files else None
    if files and prepared is None and needs_scale(args.score_key):
        raise SystemExit(f"no saved {args.score_key} scale for {args.model}: run the clean evaluation first")
    source = resolve_threshold(cfg, args, files)
    adaptive = None
    if args.adaptive_threshold:
        from eval.adaptive_threshold import describe, prepare_adaptive
        adaptive = prepare_adaptive(cfg, args.model, args.score_key, t0=args.dyn_thresh)
        print(f"adaptive threshold: {describe(adaptive['entry'])}")
    elif is_degraded(args.condition) and source != "binary":
        print(f"threshold {args.dyn_thresh:g} ({source})")
    pool = None if args.no_rank else RankPool(args.pool_frac, seed=0)
    rows = []
    for f in files:
        try:
            r = evaluate_one(f, args.dataset, cfg, args, prepared=prepared, pool=pool, adaptive=adaptive)
            rows.extend(r)
            s = r[-1]
            print(f"{s['scene']:22s} IoU={s['iou']:.3f} (all-dynamic {s['iou_all_dynamic']:.3f}) FPR={s['fpr']:.4f} "
                  f"miss={s['miss_rate']:.3f} AP={s['ap']:.3f} AUROC={s['auroc']:.3f}  "
                  f"({s['n_frames_miss_rate']}/{s['n_frames']} frames with GT motion)")
        except Exception as e:                     # one bad sequence shouldn't kill the run
            print(f"FAILED {os.path.basename(f)}: {e}")
    if is_degraded(args.condition) or adaptive is not None:
        for r in rows:
            r["threshold_source"] = "binary" if math.isnan(r["dyn_thresh"]) else source
    pooled = pooled_rows(rows, pool)
    if pooled:
        p = pooled[0]
        print(f"pooled ({p['n_sequences']} sequences): IoU={p['iou']:.3f} "
              f"(all-dynamic {p['iou_all_dynamic']:.3f}) FPR={p['fpr']:.4f} "
              f"AP={p['ap']:.3f} AUROC={p['auroc']:.3f} (on {p['n_rank_pixels']} sampled pixels)")

    out_dir = results_dir(cfg["cache_root"], args.condition)
    os.makedirs(out_dir, exist_ok=True)
    binary = bool(rows) and all(math.isnan(r["dyn_thresh"]) for r in rows)   # only bool masks were scored
    out_csv = os.path.join(out_dir, csv_name(args, binary=binary))
    write_csv(rows, out_csv)
    if pooled:
        write_csv(pooled, os.path.join(out_dir, pooled_csv_name(os.path.basename(out_csv))))
    print(f"\nWrote {sum(r['level'] == 'sequence' for r in rows)} sequences "
          f"({len(rows)} rows) to {out_csv}")


if __name__ == "__main__":
    main()
