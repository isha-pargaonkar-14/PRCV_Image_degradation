"""
Week 3 layer-wise analysis, motion side: which VGGT4D global layers' attention statistics separate MOVING from
STATIC tokens on clean Sintel, to set beside Isha's degradation layer study (scripts/layer_study.py). Reads
caches only; no GPU.

Inputs
    clean VGGT4D v2 caches  <cache_root>/vggt4d/sintel/<scene>.npz  (run/cache_vggt4d.py, cache_version >= 2)
        layer_{qq,kk,qk}_{mean,std}  (S, 24, h_tok, w_tok)  raw per-global-layer statistics
        (run/vggt4d_layers.py); field names below drop the "layer_" prefix (qq_mean, ..., qk_std).
        Lite / v1 caches (no layer_* fields) are skipped with a note.
    GT motion masks  <cache_root>/gt_masks/sintel/<scene>.npz (python -m data.sintel_masks) when its
        frame_names and (H, W) match the cache; otherwise recomputed with data.sintel_masks.gt_dynamic_masks
        at the cache's pixel grid (needs sintel_root). Only valid pixels are used.

Token labels (VGGT's pixel grid is 14 x the token grid; any other ratio maps pixel (y, x) to token
(y * h_tok // H, x * w_tok // W)):
    a token is LABELLED if at least --min_valid_frac of its pixels are valid; among its valid pixels it is
    MOVING if more than half are GT-dynamic, else STATIC. Unlabelled tokens are dropped.

Per (scene, field, layer):
    auroc      P(moving token > static token), ties 1/2 (> 0.5: the statistic is higher on moving tokens)
    strength   |auroc - 0.5| * 2 in [0, 1], direction-free; same scale as layer_study's shift_strength
    cohen_d    (mean_moving - mean_static) / pooled sd (n - 1 weighted);  abs_d = |cohen_d|
Pooled per partition (train / heldout, data.splits): auroc on a seeded per-scene token sample (--pool_tokens
per class per scene, so long scenes do not dominate), cohen_d from exact pooled sums. Scenes with no moving or
no static tokens give NaN and are left out of pooling for nothing else (their tokens still count).

Selection uses TRAIN scenes only: layers are ranked by pooled-train strength (then abs_d). Heldout numbers are
reported for the same rows, separately, and never used to choose anything.

Degradation comparison (optional, if Isha's outputs exist; first found wins, or --deg_csv):
    <cache_root>/analysis/layer_study/layer_summary.csv   (scripts/layer_study.py; model == vggt4d, a layer):
        degradation strength = shift_strength_mean, degradation |d| = abs_effect_mean, averaged over its
        (source, condition) rows (--deg_sources to restrict); deg_strength_max = max over conditions
    <cache_root>/analysis/signal_check_all.csv            (scripts/signal_check_all.py):
        columns d_<pair>_<stat>_L<l>: degradation |d| = mean |d| over rows (no strength available)
    Each (field, layer) is classed separately for motion and degradation, by terciles over all 144 cues (so the
    two scales need not match) plus an absolute floor (so noise-level cues are never "high"):
        high = top third AND >= floor;   low = bottom third OR < floor
        floor: --strength_floor (0.2, i.e. AUROC outside 0.4-0.6) for strengths, --d_floor (0.3) for |d|
        motion_only       motion high, degradation low      degradation_only   degradation high, motion low
        both              both high                          (blank)            otherwise
    Motion uses pooled-train strength; degradation uses deg strength if present, else deg |d|.

Usage (from repo root):
    python -m scripts.layers_motion --paths configs/paths_preeta.yaml
    python -m scripts.layers_motion --paths configs/paths_preeta.yaml --deg_sources real sweep --top_k 15
    python -m scripts.layers_motion --paths configs/paths_preeta.yaml --deg_csv /path/to/layer_summary.csv
Output:
    <cache_root>/results/layers_motion.md            ranking, per-statistic best layers, VGGT4D bands, comparison
    <cache_root>/results/layers_motion_scenes.csv    one row per (scene, field, layer)
    <cache_root>/results/layers_motion_pooled.csv    one row per (partition, field, layer): pooled + scene means
    <cache_root>/results/layers_motion_vs_degradation.csv   (if degradation effects found)
    <cache_root>/figures/layers_motion/effect_vs_layer.png    strength and Cohen's d vs layer, one panel per
                                                              statistic, train (solid) / heldout (dashed)
    <cache_root>/figures/layers_motion/motion_vs_degradation.png   (if degradation effects found)
"""
import argparse
import csv
import os
import sys

import numpy as np
import yaml

PAIRS = ("qq", "kk", "qk")
STATS = ("mean", "std")
FIELDS = tuple(f"{p}_{s}" for p in PAIRS for s in STATS)
PARTITIONS = ("train", "heldout")
NAN = float("nan")
SEED = 0


# ----------------------------------------------------------------------------- token labels
def token_labels(dynamic, valid, hw, min_valid_frac=0.5):
    """dynamic, valid: (S, H, W) bool at the pixel grid; hw = (h_tok, w_tok).
    -> labelled (S, h, w) bool, moving (S, h, w) bool (meaningful where labelled)."""
    S, H, W = dynamic.shape
    h, w = hw
    tok = ((np.arange(H) * h // H)[:, None] * w + (np.arange(W) * w // W)[None, :]).ravel()   # (H*W,)
    n_tok = h * w
    offs = (np.arange(S) * n_tok)[:, None]
    idx = (offs + tok[None, :]).ravel()
    size = np.bincount(tok, minlength=n_tok).astype(np.float64)                               # pixels per token
    n_valid = np.bincount(idx, weights=valid.reshape(S, -1).ravel(), minlength=S * n_tok)
    n_dyn = np.bincount(idx, weights=(dynamic & valid).reshape(S, -1).ravel(), minlength=S * n_tok)
    n_valid, n_dyn = n_valid.reshape(S, h, w), n_dyn.reshape(S, h, w)
    labelled = (n_valid > 0) & (n_valid >= min_valid_frac * size.reshape(h, w))
    moving = labelled & (n_dyn > 0.5 * n_valid)
    return labelled, moving


# ----------------------------------------------------------------------------- effect sizes
def moments(x):
    x = np.asarray(x, np.float64)
    return len(x), float(x.sum()), float((x * x).sum())


def cohen_from_moments(mp, mn):
    """Cohen's d from (n, sum, sumsq) of the positive (moving) and negative (static) groups."""
    (n1, s1, q1), (n0, s0, q0) = mp, mn
    if n1 < 2 or n0 < 2:
        return NAN
    m1, m0 = s1 / n1, s0 / n0
    v1 = max(q1 - n1 * m1 * m1, 0.0) / (n1 - 1)
    v0 = max(q0 - n0 * m0 * m0, 0.0) / (n0 - 1)
    sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
    return float((m1 - m0) / sp) if sp > 0 else NAN


def cohen_d(pos, neg):
    return cohen_from_moments(moments(pos), moments(neg))


def auroc_pn(pos, neg, n_rank):
    from scripts.degradation_study import auroc_two          # Isha's seeded two-sample AUROC
    if len(pos) == 0 or len(neg) == 0:
        return NAN
    return auroc_two(np.asarray(pos, np.float32), np.asarray(neg, np.float32), n_rank, seed=SEED)


def effect_row(pos, neg, n_rank):
    a = auroc_pn(pos, neg, n_rank)
    d = cohen_d(pos, neg)
    return {"auroc": a, "strength": abs(a - 0.5) * 2 if np.isfinite(a) else NAN,
            "cohen_d": d, "abs_d": abs(d) if np.isfinite(d) else NAN}


# ----------------------------------------------------------------------------- inputs
def load_gt(cfg, scene, names, hw_px, args):
    """-> (dynamic, valid) (S, H, W) bool for the cache's frames at its pixel grid."""
    p = os.path.join(cfg["cache_root"], "gt_masks", "sintel", scene + ".npz")
    if os.path.exists(p):
        with np.load(p, allow_pickle=False) as g:
            if [str(n) for n in g["frame_names"]] == names and tuple(g["dynamic"].shape[1:]) == tuple(hw_px):
                return g["dynamic"].astype(bool), g["valid"].astype(bool)
        print(f"  {scene}: {p} does not match the cache's frames / resolution; recomputing")
    from data.sintel_masks import gt_dynamic_masks
    return gt_dynamic_masks(cfg["sintel_root"], scene, names, tuple(hw_px), epe_thresh=args.epe_thresh,
                            use_occlusions=not args.no_occlusions)


def pixel_hw(z):
    for k in ("dynamic_score", "depth", "dyn_mask_refined"):
        if k in z.files:
            return tuple(z[k].shape[1:3])
    raise KeyError("no (S, H, W) field to read the pixel grid from")


def scene_data(path, cfg, args):
    """One clean v2 cache -> dict(scene, partition, labels, per-field (S, L, h, w) arrays) or None (skipped)."""
    from data.splits import partition
    with np.load(path, allow_pickle=False) as z:
        if "layer_qq_mean" not in z.files:
            print(f"  skip {os.path.basename(path)}: no layer_* fields (VGGT4D cache v1 or lite)")
            return None
        scene = str(z["scene"])
        names = [str(n) for n in z["frame_names"]]
        hw_px = pixel_hw(z)
        layers = {f: z[f"layer_{f}"].astype(np.float32) for f in FIELDS if f"layer_{f}" in z.files}
    S, L, h, w = layers["qq_mean"].shape
    if len(names) != S:
        raise ValueError(f"{scene}: {len(names)} frame_names but layer_qq_mean has {S} frames")
    dyn, valid = load_gt(cfg, scene, names, hw_px, args)
    labelled, moving = token_labels(dyn, valid, (h, w), args.min_valid_frac)
    return {"scene": scene, "partition": partition("sintel", scene), "labelled": labelled, "moving": moving,
            "layers": layers, "L": L}


# ----------------------------------------------------------------------------- analysis
def analyse(cfg, args):
    from data.degraded import cache_files
    rng = np.random.default_rng(SEED)
    scene_rows = []
    pool = {}       # (partition, field, layer) -> {"pos": [arrays], "neg": [arrays], "mp": moments, "mn": moments}
    scenes = {p: [] for p in PARTITIONS}
    for path in cache_files(cfg["cache_root"], "vggt4d", "sintel"):
        sd = scene_data(path, cfg, args)
        if sd is None or (args.scenes and sd["scene"] not in args.scenes):
            continue
        lab, mov = sd["labelled"], sd["moving"]
        pos_mask, neg_mask = lab & mov, lab & ~mov
        n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())
        scenes[sd["partition"]].append(sd["scene"])
        # one seeded token sample per class per scene, shared by all fields / layers
        ip = np.flatnonzero(pos_mask.ravel())
        ineg = np.flatnonzero(neg_mask.ravel())
        if args.pool_tokens and len(ip) > args.pool_tokens:
            ip = np.sort(rng.choice(ip, args.pool_tokens, replace=False))
        if args.pool_tokens and len(ineg) > args.pool_tokens:
            ineg = np.sort(rng.choice(ineg, args.pool_tokens, replace=False))
        print(f"  {sd['scene']:14s} {sd['partition']:7s} tokens: {n_pos} moving, {n_neg} static "
              f"({100 * n_pos / max(n_pos + n_neg, 1):.1f}% moving)")
        for field, arr in sd["layers"].items():
            for layer in range(sd["L"]):
                x = arr[:, layer]
                pos, neg = x[pos_mask], x[neg_mask]
                ok_p, ok_n = np.isfinite(pos), np.isfinite(neg)
                pos, neg = pos[ok_p], neg[ok_n]
                scene_rows.append({"scene": sd["scene"], "partition": sd["partition"], "field": field,
                                   "layer": layer, "in_vggt4d_band": in_band(field, layer),
                                   "n_moving": len(pos), "n_static": len(neg),
                                   **effect_row(pos, neg, args.rank_tokens)})
                g = pool.setdefault((sd["partition"], field, layer),
                                    {"pos": [], "neg": [], "mp": (0, 0.0, 0.0), "mn": (0, 0.0, 0.0)})
                xf = x.ravel()
                sp, sn = xf[ip], xf[ineg]
                g["pos"].append(sp[np.isfinite(sp)])
                g["neg"].append(sn[np.isfinite(sn)])
                g["mp"] = tuple(a + b for a, b in zip(g["mp"], moments(pos)))
                g["mn"] = tuple(a + b for a, b in zip(g["mn"], moments(neg)))
    pooled = []
    for (part, field, layer), g in sorted(pool.items(), key=lambda kv: (kv[0][0], FIELDS.index(kv[0][1]),
                                                                        kv[0][2])):
        pos = np.concatenate(g["pos"]) if g["pos"] else np.zeros(0)
        neg = np.concatenate(g["neg"]) if g["neg"] else np.zeros(0)
        a = auroc_pn(pos, neg, args.rank_tokens)
        d = cohen_from_moments(g["mp"], g["mn"])
        per = [r for r in scene_rows if r["partition"] == part and r["field"] == field and r["layer"] == layer]
        pooled.append({"partition": part, "field": field, "layer": layer, "in_vggt4d_band": in_band(field, layer),
                       "n_scenes": len(per), "n_moving": g["mp"][0], "n_static": g["mn"][0],
                       "auroc": a, "strength": abs(a - 0.5) * 2 if np.isfinite(a) else NAN,
                       "cohen_d": d, "abs_d": abs(d) if np.isfinite(d) else NAN,
                       "auroc_scene_mean": nanmean([r["auroc"] for r in per]),
                       "strength_scene_mean": nanmean([r["strength"] for r in per]),
                       "cohen_d_scene_mean": nanmean([r["cohen_d"] for r in per]),
                       "strength_scene_sd": nansd([r["strength"] for r in per])})
    return scene_rows, pooled, scenes


def in_band(field, layer):
    from run.vggt4d_layers import VGGT4D_TERMS
    pair, stat = field.split("_", 1)
    return any(p == pair and s == stat and layer in rng for p, s, rng in VGGT4D_TERMS.values())


def nanmean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else NAN


def nansd(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else NAN


def rank_layers(pooled, partition="train"):
    """Rows of one partition sorted by strength, then abs_d (descending; NaN last), with a 1-based rank."""
    rows = [dict(r) for r in pooled if r["partition"] == partition]
    key = (lambda r: (-(r["strength"] if np.isfinite(r["strength"]) else -1),
                      -(r["abs_d"] if np.isfinite(r["abs_d"]) else -1)))
    rows.sort(key=key)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


# ----------------------------------------------------------------------------- degradation side
def find_deg_csv(cfg, args):
    if args.deg_csv:
        return args.deg_csv if os.path.exists(args.deg_csv) else None
    for p in (os.path.join(cfg["cache_root"], "analysis", "layer_study", "layer_summary.csv"),
              os.path.join(cfg["cache_root"], "analysis", "signal_check_all.csv")):
        if os.path.exists(p):
            return p
    return None


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def load_degradation(path, sources=None):
    """-> ({(field, layer): {"deg_strength", "deg_strength_max", "deg_abs_d", "deg_n"}}, description)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}, "empty"
    out = {}
    if "shift_strength_mean" in rows[0]:                              # layer_study/layer_summary.csv
        acc = {}
        for r in rows:
            if r.get("model") != "vggt4d" or r.get("layer", "") == "" or r.get("field") not in FIELDS:
                continue
            if sources and r.get("source") not in sources:
                continue
            acc.setdefault((r["field"], int(float(r["layer"]))), []).append(r)
        for k, rs in acc.items():
            st = [fnum(r["shift_strength_mean"]) for r in rs]
            out[k] = {"deg_strength": nanmean(st), "deg_strength_max": max([s for s in st if np.isfinite(s)],
                                                                            default=NAN),
                      "deg_abs_d": nanmean([fnum(r.get("abs_effect_mean")) for r in rs]), "deg_n": len(rs)}
        srcs = sorted({r["source"] for rs in acc.values() for r in rs})
        return out, f"layer_study ({', '.join(srcs) or 'no rows'}; mean over conditions)"
    cols = [c for c in rows[0] if c.startswith("d_") and "_L" in c]     # signal_check_all.csv
    for c in cols:
        name, _, layer = c[2:].rpartition("_L")
        if name not in FIELDS:
            continue
        vals = [abs(fnum(r[c])) for r in rows]
        out[(name, int(layer))] = {"deg_strength": NAN, "deg_strength_max": NAN, "deg_abs_d": nanmean(vals),
                                   "deg_n": sum(np.isfinite(v) for v in vals)}
    return out, "signal_check_all (|d| only; mean over scenes x conditions)"


def tercile_class(values, floor=0.0):
    """-> list of "high" (top third and >= floor) / "low" (bottom third or < floor) / "" per value."""
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return [""] * len(v)
    lo, hi = np.quantile(v[ok], [1 / 3, 2 / 3])
    return ["high" if (o and x >= hi and x >= floor) else "low" if (o and (x <= lo or x < floor)) else ""
            for x, o in zip(v, ok)]


def compare(pooled, deg, strength_floor=0.2, d_floor=0.3):
    train = {(r["field"], r["layer"]): r for r in pooled if r["partition"] == "train"}
    keys = [k for k in sorted(train, key=lambda k: (FIELDS.index(k[0]), k[1])) if k in deg]
    if not keys:
        return []
    use_strength = any(np.isfinite(deg[k]["deg_strength"]) for k in keys)
    dv = [deg[k]["deg_strength"] if use_strength else deg[k]["deg_abs_d"] for k in keys]
    mc = tercile_class([train[k]["strength"] for k in keys], strength_floor)
    dc = tercile_class(dv, strength_floor if use_strength else d_floor)
    out = []
    for k, m, d, x in zip(keys, mc, dc, dv):
        cls = ("motion_only" if (m, d) == ("high", "low") else "degradation_only" if (m, d) == ("low", "high")
               else "both" if (m, d) == ("high", "high") else "")
        t = train[k]
        out.append({"field": k[0], "layer": k[1], "in_vggt4d_band": t["in_vggt4d_band"],
                    "motion_strength": t["strength"], "motion_auroc": t["auroc"], "motion_abs_d": t["abs_d"],
                    **deg[k], "deg_value": x, "deg_measure": "strength" if use_strength else "abs_d",
                    "motion_class": m, "deg_class": d, "class": cls})
    return out


# ----------------------------------------------------------------------------- figures
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_effect_vs_layer(pooled, fig_dir):
    plt = _plt()
    if plt is None or not pooled:
        return None
    fig, axes = plt.subplots(2, len(FIELDS), figsize=(2.6 * len(FIELDS), 5.2), sharex=True, sharey="row",
                             squeeze=False)                 # one scale per row: noise layers stay flat
    for fi, field in enumerate(FIELDS):
        for mi, (col, label) in enumerate((("strength", "|AUROC - 0.5| x 2"), ("cohen_d", "Cohen's d"))):
            ax = axes[mi][fi]
            for part, style, color in (("train", "-", "#1f5fa8"), ("heldout", "--", "#d9822b")):
                rs = sorted((r for r in pooled if r["partition"] == part and r["field"] == field),
                            key=lambda r: r["layer"])
                if rs:
                    ax.plot([r["layer"] for r in rs], [r[col] for r in rs], style, color=color, lw=1.4,
                            marker="o", ms=2.5, label=part)
            band = [layer for layer in range(24) if in_band(field, layer)]
            for layer in band:
                ax.axvspan(layer - 0.5, layer + 0.5, color="0.85", lw=0, zorder=0)
            if col == "cohen_d":
                ax.axhline(0, color="0.5", lw=0.6)
            ax.set_title(field if mi == 0 else "", fontsize=9)
            if fi == 0:
                ax.set_ylabel(label, fontsize=8)
            if mi == 1:
                ax.set_xlabel("global layer", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("VGGT4D, clean Sintel: per-layer separation of moving vs static tokens (pooled; grey = "
                 "VGGT4D's own layer band; d > 0: higher on moving tokens)", fontsize=9)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, "effect_vs_layer.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"  -> {p}")
    return p


def plot_comparison(comp, fig_dir):
    plt = _plt()
    if plt is None or not comp:
        return None
    colors = {"": "0.7", "motion_only": "#1f5fa8", "degradation_only": "#c0392b", "both": "#7d3c98"}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharex=True, sharey=True, squeeze=False)
    measure = comp[0]["deg_measure"]
    for fi, field in enumerate(FIELDS):
        ax = axes[fi // 3][fi % 3]
        rs = [r for r in comp if r["field"] == field]
        for cls, c in colors.items():
            sel = [r for r in rs if r["class"] == cls]
            if sel:
                ax.scatter([r["deg_value"] for r in sel], [r["motion_strength"] for r in sel], s=22, color=c,
                           edgecolor="black" if cls else "none", lw=0.4, label=cls or "neither / middle", zorder=3)
        for r in rs:
            if r["class"]:
                ax.annotate(str(r["layer"]), (r["deg_value"], r["motion_strength"]), fontsize=6,
                            xytext=(2, 2), textcoords="offset points")
        ax.set_title(field, fontsize=9)
        ax.set_xlabel(f"degradation {measure}", fontsize=8)
        ax.set_ylabel("motion strength (train)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("VGGT4D per-layer response: motion (clean Sintel, train) vs degradation (Isha's layer study). "
                 "Classes: terciles over all cues + absolute floor; labels = layer index; shared axes", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, "motion_vs_degradation.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"  -> {p}")
    return p


# ----------------------------------------------------------------------------- report
def fmt(v, nd=3):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else ""
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def md_table(rows, cols, headers=None):
    out = ["| " + " | ".join(headers or cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return out


def render(scene_rows, pooled, scenes, comp, deg_desc, deg_path, figs, args):
    lines = ["# VGGT4D layers that respond to motion (clean Sintel)", "",
             "Moving vs static tokens (GT motion masks, valid pixels only, token = moving if most of its valid "
             f"pixels are; tokens with < {args.min_valid_frac:.0%} valid pixels dropped). strength = |AUROC - 0.5| "
             "x 2; d = Cohen's d (moving - static). Pooled per partition. Ranking and every selection use "
             "**train** scenes only; heldout is reported beside it for the same rows.", "",
             f"Scenes: train {len(scenes['train'])} ({', '.join(scenes['train']) or '-'}); "
             f"heldout {len(scenes['heldout'])} ({', '.join(scenes['heldout']) or '-'}).", ""]
    if not pooled:
        return lines + ["No VGGT4D v2 caches with GT masks found.", ""]
    ranked = rank_layers(pooled, "train")
    held = {(r["field"], r["layer"]): r for r in pooled if r["partition"] == "heldout"}
    for r in ranked:
        h = held.get((r["field"], r["layer"]), {})
        r["heldout_auroc"], r["heldout_d"] = h.get("auroc", NAN), h.get("cohen_d", NAN)
    lines += [f"## Top {args.top_k} (field, layer) by pooled train strength", ""]
    lines += md_table(ranked[:args.top_k],
                      ["rank", "field", "layer", "in_vggt4d_band", "auroc", "strength", "cohen_d",
                       "strength_scene_mean", "strength_scene_sd", "n_scenes", "heldout_auroc", "heldout_d"],
                      ["rank", "field", "layer", "VGGT4D band", "AUROC", "strength", "d", "strength (scene mean)",
                       "scene sd", "scenes", "heldout AUROC", "heldout d"]) + [""]
    lines += ["## Best layer per statistic (train)", ""]
    best = []
    for f in FIELDS:
        rs = [r for r in ranked if r["field"] == f]
        if rs:
            b = rs[0]
            band = [r for r in rs if r["in_vggt4d_band"]]
            best.append({**b, "band_strength": nanmean([r["strength"] for r in band]) if band else NAN,
                         "all_strength": nanmean([r["strength"] for r in rs])})
    lines += md_table(best, ["field", "layer", "auroc", "strength", "cohen_d", "heldout_auroc", "band_strength",
                             "all_strength"],
                      ["field", "best layer", "AUROC", "strength", "d", "heldout AUROC",
                       "mean strength, VGGT4D band", "mean strength, all layers"]) + [""]
    band = [r["strength"] for r in ranked if r["in_vggt4d_band"]]
    rest = [r["strength"] for r in ranked if not r["in_vggt4d_band"]]
    lines += [f"VGGT4D's own bands (run/vggt4d_layers.VGGT4D_TERMS): mean train strength {fmt(nanmean(band))} "
              f"over {len(band)} cues vs {fmt(nanmean(rest))} over the other {len(rest)}.", ""]
    if comp:
        lines += ["## Motion vs degradation", "",
                  f"Degradation effects: `{os.path.relpath(deg_path, args.cache_root)}` - {deg_desc}. Measure: degradation "
                  f"{comp[0]['deg_measure']}. Classes by terciles over the {len(comp)} cues on each axis, with an "
                  f"absolute floor (strength >= {args.strength_floor}, |d| >= {args.d_floor}) for \"high\".", ""]
        for cls, title in (("motion_only", "Respond to motion but not degradation"),
                           ("degradation_only", "Respond to degradation but not motion"),
                           ("both", "Respond to both")):
            rs = sorted((r for r in comp if r["class"] == cls), key=lambda r: -r["motion_strength"]
                        if cls != "degradation_only" else -r["deg_value"])
            lines += [f"### {title} ({len(rs)})", ""]
            lines += (md_table(rs, ["field", "layer", "in_vggt4d_band", "motion_strength", "motion_auroc",
                                    "deg_value", "deg_abs_d"],
                               ["field", "layer", "VGGT4D band", "motion strength", "motion AUROC",
                                f"deg {comp[0]['deg_measure']}", "deg |d|"]) if rs else ["none"]) + [""]
        m = np.array([r["motion_strength"] for r in comp], float)
        d = np.array([r["deg_value"] for r in comp], float)
        ok = np.isfinite(m) & np.isfinite(d)
        if ok.sum() > 2:
            from scipy.stats import spearmanr
            rho = spearmanr(m[ok], d[ok])[0]
            lines += [f"Spearman rho (motion strength vs degradation {comp[0]['deg_measure']}, {ok.sum()} cues): "
                      f"{fmt(float(rho))}.", ""]
    else:
        lines += ["## Motion vs degradation", "",
                  "No degradation layer effects found (Isha's `<cache_root>/analysis/layer_study/layer_summary.csv` "
                  "or `<cache_root>/analysis/signal_check_all.csv`); run `python -m scripts.layer_study` first or "
                  "pass --deg_csv.", ""]
    if figs:
        lines += ["Figures: " + ", ".join(f"`{os.path.relpath(p, args.cache_root)}`" for p in figs), ""]
    return lines


# ----------------------------------------------------------------------------- main
def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} rows)")


def build_parser():
    ap = argparse.ArgumentParser(description="Per-layer VGGT4D attention statistics: moving vs static tokens.")
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with cache_root (+ sintel_root)")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--min_valid_frac", type=float, default=0.5, help="min valid-pixel fraction of a labelled token")
    ap.add_argument("--pool_tokens", type=int, default=20_000,
                    help="tokens per class per scene in the pooled AUROC sample (0 = all)")
    ap.add_argument("--rank_tokens", type=int, default=200_000, help="tokens per side for each AUROC")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--deg_csv", default=None, help="Isha's layer_summary.csv / signal_check_all.csv (default: find)")
    ap.add_argument("--deg_sources", nargs="*", default=None,
                    help="layer_study sources to average (real sweep frame patch; default all)")
    ap.add_argument("--strength_floor", type=float, default=0.2,
                    help="min strength (|AUROC - 0.5| x 2) for a cue to count as responding")
    ap.add_argument("--d_floor", type=float, default=0.3, help="min degradation |d| when only |d| is available")
    ap.add_argument("--epe_thresh", type=float, default=1.0, help="GT masks, when recomputed (data.sintel_masks)")
    ap.add_argument("--no_occlusions", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    args.cache_root = cfg["cache_root"]
    res_dir = os.path.join(cfg["cache_root"], "results")
    fig_dir = os.path.join(cfg["cache_root"], "figures", "layers_motion")
    scene_rows, pooled, scenes = analyse(cfg, args)
    comp, deg_desc, deg_path = [], "", find_deg_csv(cfg, args)
    if pooled and deg_path:
        deg, deg_desc = load_degradation(deg_path, args.deg_sources)
        comp = compare(pooled, deg, args.strength_floor, args.d_floor)
        print(f"  degradation effects: {deg_path} ({deg_desc}); {len(comp)} cues matched")
    figs = []
    if pooled:
        write_csv(scene_rows, os.path.join(res_dir, "layers_motion_scenes.csv"))
        write_csv(pooled, os.path.join(res_dir, "layers_motion_pooled.csv"))
        if comp:
            write_csv(comp, os.path.join(res_dir, "layers_motion_vs_degradation.csv"))
        if not args.no_figures:
            figs = [p for p in (plot_effect_vs_layer(pooled, fig_dir), plot_comparison(comp, fig_dir)) if p]
    md = os.path.join(res_dir, "layers_motion.md")
    os.makedirs(res_dir, exist_ok=True)
    with open(md, "w") as fh:
        fh.write("\n".join(render(scene_rows, pooled, scenes, comp, deg_desc, deg_path, figs, args)))
    print(f"  -> {md}")
    return {"scene_rows": scene_rows, "pooled": pooled, "comparison": comp, "scenes": scenes} if pooled else None


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
