"""
Week 3 layer-wise analysis, degradation side: which layers' attention cues respond to degradation on static
scenes. Compares every per-layer statistic of a degraded cache with the same statistic of its clean reference
(the same views / frames, so any change is caused by the degradation). Reads caches only; no GPU.

Cues (one "field" each; a layer index for the per-layer ones):
    vggt4d  layer_{qq,kk,qk}_{mean,std}   (S, 24, h_tok, w_tok)  per-global-layer attention stats (cache v2,
                                                                 run/vggt4d_layers.py)          field qq_mean, ...
            term_{mean1,var1,mean2,mean3,var3}  (S, h_tok, w_tok) VGGT4D's five raw terms   field term_mean1, ...
    easi3r  easi3r_term_cross_att_k_{i,j}_{mean,var}  (S, H, W)  Easi3R's four unscaled terms
Columns per (pair, field, layer):
    effect          (mean_deg - mean_clean) / std_clean, pooled over frames and tokens (as signal_check_all)
    abs_effect      |effect|
    shift_auroc     P(degraded token > clean token); 0.5 = no change, 0 / 1 = a full shift down / up
    shift_strength  |shift_auroc - 0.5| * 2 (0 = no change, 1 = complete separation, either direction)
    frame / patch studies (the degraded region R from degrade_mask.npz, at the cue's grid):
    effect_in       the effect on R only;   effect_out   off R (spill-over onto clean pixels)
    loc_auroc       P(token in R > token off R) in the degraded cache - does the cue mark WHERE the degradation
                    is? loc_auroc_ref is the same on the clean reference (the chance level of that region)
    loc_gain        |loc_auroc - 0.5| - |loc_auroc_ref - 0.5|
    in_vggt4d_band  the (pair, stat, layer) is one VGGT4D's dynamic score uses (run/vggt4d_layers.VGGT4D_TERMS)

Sources (--sources):
    real    RealX3D static conditions: <cond>__<scene>__train (degraded) vs __val (clean)
    sweep   synthetic whole-sequence conditions (static__<type>_<s>) vs the clean reference
    frame   synthetic one-frame conditions (static__<type>_<s>__frame<k>)
    patch   synthetic local-patch conditions (static__<type>_<s>__patch)
Train-partition scenes only unless --include_heldout.

Usage (from repo root):
    python -m scripts.layer_study --paths configs/paths_isha.yaml
    python -m scripts.layer_study --paths configs/paths_isha.yaml --sources real sweep --models vggt4d
Output: <cache_root>/analysis/layer_study/
    layer_effects.csv    one row per (pair, field, layer)
    layer_summary.csv    means over scenes per (source, model, field, layer, condition / type, severity)
    layer_ranking.csv    per (source, model, condition / type, severity): the --top_k cues by mean shift_strength
    figures/layers_<source>_<model>.png    heatmaps of the mean effect, condition (rows) x layer (columns), one
                                           panel per field; patch / frame: also loc_auroc - 0.5
"""
import argparse
import os
import sys

import numpy as np
import yaml

from data import static_synth as ss
from scripts.degradation_study import (NAN, auroc_two, keep_scene, nanmean, patch_region, print_table,
                                       summarize, synth_items, write_csv)

SOURCES = ("real", "sweep", "frame", "patch")
MODELS = ("vggt4d", "easi3r")
SYNTH_MODE = {"sweep": "all", "frame": "frame", "patch": "patch"}
EASI3R_PREFIX = "easi3r_term_"


# ----------------------------------------------------------------------------- cues
def cue_fields(z, model):
    """-> list of (cache key, field name, per_layer?) present in an open cache."""
    out = []
    for k in sorted(z.files):
        if model == "vggt4d" and k.startswith("layer_"):
            out.append((k, k[len("layer_"):], True))
        elif model == "vggt4d" and k.startswith("term_"):
            out.append((k, k, False))
        elif model == "easi3r" and k.startswith(EASI3R_PREFIX):
            out.append((k, "term_" + k[len(EASI3R_PREFIX):], False))
    return out


def in_vggt4d_band(field, layer):
    from run.vggt4d_layers import VGGT4D_TERMS
    if layer is None or "_" not in field:
        return False
    pair, stat = field.split("_", 1)
    return any(p == pair and s == stat and layer in rng for p, s, rng in VGGT4D_TERMS.values())


def to_grid(region, hw):
    """(S, H, W) bool -> (S, h, w): block majority when the grid divides, else nearest neighbour."""
    S, H, W = region.shape
    h, w = hw
    if (H, W) == (h, w):
        return region
    if H % h == 0 and W % w == 0:
        return region.reshape(S, h, H // h, w, W // w).mean((2, 4)) > 0.5
    yi = np.minimum((np.arange(h) + 0.5) * H / h, H - 1).astype(int)
    xi = np.minimum((np.arange(w) + 0.5) * W / w, W - 1).astype(int)
    return region[:, yi][:, :, xi]


def effect(d, c):
    sd = float(np.std(c))
    return float((np.mean(d) - np.mean(c)) / (sd + 1e-8)) if d.size and c.size else NAN


def cue_metrics(c, d, region, n_rank):
    """c, d: (S, h, w) float32 clean / degraded cue; region (S, h, w) bool or None."""
    ok = np.isfinite(c) & np.isfinite(d)
    e = effect(d[ok], c[ok])
    a = auroc_two(d[ok], c[ok], n_rank)
    out = {"effect": e, "abs_effect": abs(e), "shift_auroc": a, "shift_strength": abs(a - 0.5) * 2}
    if region is not None:
        r_in, r_out = region & ok, ~region & ok
        sd = float(np.std(c[ok])) + 1e-8
        out["effect_in"] = float((d[r_in].mean() - c[r_in].mean()) / sd) if r_in.any() else NAN
        out["effect_out"] = float((d[r_out].mean() - c[r_out].mean()) / sd) if r_out.any() else NAN
        out["loc_auroc"] = auroc_two(d[r_in], d[r_out], n_rank)
        out["loc_auroc_ref"] = auroc_two(c[r_in], c[r_out], n_rank)
        out["loc_gain"] = abs(out["loc_auroc"] - 0.5) - abs(out["loc_auroc_ref"] - 0.5)
    return out


def compare_caches(p_clean, p_deg, model, region_full, n_rank):
    """-> list of per-(field, layer) metric dicts. region_full: (S, H, W) bool at VGGT's pixel grid or None."""
    rows = []
    with np.load(p_clean, allow_pickle=False) as zc, np.load(p_deg, allow_pickle=False) as zd:
        for key, field, per_layer in cue_fields(zc, model):
            if key not in zd.files:
                continue
            c, d = zc[key].astype(np.float32), zd[key].astype(np.float32)
            if c.shape != d.shape:
                raise ValueError(f"{key}: {c.shape} vs {d.shape}")
            hw = c.shape[-2:]
            reg = None if region_full is None else to_grid(region_full, hw)
            if per_layer:
                for layer in range(c.shape[1]):
                    rows.append({"field": field, "layer": layer, "in_vggt4d_band": in_vggt4d_band(field, layer),
                                 **cue_metrics(c[:, layer], d[:, layer], reg, n_rank)})
            else:
                rows.append({"field": field, "layer": "", "in_vggt4d_band": "",
                             **cue_metrics(c, d, reg, n_rank)})
    return rows


# ----------------------------------------------------------------------------- pairs
def real_pairs(cfg, model, args):
    import glob
    for p_deg in sorted(glob.glob(os.path.join(cfg["cache_root"], model, "realx3d", "*__train.npz"))):
        cond, scene, _ = os.path.basename(p_deg)[:-4].split("__")
        part, keep = keep_scene(scene, args)
        p_clean = p_deg[:-len("__train.npz")] + "__val.npz"
        if keep and cond not in ss.NOT_STATIC and os.path.exists(p_clean):
            yield {"condition": cond, "type": cond, "severity": "", "scene": scene, "partition": part,
                   "clean": p_clean, "deg": p_deg, "region": None}


def synth_pairs(cfg, model, source, args):
    for it in synth_items(cfg["cache_root"], model, (SYNTH_MODE[source],), args):
        if not os.path.exists(it["ref"]):
            print(f"  {source} {model}: no clean reference {it['ref']}")
            continue
        region = None
        if source in ("frame", "patch"):
            with np.load(it["path"], allow_pickle=False) as z:
                ref_key = "dynamic_score" if "dynamic_score" in z.files else None
                shape = z[ref_key].shape if ref_key else None
            try:
                region = patch_region(cfg["cache_root"], it["scene"], it["condition"], shape) if shape else None
            except (FileNotFoundError, ValueError) as e:
                print(f"  {source} {model} {it['condition']}/{it['scene']}: {e}")
                continue
        yield {"condition": it["condition"], "type": it["type"], "severity": it["severity"], "scene": it["scene"],
               "partition": it["partition"], "clean": it["ref"], "deg": it["path"], "region": region}


# ----------------------------------------------------------------------------- outputs
def ranking(summ, top_k):
    out = []
    groups = {}
    for s in summ:
        groups.setdefault((s["source"], s["model"], s["condition"], s["type"], s["severity"]), []).append(s)
    for (source, model, cond, typ, sev), rs in groups.items():
        rs = sorted((r for r in rs if np.isfinite(r["shift_strength_mean"])), key=lambda r: -r["shift_strength_mean"])
        for rank, r in enumerate(rs[:top_k], 1):
            out.append({"source": source, "model": model, "condition": cond, "type": typ, "severity": sev,
                        "rank": rank, "field": r["field"], "layer": r["layer"],
                        "in_vggt4d_band": r["in_vggt4d_band"], "shift_strength": r["shift_strength_mean"],
                        "shift_auroc": r["shift_auroc_mean"], "effect": r["effect_mean"], "n": r["n"],
                        "loc_auroc": r.get("loc_auroc_mean", NAN)})
    return out


def plot_layers(summ, source, model, fig_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    sel = [s for s in summ if s["source"] == source and s["model"] == model and s["layer"] != ""]
    if not sel:
        return None
    fields = sorted({s["field"] for s in sel})
    conds = sorted({s["condition"] for s in sel})
    L = max(int(s["layer"]) for s in sel) + 1
    metrics = [("effect_mean", "effect", "RdBu_r")]
    if source in ("frame", "patch"):
        metrics.append(("loc_auroc_mean", "loc_auroc - 0.5", "PuOr_r"))
    fig, axes = plt.subplots(len(metrics), len(fields), squeeze=False,
                             figsize=(3.0 * len(fields), 0.25 * len(conds) * len(metrics) + 1.8))
    for mi, (col, label, cmap) in enumerate(metrics):
        for fi, field in enumerate(fields):
            grid = np.full((len(conds), L), np.nan)
            for s in sel:
                if s["field"] == field:
                    v = s.get(col, NAN)
                    grid[conds.index(s["condition"]), int(s["layer"])] = v - 0.5 if col == "loc_auroc_mean" else v
            lim = np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 1.0
            ax = axes[mi][fi]
            im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
            band = [layer for layer in range(L) if in_vggt4d_band(field, layer)]
            for layer in band:
                ax.axvline(layer, color="black", lw=0.4, alpha=0.4)
            ax.set_title(f"{field}: {label}", fontsize=8)
            ax.set_xlabel("global layer", fontsize=7)
            ax.set_yticks(range(len(conds)), conds if fi == 0 else [""] * len(conds), fontsize=6)
            ax.tick_params(axis="x", labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.05).ax.tick_params(labelsize=6)
    fig.suptitle(f"{model}, {source}: per-layer response to degradation. effect = (deg - clean) / std_clean; "
                 "loc_auroc - 0.5 > 0 = the cue marks the degraded region; lines = VGGT4D's layer bands; "
                 "one colour scale per panel", fontsize=8)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, f"layers_{source}_{model}.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"  -> {p}")
    return p


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Per-layer response of the attention cues to degradation.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--include_heldout", action="store_true")
    ap.add_argument("--rank_pixels", type=int, default=50_000, help="tokens / pixels per side for each AUROC")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--out_dir", default=None, help="default <cache_root>/analysis/layer_study")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    out_dir = args.out_dir or os.path.join(cfg["cache_root"], "analysis", "layer_study")
    rows = []
    for source in args.sources:
        for model in args.models:
            pairs = real_pairs(cfg, model, args) if source == "real" else synth_pairs(cfg, model, source, args)
            n = 0
            for pr in pairs:
                try:
                    res = compare_caches(pr["clean"], pr["deg"], model, pr["region"], args.rank_pixels)
                except (ValueError, KeyError, OSError) as e:
                    print(f"  {source} {model} {pr['condition']}/{pr['scene']}: {e}")
                    continue
                if not res:
                    continue
                n += 1
                meta = {k: pr[k] for k in ("condition", "type", "severity", "scene", "partition")}
                rows += [{"source": source, "model": model, **meta, **r} for r in res]
            print(f"  {source:5s} {model:6s}: {n} cache pairs with attention cues")
    if not rows:
        print("  no cache pairs with per-layer / term fields (VGGT4D cache v2, Easi3R caches)")
        return None
    write_csv(rows, os.path.join(out_dir, "layer_effects.csv"))
    values = ["effect", "abs_effect", "shift_auroc", "shift_strength", "effect_in", "effect_out", "loc_auroc",
              "loc_auroc_ref", "loc_gain"]
    summ = summarize(rows, ("source", "model", "condition", "type", "severity", "field", "layer", "in_vggt4d_band"),
                     values)
    summ.sort(key=lambda s: (s["source"], s["model"], s["condition"], s["field"],
                             -1 if s["layer"] == "" else int(s["layer"])))
    write_csv(summ, os.path.join(out_dir, "layer_summary.csv"))
    rank = ranking(summ, args.top_k)
    write_csv(rank, os.path.join(out_dir, "layer_ranking.csv"))
    print_table([r for r in rank if r["rank"] <= 3],
                ["source", "model", "condition", "rank", "field", "layer", "in_vggt4d_band", "shift_strength",
                 "effect", "loc_auroc"],
                "cues that respond most to each degradation (top 3 by shift_strength)")
    band = {}
    for s in summ:
        if s["layer"] != "":
            band.setdefault((s["source"], s["model"], bool(s["in_vggt4d_band"])), []).append(s["shift_strength_mean"])
    print_table([{"source": k[0], "model": k[1], "in_vggt4d_band": k[2], "mean_shift_strength": nanmean(v)}
                 for k, v in sorted(band.items())],
                ["source", "model", "in_vggt4d_band", "mean_shift_strength"],
                "VGGT4D's own layer bands vs the other layers")
    for source in args.sources:
        for model in args.models:
            plot_layers(summ, source, model, os.path.join(out_dir, "figures"))
    return summ


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
