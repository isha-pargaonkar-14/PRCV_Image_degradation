"""
Demo: the project's two methods on a few precomputed sequences, on a laptop CPU (no GPU, no torch).

    python -m scripts.demo --data demo_data --out demo_out
    python -m scripts.demo --data demo_data --out demo_out --parts A        # only Part A (or B)

Both methods are training-free; what is "fitted" are small JSON files (a fixed score scale, thresholds, a
logistic regression, Isha's degradation score) that ship with the downloads. The networks themselves (VGGT4D,
Easi3R) ran on a GPU when the caches were made; this demo starts from their saved outputs (the .npz caches) and
runs everything after that: the derived motion scores, the fusion, the thresholds, the degradation score and
the mask correction. Nothing here imports torch (every heavy import in the code it calls is lazy).

Inputs (--data, the two archives extracted there; see README "Demo"):
    <data>/demo_assets/cache/vggt4d/sintel/temple_2.npz, temple_2__dynamic__motion_blur_3.npz
    <data>/demo_assets/cache/degscore/sintel/<same names>.npz           degradation cue files
    <data>/demo_assets/cache/gt_masks/sintel/temple_2.npz               GT motion masks (data/sintel_masks.py)
    <data>/demo_assets/results/score_scales.json, thresholds.json, thresholds_adaptive.json,
                               degscore_model.json, fusion/vggt4d.json
    <data>/hinoki_demo/cache/{vggt4d,vggt4d_rerun,vggt4d_da,easi3r,degscore}/realx3d/smoke__Hinoki__{train,val}.npz
    <data>/hinoki_demo/cache/results/degscore_model.json, realx3d_{vggt4d,vggt4d_rerun,vggt4d_da}.csv
    The code reads its fitted files from <cache_root>/results, but demo_assets/results sits NEXT TO cache/. Part A
    therefore runs on <out>/_cache_root: links (symlink, or a directory junction on Windows, or a copy if
    neither works) to the cache folders plus a COPY of results/, so the downloaded files are never modified.

Part A (Preeta, motion; Sintel temple_2: held-out scene, moving camera), clean and motion blur 3:
    scores   vggt4d_global (VGGT4D attention, fixed train-fitted scale), geometric (reprojection consistency),
             fused_rule_mean, fused_lr_deg (eval/fusion.py), through eval/mask_scores.py / eval/fusion.py
    masks    at the tuned fixed threshold (thresholds.json) and the adaptive t0 * g(d) (thresholds_adaptive.json,
             d = Isha's degradation score; eval/adaptive_threshold.py)
    metrics  IoU, miss rate, FPR (eval/mask.py, pooled over the sequence's valid GT pixels), AP, AUROC (same
             subsampling rule as eval/run_mask_eval.py)
    out      part_a_sintel.md, part_a_metrics.csv, part_a_clean.png, part_a_motion_blur_3.png
Part B (Isha, degradation; RealX3D Hinoki, real smoke: held-out scene, UNSEEN degradation type), her final
settings: variant only_dark_channel, tau from degscore_model.json for each mask spec:
    VGGT4D dyn_mask_stage1 and Easi3R dynamic_mask_easi3r before / after degscore.correct_mask (static scene:
    every flagged pixel is a false positive, FPR = mask.mean()), checked against the reported numbers;
    vggt4d_da vs vggt4d_rerun (VGGT4D stage 2 re-run with the corrected / its own mask): mask_used side by side
    and the Hinoki pose / depth rows of realx3d_vggt4d_rerun.csv vs realx3d_vggt4d_da.csv
    out      part_b_hinoki.md, part_b_fpr.csv, part_b_hinoki.png, part_b_rerun_vs_da.png
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

import numpy as np

ONEDRIVE = ("https://northeastern-my.sharepoint.com/:f:/g/personal/chatterjee_pre_northeastern_edu/"
            "IgCHqoJfEYzUTbrIsjpYgElUAYvt7ZEIu_mF7gLEqzA-UsU?e=ScsEne")

# ----------------------------------------------------------------------------- Part A settings
A_DIR = "demo_assets"
A_MODEL = "vggt4d"
A_DATASET = "sintel"
A_SCENE = "temple_2"
A_CONDITION = "dynamic__motion_blur_3"
A_SEQUENCES = (("clean", A_SCENE), ("motion_blur_3", f"{A_SCENE}__{A_CONDITION}"))
A_SCORES = {"vggt4d_global": "attention (VGGT4D, fixed scale)",
            "geometric": "geometric (reprojection)",
            "fused_rule_mean": "fusion: mean rule",
            "fused_lr_deg": "fusion: regression + degradation"}
A_FUSED = ("fused_rule_mean", "fused_lr_deg")
A_RESULTS = ("score_scales.json", "thresholds.json", "thresholds_adaptive.json", "degscore_model.json",
             os.path.join("fusion", f"{A_MODEL}.json"))
# held-out Sintel mean IoU (full evaluation, all held-out scenes, clean, fixed thresholds), cited in the caption
HELDOUT_IOU = {"fusion": 0.449, "geometric": 0.370, "attention": 0.311}
RANK_MAX_PIXELS = 4_000_000            # eval/run_mask_eval.py --rank_max_pixels default
RUNTIME_ROOT = "_cache_root"

# ----------------------------------------------------------------------------- Part B settings
B_DIR = "hinoki_demo"
B_DATASET = "realx3d"
B_VARIANT = "only_dark_channel"
B_SMOKE, B_CLEAN = "smoke__Hinoki__train", "smoke__Hinoki__val"
B_SPECS = {"VGGT4D": ("vggt4d", "dyn_mask_stage1", "vggt4d:dyn_mask_stage1"),
           "Easi3R": ("easi3r", "dynamic_mask_easi3r", "easi3r:dynamic_mask_easi3r")}
# reported static FPR (%) on the smoke capture, before -> after the correction
B_EXPECTED = {"VGGT4D": ("9.2", "0.06"), "Easi3R": ("17.0", "0")}
B_CSV_MODELS = ("vggt4d_rerun", "vggt4d_da")
B_GEOM_COLS = ("ATE", "RPE_trans", "RPE_rot_deg", "AUC@30", "RRA@15", "RTA@15", "depth_AbsRel",
               "depth_delta<1.25", "geom_Chamfer", "geom_F-score")
GEOM_BARELY = 0.05                     # "barely changes": every pose / depth / geometry metric within 5 % relative


# ============================================================================= small helpers
def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def pct(v, nd=2):
    return "n/a" if v is None or not math.isfinite(v) else f"{100 * v:.{nd}f} %"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def need_files(paths, what):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{what}: missing\n  " + "\n  ".join(missing) +
                         f"\nDownload the archives from {ONEDRIVE}\nand extract them into the --data folder "
                         "(README, section Demo).")


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def image_hwc(images, i):
    from scripts.mask_figures import to_hwc_uint8
    return None if images is None else to_hwc_uint8(images[i])


# ============================================================================= Part A: the runtime cache root
def _remove(p):
    """Remove a link / junction (never its target) or a directory / file this demo made."""
    if os.path.islink(p) or getattr(os.path, "isjunction", lambda _: False)(p):
        try:
            os.unlink(p)
        except OSError:
            os.rmdir(p)
    elif os.path.isdir(p):
        try:
            shutil.rmtree(p)
        except OSError:                          # a junction on Python < 3.12: rmtree refuses, rmdir unlinks
            os.rmdir(p)
    elif os.path.exists(p):
        os.remove(p)


def _link_dir(src, dst):
    """Link dst -> src: symlink, else (Windows without developer mode) a directory junction, else a copy."""
    try:
        os.symlink(src, dst, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError, AttributeError):
        pass
    if os.name == "nt":
        try:
            import _winapi
            _winapi.CreateJunction(src, dst)
            return "junction"
        except Exception:
            pass
    shutil.copytree(src, dst)
    return "copy"


def part_a_cache_root(assets, out):
    """-> (cache_root, how). <assets>/cache/results if it exists (then nothing is linked); else <out>/_cache_root
    with links to <assets>/cache/<sub> and a copy of <assets>/results."""
    cache = os.path.abspath(os.path.join(assets, "cache"))
    if os.path.isdir(os.path.join(cache, "results")):
        return cache, "results inside cache/"
    root = os.path.abspath(os.path.join(out, RUNTIME_ROOT))
    if os.path.lexists(root):
        for e in os.listdir(root):
            _remove(os.path.join(root, e))
    os.makedirs(root, exist_ok=True)
    how = set()
    for sub in sorted(os.listdir(cache)):
        if os.path.isdir(os.path.join(cache, sub)):
            how.add(_link_dir(os.path.join(cache, sub), os.path.join(root, sub)))
    shutil.copytree(os.path.join(assets, "results"), os.path.join(root, "results"))
    return root, f"{root}: cache folders by {'/'.join(sorted(how))}, results/ copied"


# ============================================================================= Part A: scores, masks, metrics
def prepare_scores(cfg):
    """{key: prepared} from the shipped files only (fit_if_missing=False: nothing is ever fitted here)."""
    from eval.mask_scores import prepare_score
    prep = {}
    for key in A_SCORES:
        try:
            p = prepare_score(cfg, A_MODEL, key, fit_if_missing=False, percentiles=None)
        except (ValueError, KeyError, FileNotFoundError) as e:
            raise SystemExit(f"Part A: cannot use the shipped fit of {key}: {e}")
        if p is None:
            raise SystemExit(f"Part A: no saved fit for {key} in {cfg['cache_root']}/results")
        prep[key] = p
    return prep


def prepare_thresholds(cfg):
    """-> ({key: t0}, {key: prepared adaptive fit or None}, {key: why not})."""
    from eval.adaptive_threshold import prepare_adaptive
    from eval.run_mask_eval import clean_threshold, load_thresholds
    th = load_thresholds(cfg["cache_root"])
    t0, ad, why = {}, {}, {}
    for key in A_SCORES:
        t0[key] = clean_threshold(th, A_MODEL, key)
        if t0[key] is None:
            raise SystemExit(f"Part A: no tuned threshold for {A_MODEL} / {key} in results/thresholds.json")
        try:
            ad[key] = prepare_adaptive(cfg, A_MODEL, key)
        except SystemExit as e:                  # no adaptive fit for this key: reported at its fixed threshold
            ad[key], why[key] = None, str(e)
    return t0, ad, why


def load_gt(cache_root, scene, names, shape):
    """GT dynamic / valid (S,H,W) bool from <cache_root>/gt_masks/sintel/<scene>.npz, in the cache's frame order."""
    p = os.path.join(cache_root, "gt_masks", A_DATASET, scene + ".npz")
    with np.load(p, allow_pickle=False) as m:
        gnames = [str(n) for n in m["frame_names"]]
        missing = [n for n in names if n not in gnames]
        if missing:
            raise SystemExit(f"{p}: no GT for frames {missing[:3]}...")
        idx = [gnames.index(n) for n in names]
        dyn, valid = m["dynamic"][idx].astype(bool), m["valid"][idx].astype(bool)
    if dyn.shape != tuple(shape):
        raise SystemExit(f"{p}: GT {dyn.shape} vs scores {tuple(shape)}")
    return dyn, valid


def sequence_scores(z, prep):
    """{key: (S,H,W) float32} of one open cache. The fused keys share one computation of their cues
    (eval.fusion.raw_cues, then fuse, = fused_score for each key)."""
    from eval.fusion import fuse, needed_cues, raw_cues
    from eval.mask_scores import load_score
    out = {k: np.asarray(load_score(z, k, prep[k]), np.float32) for k in A_SCORES if k not in A_FUSED}
    ctx = prep["fused_lr_deg"]["ctx"]
    want = set().union(*(needed_cues(prep[k]["fusion"], k) for k in A_FUSED))
    cues = raw_cues(z, ctx, want)
    for k in A_FUSED:
        out[k] = np.asarray(fuse(cues, k, prep[k]["fusion"]), np.float32)
    return out


def rank(score, gt, valid):
    from eval.mask import rank_inputs, ranking_metrics
    s, y, n, _ = rank_inputs(score, gt, valid, RANK_MAX_PIXELS, np.random.default_rng(0))
    return ranking_metrics(s, y)


def mean_on(x, m):
    return float(x[m].mean()) if m.any() else float("nan")


def run_sequence(cfg, label, seq, prep, t0, ad, frames=None, n_frames=3):
    """Scores, fixed / adaptive masks and metrics of one sequence -> dict (incl. the panels of the chosen frames)."""
    from eval.adaptive_threshold import adaptive_threshold
    from eval.mask import binarize, mask_metrics
    from scripts.mask_figures import choose_frames
    root = cfg["cache_root"]
    path = os.path.join(root, A_MODEL, A_DATASET, seq + ".npz")
    t = time.time()
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["frame_names"]]
        images = np.asarray(z["images"]) if "images" in z.files else None
        scores = sequence_scores(z, prep)
        shape = next(iter(scores.values())).shape
        gt, valid = load_gt(root, A_SCENE, names, shape)
        thr, deg = {}, None
        for k in A_SCORES:
            if ad[k] is not None:
                thr[k], d = adaptive_threshold(z, ad[k], shape, valid)
                deg = d if deg is None else deg
    if deg is None:                              # no adaptive fit at all: show the fusion's degradation cue
        from degscore import sequence_score
        deg = sequence_score(root, A_DATASET, seq, prep["fused_lr_deg"]["ctx"]["deg_scorer"])
    if frames is None:
        frames = choose_frames(valid, n_frames)
    rows, panels = [], {"names": [names[i] for i in frames], "images": [image_hwc(images, i) for i in frames],
                        "gt": gt[frames], "valid": valid[frames], "deg": np.asarray(deg)[frames], "masks": {}}
    for k, s in scores.items():
        ap, au = rank(s, gt, valid)
        common = {"sequence": seq, "condition": label, "score_key": k, "ap": ap, "auroc": au,
                  "mean_score_moving": mean_on(s, gt & valid), "mean_score_static": mean_on(s, ~gt & valid),
                  "deg_mean": mean_on(np.nan_to_num(np.asarray(deg, np.float32)), valid)}
        modes = [("fixed", t0[k])] + ([("adaptive", thr[k])] if k in thr else [])
        for mode, th in modes:
            _, m = mask_metrics(s, gt, valid, th)
            pred = binarize(s[frames], th if np.ndim(th) == 0 else th[frames])
            panels["masks"][(k, mode)] = (pred, m)
            rows.append({**common, "threshold_mode": mode,
                         "threshold_mean": float(th) if np.ndim(th) == 0 else mean_on(th, valid),
                         "iou": m["iou"], "miss_rate": m["miss_rate"], "fpr": m["fpr"],
                         "flagged_frac": m["n_pred_dyn"] / max(m["n_valid"], 1),
                         "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]})
        if k not in thr:
            rows.append({**common, "threshold_mode": "adaptive (no fit)", "threshold_mean": float("nan"),
                         "iou": float("nan"), "miss_rate": float("nan"), "fpr": float("nan"),
                         "flagged_frac": float("nan")})
    # pixels attention misses that the geometric score catches (fixed thresholds)
    att = scores["vggt4d_global"] > t0["vggt4d_global"]
    geo = scores["geometric"] > t0["geometric"]
    missed = gt & valid & ~att
    extra = {"att_missed": int(missed.sum()), "geo_catches": int((missed & geo).sum()),
             "n_frames": len(names), "seconds": time.time() - t}
    return {"label": label, "seq": seq, "rows": rows, "panels": panels, "frames": frames, "extra": extra}


def draw_part_a(res, t0, out_png):
    from scripts.mask_figures import COLORS, confusion_overlay, gt_panel
    plt = pyplot()
    from matplotlib.patches import Patch
    p = res["panels"]
    rows = [("image", None), ("GT motion", None), ("degradation d", None)]
    rows += [(k, mode) for k in A_SCORES for mode in ("fixed", "adaptive") if (k, mode) in p["masks"]]
    nf = len(p["names"])
    H, W = p["gt"].shape[1:]
    fig, axes = plt.subplots(len(rows), nf, figsize=(3.6 * nf, 3.6 * H / W * len(rows) + 1.2),
                             squeeze=False)
    for c in range(nf):
        for r, (k, mode) in enumerate(rows):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if k == "image":
                img = p["images"][c]
                ax.imshow(img if img is not None else np.zeros((H, W, 3), np.uint8))
                ax.set_title(p["names"][c], fontsize=9)
            elif k == "GT motion":
                ax.imshow(gt_panel(p["gt"][c], p["valid"][c]))
            elif k == "degradation d":
                ax.imshow(np.nan_to_num(p["deg"][c]), cmap="magma", vmin=0, vmax=1)
            else:
                pred, m = p["masks"][(k, mode)]
                ax.imshow(confusion_overlay(p["images"][c], pred[c], p["gt"][c], p["valid"][c]))
            if c == 0:
                if k in A_SCORES:
                    m = p["masks"][(k, mode)][1]
                    th = f"t={t0[k]:.3g}" if mode == "fixed" else "t=t0·g(d)"
                    label = (f"{k}\n{mode} {th}\nIoU {fmt(m['iou'], 2)}  miss {fmt(m['miss_rate'], 2)}\n"
                             f"FPR {fmt(m['fpr'], 3)}")
                else:
                    label = k if k != "degradation d" else "degradation d\n(0 black - 1 bright)"
                ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
    handles = [Patch(color=np.array(COLORS[n]) / 255, label=lab) for n, lab in
               (("tp", "moving, flagged (TP)"), ("fp", "static, flagged (FP)"), ("fn", "moving, missed (miss)"),
                ("invalid", "no GT (not scored)"))]
    top = 1 - 0.9 / fig.get_figheight()          # ~0.9 inch for the title and the legend
    fig.suptitle(f"Part A - Sintel {A_SCENE} (held-out scene), {res['label']}: VGGT4D motion scores; metrics over "
                 "the whole sequence", fontsize=10, y=1 - 0.15 / fig.get_figheight(), va="top")
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.45 / fig.get_figheight()))
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def _finite(*xs):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def scene_fusion_claim(aps, ious, fprs):
    """The fusion caption for THIS scene (clean, fixed thresholds): geometry ranks motion best (highest AP of the
    four scores), the best fused score gives the best mask (highest IoU of the four), both beat attention in IoU
    and AP, and geometry's FPR is above the best fused score's (it flags more background); any undefined metric
    fails the check. The overall result is the held-out average (HELDOUT_IOU), cited, not recomputed."""
    att, geo = "vggt4d_global", "geometric"
    fused = max(A_FUSED, key=lambda k: ious[k] if _finite(ious[k]) else -1)
    ok = (_finite(*ious.values(), *aps.values(), fprs[geo], fprs[fused])
          and aps[geo] >= max(aps.values())
          and ious[fused] >= max(ious.values())
          and ious[geo] > ious[att] and aps[geo] > aps[att]
          and ious[fused] > ious[att] and aps[fused] > aps[att]
          and fprs[geo] > fprs[fused])
    overall = ", ".join(f"{v:.3f} {k}" for k, v in HELDOUT_IOU.items())
    vals = "; ".join(f"{k} {fmt(ious[k])} / {fmt(aps[k])} / {pct(fprs[k], 1)}" for k in A_SCORES)
    return (f"On {A_SCENE} attention nearly fails; geometry ranks motion best (highest AP), but at the tuned "
            "thresholds the fusion gives the best mask (highest IoU), since geometry also flags much of the distant "
            "background while the fusion keeps false positives low. This matches the held-out averages "
            f"(IoU {overall}).",
            f"clean, fixed thresholds: IoU / AP / FPR {vals}. Best fused mask: {fused}. (Held-out averages: full "
            "evaluation, not recomputed by this demo.)", ok)


def part_a_claims(rows, extra):
    """The four captions, each with the check on this run's numbers."""
    def get(cond, key, mode, col):
        for r in rows:
            if r["condition"] == cond and r["score_key"] == key and r["threshold_mode"] == mode:
                return r[col]
        return float("nan")
    out = []
    ex = extra["clean"]
    att_m, geo_m = get("clean", "vggt4d_global", "fixed", "miss_rate"), get("clean", "geometric", "fixed", "miss_rate")
    caught = ex["geo_catches"] / ex["att_missed"] if ex["att_missed"] else float("nan")
    out.append(("Geometry finds the small movers attention misses on this scene.",
                f"clean, fixed thresholds: attention misses {pct(att_m, 1)} of the moving pixels, geometric "
                f"{pct(geo_m, 1)}; of the {ex['att_missed']} moving pixels attention misses, the geometric score "
                f"flags {pct(caught, 1)}.", geo_m < att_m))
    aps = {k: get("clean", k, "fixed", "ap") for k in A_SCORES}
    ious = {k: get("clean", k, "fixed", "iou") for k in A_SCORES}
    fprs = {k: get("clean", k, "fixed", "fpr") for k in A_SCORES}
    out.append(scene_fusion_claim(aps, ious, fprs))
    shrink = {k: (get("clean", k, "fixed", "mean_score_moving"), get("motion_blur_3", k, "fixed", "mean_score_moving"))
              for k in A_SCORES}
    shrunk = [k for k, (a, b) in shrink.items() if b < a]
    out.append(("Under motion blur the scores of the moving pixels shrink, so a fixed threshold misses more motion.",
                "mean score on GT-moving pixels, clean -> blur: " +
                "; ".join(f"{k} {fmt(a)} -> {fmt(b)}" for k, (a, b) in shrink.items()) + ".",
                len(shrunk) == len(A_SCORES)))
    rec = [(k, get("motion_blur_3", k, "fixed", "miss_rate"), get("motion_blur_3", k, "adaptive", "miss_rate"),
            get("motion_blur_3", k, "fixed", "fpr"), get("motion_blur_3", k, "adaptive", "fpr"))
           for k in A_SCORES]
    rec = [r for r in rec if math.isfinite(r[2])]
    ok = bool(rec) and all(r[2] <= r[1] and r[4] >= r[3] for r in rec)
    out.append(("The adaptive threshold t0·g(d) lowers the threshold where Isha's degradation score is high: it "
                "recovers motion at the cost of extra false positives.",
                "motion blur 3, fixed -> adaptive: " + "; ".join(
                    f"{k} miss {pct(a, 1)} -> {pct(b, 1)}, FPR {pct(c, 2)} -> {pct(d, 2)}" for k, a, b, c, d in rec)
                + "." if rec else "no adaptive fit shipped.", ok))
    return out


def part_a(data, out, n_frames):
    assets = os.path.join(data, A_DIR)
    need_files([os.path.join(assets, "cache", A_MODEL, A_DATASET, s + ".npz") for _, s in A_SEQUENCES] +
               [os.path.join(assets, "cache", "degscore", A_DATASET, s + ".npz") for _, s in A_SEQUENCES] +
               [os.path.join(assets, "cache", "gt_masks", A_DATASET, A_SCENE + ".npz")] +
               [os.path.join(assets, "results", f) for f in A_RESULTS], "Part A")
    root, how = part_a_cache_root(assets, out)
    print(f"Part A: cache root {how}")
    cfg = {"cache_root": root}
    from data.splits import partition
    from eval.mask_scores import read_scales
    prep = prepare_scores(cfg)
    t0, ad, why = prepare_thresholds(cfg)
    results, frames = [], None
    for label, seq in A_SEQUENCES:
        r = run_sequence(cfg, label, seq, prep, t0, ad, frames, n_frames)
        frames = r["frames"]                     # the same frames for both conditions
        results.append(r)
        print(f"  {seq}: {r['extra']['n_frames']} frames, {r['extra']['seconds']:.1f} s")
        draw_part_a(r, t0, os.path.join(out, f"part_a_{label}.png"))
    rows = [x for r in results for x in r["rows"]]
    write_csv(os.path.join(out, "part_a_metrics.csv"), rows)

    scale = read_scales(root).get(A_MODEL, {}).get("vggt4d_global", {})
    geo = read_scales(root).get(A_MODEL, {}).get("geometric", {})
    fus = prep["fused_lr_deg"]["fusion"]
    claims = part_a_claims(rows, {r["label"]: r["extra"] for r in results})
    table = [[k, r["condition"].replace("_", " "), r["threshold_mode"],
              fmt(r["threshold_mean"], 4), fmt(r["iou"]), pct(r["miss_rate"], 1), pct(r["fpr"], 2),
              fmt(r["ap"]), fmt(r["auroc"]), fmt(r["mean_score_moving"])]
             for k in A_SCORES for r in rows if r["score_key"] == k]
    md = [f"# Part A - motion masks on Sintel {A_SCENE}, clean vs motion blur 3",
          "",
          f"Scene `{A_SCENE}` is in the **{partition(A_DATASET, A_SCENE)}** partition (configs/splits.yaml): no "
          "scale, threshold or fit below saw it. The camera moves, so a static pixel still moves in the image; "
          "a motion score has to separate object motion from camera motion. The VGGT4D outputs were computed on "
          "a GPU and ship as caches; everything below runs from them on the CPU.",
          "",
          "Scores (all in [0, 1], higher = moving):",
          f"- `vggt4d_global`: VGGT4D's attention product with each term scaled by ONE fixed scale fitted on "
          f"{scale.get('n_sequences', '?')} train sequences (percentiles {scale.get('percentiles', '?')}, "
          "results/score_scales.json) instead of per-frame min-max, so the same threshold means the same thing "
          "in every frame, scene and degradation.",
          f"- `geometric`: VGGT4D's own depth reprojected into the k={geo.get('k', '?')} nearest frames with "
          f"its predicted poses; a pixel whose depth disagrees is moving (sigma {fmt(geo.get('sigma'), 4)}, "
          "fitted on train static pixels).",
          "- `fused_rule_mean`: mean of the two after mapping each through its train CDF.",
          f"- `fused_lr_deg`: logistic regression on attention, geometry, depth confidence, camera parallax "
          f"and Isha's degradation score ({fus.get('n_train_sequences', '?')} train sequences, "
          "results/fusion/vggt4d.json).",
          "",
          "Thresholds: **fixed** = tuned on train scenes (results/thresholds.json); **adaptive** = "
          "t0 · g(d), lowered where the degradation score d is high (results/thresholds_adaptive.json). "
          "AP / AUROC do not depend on the threshold. Mean degradation score d over the valid pixels: " +
          ", ".join(f"{r['condition'].replace('_', ' ')} {fmt(r['deg_mean'])}" for r in rows
                    if r["score_key"] == "vggt4d_global" and r["threshold_mode"] == "fixed") + ".",
          "",
          md_table(["score", "condition", "threshold", "t (mean)", "IoU", "miss rate", "FPR", "AP", "AUROC",
                    "mean score on moving px"], table),
          "",
          "## What the figures show",
          "",
          "`part_a_clean.png`, `part_a_motion_blur_3.png`: one column per frame; rows = image, GT motion "
          "(white, grey = no GT), Isha's degradation score d, then each score's mask at the fixed and the "
          "adaptive threshold: green = moving and flagged, orange = static but flagged (false positive), "
          "blue = moving but missed. The row labels give the sequence's IoU / miss rate / FPR.",
          ""]
    for i, (claim, evidence, ok) in enumerate(claims, 1):
        md.append(f"{i}. **{claim}** {evidence} {'' if ok else '*(Not the case on this run: see the table.)*'}")
    if why:
        md += ["", "No usable adaptive fit for: " + ", ".join(f"`{k}`" for k in why) + " (fixed threshold only):"]
        md += [f"- `{k}`: {w.splitlines()[0]}" for k, w in why.items()]
    with open(os.path.join(out, "part_a_sintel.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("  " + "\n  ".join(f"[{'ok' if ok else 'differs'}] {c}" for c, _, ok in claims))
    return rows


# ============================================================================= Part B
def b_path(root, model, name):
    return os.path.join(root, model, B_DATASET, name + ".npz")


def degradation_map(root, name, z, sc, window):
    """Isha's only_dark_channel P(degraded), from the cue file, or from RGB on the CPU if it is missing."""
    from degscore.data import cue_path, load_cues
    p = cue_path(root, B_DATASET, name)
    if os.path.exists(p):
        return sc.score(load_cues(p)), "cue file"
    from degscore.cues import compute_cues
    conf = z["depth_conf"] if "depth_conf" in z.files else None
    return sc.score(compute_cues(z["images"], conf, window=window, cues=tuple(sc.cues))), "computed from RGB"


def read_csv_rows(path, scene="Hinoki"):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r.get("scene") == scene]


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def matches(value_pct, expected):
    """True if value (in %) rounds to the reported number at its precision."""
    nd = len(expected.split(".")[1]) if "." in expected else 0
    return round(value_pct, nd) == round(float(expected), nd)


def overlay_flagged(image, mask, colour=(0xD5, 0x5E, 0x00), dim=0.45):
    base = np.full(mask.shape, 0.5) if image is None else image.astype(np.float32).mean(-1) / 255.0
    out = np.repeat((base * dim * 255)[..., None], 3, -1)
    out[mask] = colour
    return out.astype(np.uint8)


def part_b(data, out, n_frames):
    from data.splits import is_unseen_degradation, partition
    from data.subsample import evenly_spaced_indices
    from degscore.data import correct_mask
    from degscore.scorer import load_model
    root = os.path.join(data, B_DIR, "cache")
    need_files([b_path(root, "vggt4d", n) for n in (B_SMOKE, B_CLEAN)] + [b_path(root, "easi3r", B_SMOKE)] +
               [os.path.join(root, "results", "degscore_model.json")], "Part B")
    doc = load_model(root)
    if B_VARIANT not in doc["scorers"]:
        raise SystemExit(f"degscore_model.json has no variant {B_VARIANT}")
    sc = doc["scorers"][B_VARIANT]
    window = int(doc.get("window", 15))
    try:
        taus = {lab: float(doc["tau"][B_VARIANT][spec]) for lab, (_, _, spec) in B_SPECS.items()}
    except KeyError as e:
        raise SystemExit(f"degscore_model.json has no tuned tau {e} for {B_VARIANT}")
    t = time.time()
    rows, seq = [], {}
    for name in (B_SMOKE, B_CLEAN):
        with np.load(b_path(root, "vggt4d", name), allow_pickle=False) as z:
            deg, src = degradation_map(root, name, z, sc, window)
            images = np.asarray(z["images"])
            masks = {"VGGT4D": np.asarray(z["dyn_mask_stage1"]).astype(bool)}
        ep = b_path(root, "easi3r", name)
        if os.path.exists(ep):
            with np.load(ep, allow_pickle=False) as e:
                masks["Easi3R"] = np.asarray(e["dynamic_mask_easi3r"]).astype(bool)
        seq[name] = {"deg": deg, "images": images, "before": masks, "after": {}, "cues": src}
        for lab, m in masks.items():
            if m.shape != deg.shape:
                raise SystemExit(f"{lab} mask {m.shape} vs degradation score {deg.shape} for {name}")
            corr = correct_mask(m, deg, taus[lab])
            seq[name]["after"][lab] = corr
            rows.append({"sequence": name, "capture": "smoke" if name == B_SMOKE else "clean", "mask": lab,
                         "tau": taus[lab], "fpr_before": float(m.mean()), "fpr_after": float(corr.mean()),
                         "deg_mean": float(np.nanmean(deg)), "cues": src})
    write_csv(os.path.join(out, "part_b_fpr.csv"), rows)

    # ---- vggt4d_rerun vs vggt4d_da: the stage-2 masks ----
    stage2 = {}
    for m in B_CSV_MODELS:
        p = b_path(root, m, B_SMOKE)
        if os.path.exists(p):
            with np.load(p, allow_pickle=False) as z:
                stage2[m] = {"mask": np.asarray(z["mask_used"]).astype(bool),
                             "source": str(z["mask_source"]) if "mask_source" in z.files else "",
                             "tau": float(z["degscore_tau"]) if "degscore_tau" in z.files else float("nan")}
    agree = None
    if "vggt4d_da" in stage2:
        agree = float((stage2["vggt4d_da"]["mask"] == seq[B_SMOKE]["after"]["VGGT4D"]).mean())
    csv_rows = {m: read_csv_rows(os.path.join(root, "results", f"realx3d_{m}.csv")) for m in B_CSV_MODELS}

    # ---- figures ----
    frames = evenly_spaced_indices(len(seq[B_SMOKE]["deg"]), n_frames)
    draw_part_b(seq, frames, taus, os.path.join(out, "part_b_hinoki.png"))
    if stage2:
        draw_rerun_vs_da(seq[B_SMOKE]["images"], stage2, frames, os.path.join(out, "part_b_rerun_vs_da.png"))

    # ---- summary ----
    smoke = {r["mask"]: r for r in rows if r["sequence"] == B_SMOKE}
    checks = []
    for lab, (b, a) in B_EXPECTED.items():
        if lab in smoke:
            r = smoke[lab]
            ok = matches(100 * r["fpr_before"], b) and matches(100 * r["fpr_after"], a)
            checks.append((lab, b, a, r, ok))
    md = ["# Part B - degradation-aware motion masks on RealX3D Hinoki, real smoke",
          "",
          f"Scene `Hinoki` is in the **{partition(B_DATASET, 'Hinoki')}** partition, and smoke is an **unseen "
          f"degradation type** (unseen: {is_unseen_degradation(B_DATASET, 'smoke')}, configs/splits.yaml): the "
          "degradation score and its tau were fitted without any smoke. Smoke is haze-like (it lifts the dark "
          "channel towards the airlight), which is the **best case** for the `only_dark_channel` score; do not "
          "read these numbers as typical of every degradation.",
          "",
          f"The scene is static, so every pixel a motion mask flags is a false positive: FPR = mask.mean(). "
          f"Correction (degscore.correct_mask): un-flag pixels whose degradation score is above tau "
          f"(variant `{B_VARIANT}`, tau per mask from results/degscore_model.json: " +
          ", ".join(f"{k} {v:g}" for k, v in taus.items()) + f"). Degradation cues: "
          f"{seq[B_SMOKE]['cues']} (smoke), {seq[B_CLEAN]['cues']} (clean).",
          "",
          md_table(["capture", "mask", "tau", "FPR before", "FPR after", "mean degradation score"],
                   [[r["capture"], r["mask"], f"{r['tau']:g}", pct(r["fpr_before"]), pct(r["fpr_after"]),
                     fmt(r["deg_mean"])] for r in rows]),
          "",
          "Check against the reported numbers (smoke capture):",
          ""]
    for lab, b, a, r, ok in checks:
        md.append(f"- {lab}: reported {b} % -> {a} %, this run {100 * r['fpr_before']:.2f} % -> "
                  f"{100 * r['fpr_after']:.2f} %: **{'reproduced' if ok else 'DIFFERS'}**")
    md += ["", "## vggt4d_da vs vggt4d_rerun", "",
           "Both re-run VGGT4D's masked stage 2 on the same inputs: `vggt4d_rerun` with VGGT4D's own stage-1 mask, "
           "`vggt4d_da` with the corrected one (run/cache_vggt4d_corrected.py). Their `mask_used` fields "
           "(smoke capture):", ""]
    if stage2:
        md.append(md_table(["model", "mask source", "flagged (= FPR)"],
                           [[m, f"`{s['source']}`", pct(float(s['mask'].mean()))] for m, s in stage2.items()]))
        if agree is not None:
            md += ["", f"The corrected VGGT4D mask computed by this demo agrees with `vggt4d_da`'s mask_used on "
                       f"{pct(agree)} of the pixels."]
    else:
        md.append("(no vggt4d_rerun / vggt4d_da caches found)")
    md += ["", "Hinoki rows of results/realx3d_vggt4d_rerun.csv and realx3d_vggt4d_da.csv (pose: ATE, RPE, AUC; "
           "depth: AbsRel, delta; geometry: Chamfer, F-score):", ""]
    md += geometry_table(csv_rows)
    md += ["", "## What the figures show", "",
           "`part_b_hinoki.png`: one column per frame; rows = smoke capture, clean capture of the same scene, the "
           "degradation score on the smoke capture (0 black - 1 bright), then each mask before / after the "
           "correction (orange = flagged = false positive here). `part_b_rerun_vs_da.png`: the masks VGGT4D's "
           "stage 2 used in the two re-runs."]
    with open(os.path.join(out, "part_b_hinoki.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"  {time.time() - t:.1f} s")
    for lab, b, a, r, ok in checks:
        print(f"  [{'ok' if ok else 'DIFFERS'}] {lab} FPR {100 * r['fpr_before']:.2f} % -> "
              f"{100 * r['fpr_after']:.2f} % (reported {b} % -> {a} %)")
    return rows, checks


def geometry_table(csv_rows):
    """Markdown lines: per Hinoki row (condition / split), rerun vs da on the pose / depth / geometry columns."""
    rer, da = csv_rows.get("vggt4d_rerun", []), csv_rows.get("vggt4d_da", [])
    if not rer or not da:
        return ["(realx3d_vggt4d_rerun.csv / realx3d_vggt4d_da.csv: no Hinoki rows found)"]
    cols = [c for c in B_GEOM_COLS if c in rer[0] and c in da[0]]
    key = lambda r: (r.get("condition", ""), r.get("split", ""))
    da_by = {key(r): r for r in da}
    lines, rel = [], []
    table = []
    for r in rer:
        d = da_by.get(key(r))
        if d is None:
            continue
        for c in cols:
            a, b = as_float(r[c]), as_float(d[c])
            if math.isfinite(a) and math.isfinite(b):
                rel.append((abs(b - a) / max(abs(a), 1e-12), c, key(r)))
            table.append([f"{key(r)[0]} / {key(r)[1]}", c, fmt(a, 4), fmt(b, 4),
                          "n/a" if not (math.isfinite(a) and math.isfinite(b)) else f"{b - a:+.4f}"])
    lines.append(md_table(["sequence", "metric", "vggt4d_rerun", "vggt4d_da", "da - rerun"], table))
    if rel:
        worst, med = max(rel), float(np.median([x[0] for x in rel]))
        lead = ("Geometry barely changes" if worst[0] <= GEOM_BARELY else
                "Geometry changes more than expected on this run")
        lines += ["", f"{lead}: the largest relative change over these metrics is {100 * worst[0]:.1f} % "
                      f"({worst[1]}, {worst[2][0]} / {worst[2][1]}); the median is {100 * med:.2f} %. "
                      "The gain of the degradation-aware correction is in the motion masks (above), not in the "
                      "poses or depth."]
    return lines


def draw_part_b(seq, frames, taus, out_png):
    plt = pyplot()
    s, c = seq[B_SMOKE], seq[B_CLEAN]
    rows = [("smoke capture (train)", lambda i: image_hwc(s["images"], i), None),
            ("clean capture (val)", lambda i: image_hwc(c["images"], i) if i < len(c["images"]) else None, None),
            (f"degradation score\n({B_VARIANT})", lambda i: s["deg"][i], "deg")]
    for lab in s["before"]:
        for when in ("before", "after"):
            m = s[when][lab]
            title = (f"{lab} mask {when}\n" + (f"(tau {taus[lab]:g})\n" if when == "after" else "\n") +
                     f"FPR {100 * float(m.mean()):.2f} %")
            rows.append((title, lambda i, m=m: overlay_flagged(image_hwc(s["images"], i), m[i]), None))
    H, W = s["deg"].shape[1:]
    nf = len(frames)
    fig, axes = plt.subplots(len(rows), nf, figsize=(3.6 * nf, 3.6 * H / W * len(rows) + 1.0), squeeze=False)
    for ci, i in enumerate(frames):
        for r, (label, fn, kind) in enumerate(rows):
            ax = axes[r, ci]
            ax.set_xticks([])
            ax.set_yticks([])
            img = fn(i)
            if kind == "deg":
                ax.imshow(np.nan_to_num(img), cmap="magma", vmin=0, vmax=1)
            else:
                ax.imshow(img if img is not None else np.zeros((H, W, 3), np.uint8))
            if r == 0:
                ax.set_title(f"frame {i}", fontsize=9)
            if ci == 0:
                ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("Part B - RealX3D Hinoki (held-out scene), real smoke (UNSEEN type, haze-like): static scene, "
                 "orange = flagged = false positive", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def draw_rerun_vs_da(images, stage2, frames, out_png):
    plt = pyplot()
    H, W = next(iter(stage2.values()))["mask"].shape[1:]
    nf = len(frames)
    fig, axes = plt.subplots(len(stage2), nf, figsize=(3.6 * nf, 3.6 * H / W * len(stage2) + 1.0), squeeze=False)
    for r, (m, s) in enumerate(stage2.items()):
        for ci, i in enumerate(frames):
            ax = axes[r, ci]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(overlay_flagged(image_hwc(images, i), s["mask"][i]))
            if r == 0:
                ax.set_title(f"frame {i}", fontsize=9)
            if ci == 0:
                ax.set_ylabel(f"{m}\nmask_used\nflagged {100 * float(s['mask'].mean()):.2f} %", fontsize=8,
                              rotation=0, ha="right", va="center")
    fig.suptitle("Part B - the masks VGGT4D's stage 2 used: its own (rerun) vs degradation-corrected (da), smoke",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# ============================================================================= CLI
def build_parser():
    ap = argparse.ArgumentParser(description="CPU demo from precomputed caches (see the module docstring).")
    ap.add_argument("--data", default="demo_data", help="folder the two archives were extracted into")
    ap.add_argument("--out", default="demo_out", help="output folder (figures, markdown, CSV)")
    ap.add_argument("--parts", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--frames", type=int, default=3, help="frames (columns) per figure")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):      # a Windows console may not encode every character printed
        sys.stdout.reconfigure(errors="replace")
    os.makedirs(args.out, exist_ok=True)
    t = time.time()
    done = {}
    if "A" in args.parts:
        print("Part A - Sintel temple_2 (motion study)")
        done["A"] = part_a(args.data, args.out, args.frames)
    if "B" in args.parts:
        print("Part B - RealX3D Hinoki, real smoke (degradation study)")
        done["B"] = part_b(args.data, args.out, args.frames)
    print(f"done in {time.time() - t:.1f} s -> {os.path.abspath(args.out)}")
    if "torch" in sys.modules:                  # the CPU path must never load it
        print("warning: torch was imported", file=sys.stderr)
    return done


if __name__ == "__main__":
    main()
