"""
Per-frame motion-mask figures: image, GT dynamic mask, and each model's predicted mask + continuous score.

Usage (from repo root):
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --scenes shaman_2 alley_1 --models easi3r
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --score_key easi3r=dynamic_score_unnorm --thresh 0.1
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --condition dynamic__haze_3   # degraded
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --score_key easi3r=easi3r_global vggt4d=vggt4d_global
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --score_key easi3r=easi3r_global --heatmap_pct 95
    python -m scripts.mask_figures --paths configs/paths_<name>.yaml --score_key vggt4d=vggt4d_global --heatmap_range fixed
Output: <cache_root>/figures/masks/<scene>.png, one figure per scene;
        --condition <c>: <cache_root>/figures/masks/<c>/<scene>.png from the <scene>__<c>.npz caches (GT and
        thresholds are the clean ones).

Layout: one column per frame (--n_frames, default 4, evenly spaced over the frames that have GT, i.e. not
Sintel's last frame), rows:
    image                                       (load_images: the first of the sequence's caches that stores
                                                `images`; a degraded condition's lite caches may have none,
                                                then its degraded PNGs, then the CLEAN cache's images (noted
                                                as such in the figure), else the dataset's frames)
    GT dynamic mask                             dynamic in white, invalid pixels (no GT) grey
    <model> mask @ t   (one row per model)      the binarised score over the dimmed image, colour coded
                                                    true positive  green   (#009E73)
                                                    false positive orange  (#D55E00)
                                                    missed (FN)    blue    (#0072B2)
                                                    invalid        grey (no GT, not counted)
                                                titles give the frame's IoU / FPR / miss rate (eval/mask.py)
    <model> score      (one row per model)      the continuous score as a heatmap, one colour scale per model
                                                (same for all frames, so a static frame or an inverted score
                                                shows); the threshold is marked on the colour bar (cyan line
                                                + "t" tick, drawn even at the bar's bottom edge); the row label
                                                gives the colour range, e.g. "0–0.12 (p99)"
Heatmap colour range (heatmap_range), per model per figure, over the plotted frames:
    derived scores (eval.mask_scores DERIVED_KEYS: easi3r_global, vggt4d_global, vggt4d_unnorm)
        0 to the --heatmap_pct percentile (default 99): their values mostly sit far below 1 (tuned
        thresholds ~0.05), so 0-1 would be nearly black. Raised to the threshold if that is higher.
    cache fields in [0, 1] (per-frame normalised, e.g. dynamic_score) and binary masks: fixed 0-1
    other cache fields (e.g. dynamic_score_unnorm): 1st-99th percentile, as before
    --heatmap_range fixed: 0-1 for every score.
Models whose cache (<cache_root>/<model>/<dataset>/<scene>.npz) or score field is missing are skipped with a
note, so this works with only Easi3R caches now and picks VGGT4D up once its caches exist. Plain VGGT caches
have no dynamic score and are skipped the same way.

Threshold per model: <cache_root>/results/thresholds.json if it has an entry for the model and score key,
else --thresh. thresholds.json (written by scripts/tune_mask_threshold.py, which tunes on data.splits.use_for_tuning rows) is
    {"<model>": {"<score_key>": <thresh>, ...}, ...}     or     {"<model>": <thresh>, ...}
The second form applies to the model's default score key (dynamic_score) only. Binary score fields (bool or
0/1 integer, e.g. VGGT4D's dyn_mask_refined, Easi3R's dynamic_mask_easi3r) are used as is. Derived keys
(eval/mask_scores.py: easi3r_global, vggt4d_global, deprecated vggt4d_unnorm) work too, e.g.
--score_key easi3r=easi3r_global vggt4d=vggt4d_global; easi3r_global / vggt4d_global need their train-only
scale already saved (run_mask_eval / tune_mask_threshold fit it).

GT: sintel - data.sintel_masks.gt_dynamic_masks (same --epe_thresh / --no_occlusions as eval/run_mask_eval.py);
    realx3d - static scenes, everything valid and static (scenes = cache file stems).
The figure title gives the scene's partition / unseen_type (data.splits, as in the eval CSVs): figures of
"heldout" scenes are for reporting, not for choosing thresholds.
"""
import argparse
import os

import numpy as np
import yaml

from data.degraded import condition_dir, is_degraded, sequence_name
from data.subsample import evenly_spaced_indices
from eval.mask import binarize, mask_metrics
from eval.mask_scores import DERIVED_KEYS, has_score, load_score, needs_scale, prepare_score
from eval.run_mask_eval import DEFAULT_SCORE_KEY, DEFAULT_THRESH, clean_threshold, load_thresholds, split_columns

DEFAULT_SCENES = ("shaman_2",      # suspected inverted score
                  "mountain_1",    # static
                  "sleeping_2",    # static
                  "sleeping_1",    # lighting change
                  "alley_1",       # good case
                  "bandage_1")     # large moving object
DEFAULT_MODELS = ("vggt4d", "easi3r")
MODELS = ("vggt", "vggt4d", "easi3r")
IMAGE_MODELS = ("vggt4d", "vggt")  # caches that store `images` (Easi3R's don't; lite: only VGGT4D's)
DATASETS = ("sintel", "realx3d")

COLORS = {"tp": (0x00, 0x9E, 0x73), "fp": (0xD5, 0x5E, 0x00), "fn": (0x00, 0x72, 0xB2),
          "invalid": (0x99, 0x99, 0x99)}
VGGT_WIDTH = 518
HEATMAP_RANGES = ("auto", "fixed")
DEFAULT_HEATMAP_PCT = 99.0


# ----------------------------------------------------------------------------- inputs
def cache_path(cache_root, model, dataset, scene):
    return os.path.join(cache_root, model, dataset, scene + ".npz")


def is_binary(a):
    return a.dtype == bool or np.issubdtype(a.dtype, np.integer)


def as_score(a, key):
    """Cache field -> float score or bool mask (0/1 integers -> bool, like eval/run_mask_eval.py)."""
    a = np.asarray(a)
    if a.dtype != bool and np.issubdtype(a.dtype, np.integer):
        if not np.isin(np.unique(a), (0, 1)).all():
            raise ValueError(f"{key} is an integer field but not a 0/1 mask")
        return a.astype(bool)
    return a if a.dtype == bool else a.astype(np.float32)


def parse_score_keys(items):
    """["k"] -> every model uses k; ["easi3r=k2"] -> easi3r uses k2. Returns (default, {model: key})."""
    default, per_model = DEFAULT_SCORE_KEY, {}
    for it in items or ():
        if "=" in it:
            m, k = it.split("=", 1)
            per_model[m] = k
        else:
            default = it
    return default, per_model


def pick_threshold(thresholds, model, score_key, fallback):
    """-> (thresh, source) with source "thresholds.json" or "--thresh" (eval/run_mask_eval.py clean_threshold)."""
    t = clean_threshold(thresholds, model, score_key)
    return (t, "thresholds.json") if t is not None else (float(fallback), "--thresh")


def load_models(cache_root, dataset, scene, models, score_keys, thresholds, fallback_thresh):
    """-> (list of dicts {model, key, score (S,H,W), names, thresh, source, binary}, list of skip notes)."""
    default_key, per_model = score_keys
    out, notes = [], []
    for m in models:
        key = per_model.get(m, default_key)
        p = cache_path(cache_root, m, dataset, scene)
        if not os.path.exists(p):
            notes.append(f"{m}: no cache {p}")
            continue
        z = np.load(p, allow_pickle=False)
        if not has_score(z, key):
            notes.append(f"{m}: no {key} in {p}")
            continue
        try:                                     # derived keys (eval/mask_scores.py) are computed here
            prepared = prepare_score({"cache_root": cache_root}, m, key, fit_if_missing=False,
                                     percentiles=None)
            if needs_scale(key) and prepared is None:
                notes.append(f"{m}: no {key} scale in score_scales.json (run eval.mask_scores first)")
                continue
            score = as_score(load_score(z, key, prepared), key)
        except (KeyError, ValueError) as e:
            notes.append(f"{m}: {e}")
            continue
        binary = score.dtype == bool
        t, src = pick_threshold(thresholds, m, key, fallback_thresh)
        out.append({"model": m, "key": key, "score": score, "names": [str(n) for n in z["frame_names"]],
                    "thresh": float("nan") if binary else t, "source": "mask" if binary else src,
                    "binary": binary, "condition": str(z["condition"]) if "condition" in z.files else ""})
    return out, notes


def to_hwc_uint8(img):
    """(3,H,W) or (H,W,3), uint8 or float in [0,1] -> (H,W,3) uint8."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = img.transpose(1, 2, 0)
    if not np.issubdtype(img.dtype, np.integer):
        img = np.clip(img * 255 if img.max() <= 1.0 else img, 0, 255)
    return img.astype(np.uint8)


def vggt_like_resize_rgb(img, out_hw):
    """RGB (H,W,3) uint8 -> VGGT's grid (width 518, height to a multiple of 14, centre crop), as
    eval/run_realx3d_eval.py:vggt_like_resize does for single-channel maps (bilinear here: it's an image)."""
    from PIL import Image
    H, W = img.shape[:2]
    new_h = int(round(H * (VGGT_WIDTH / W) / 14) * 14)
    r = np.asarray(Image.fromarray(img).resize((VGGT_WIDTH, new_h), Image.BILINEAR))
    if new_h > VGGT_WIDTH:
        top = (new_h - VGGT_WIDTH) // 2
        r = r[top:top + VGGT_WIDTH]
    if r.shape[:2] != tuple(out_hw):
        r = np.asarray(Image.fromarray(r).resize((out_hw[1], out_hw[0]), Image.BILINEAR))
    return r


def images_from_caches(cache_root, dataset, seq_name, names, hw, models):
    """-> (images or None, model, pass_name or None) from the first cache of seq_name that stores `images`."""
    pass_name = None
    for m in list(IMAGE_MODELS) + [m for m in models if m not in IMAGE_MODELS]:
        p = cache_path(cache_root, m, dataset, seq_name)
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        if "pass_name" in z.files:
            pass_name = str(z["pass_name"])
        if "images" not in z.files:
            continue
        idx = {str(n): i for i, n in enumerate(z["frame_names"])}
        if all(n in idx for n in names):
            imgs = np.stack([to_hwc_uint8(z["images"][idx[n]]) for n in names])
            if imgs.shape[1:3] == tuple(hw):
                return imgs, m, pass_name
    return None, None, pass_name


def images_from_pngs(d, names, hw):
    from PIL import Image
    paths = [os.path.join(d, n + ".png") for n in names]
    if not all(os.path.exists(p) for p in paths):
        return None
    return np.stack([vggt_like_resize_rgb(np.asarray(Image.open(p).convert("RGB")), hw) for p in paths])


def load_images(cfg, dataset, scene, names, hw, models, condition=None):
    """(S,H,W,3) uint8 for `names`. Clean: a VGGT4D / VGGT cache that has them, else (sintel) the PNGs.
    Degraded condition: the <scene>__<condition> caches, else the degraded PNGs (make_degraded; they may have
    been deleted), else the clean cache's images (clean pixels: the source says so), else the dataset's.
    Returns (images or None, source string)."""
    cache_root = cfg["cache_root"]
    pass_name = "final"
    if is_degraded(condition):
        imgs, m, pn = images_from_caches(cache_root, dataset, sequence_name(scene, condition), names, hw, models)
        pass_name = pn or pass_name
        if imgs is not None:
            return imgs, f"{m} cache"
        imgs = images_from_pngs(condition_dir(cache_root, dataset, scene, condition), names, hw)
        if imgs is not None:
            return imgs, f"degraded frames ({condition})"
    imgs, m, pn = images_from_caches(cache_root, dataset, scene, names, hw, models)
    pass_name = pn or pass_name
    if imgs is not None:
        return imgs, f"{m} cache" + (" (CLEAN images)" if is_degraded(condition) else "")
    if dataset == "sintel" and cfg.get("sintel_root"):
        from PIL import Image
        d = os.path.join(cfg["sintel_root"], "training", pass_name, scene)
        paths = [os.path.join(d, n + ".png") for n in names]
        if all(os.path.exists(p) for p in paths):
            return np.stack([vggt_like_resize_rgb(np.asarray(Image.open(p).convert("RGB")), hw)
                             for p in paths]), f"sintel/{pass_name}" + (" (CLEAN)" if is_degraded(condition) else "")
    return None, "none"


def load_gt(cfg, dataset, scene, names, hw, epe_thresh, use_occlusions):
    """-> gt dynamic (S,H,W) bool, valid (S,H,W) bool for `names`."""
    S = len(names)
    if dataset == "sintel":
        from data.sintel_masks import gt_dynamic_masks
        return gt_dynamic_masks(cfg["sintel_root"], scene, names, hw,
                                epe_thresh=epe_thresh, use_occlusions=use_occlusions)
    if dataset == "realx3d":
        return np.zeros((S, *hw), bool), np.ones((S, *hw), bool)
    raise ValueError(f"no GT dynamic masks for dataset '{dataset}' (supported: {DATASETS})")


def choose_frames(valid, n):
    """Indices of n evenly spaced frames among those with any valid GT (all frames if none have)."""
    ok = np.flatnonzero(valid.reshape(len(valid), -1).any(1))
    if len(ok) == 0:
        ok = np.arange(len(valid))
    return ok[evenly_spaced_indices(len(ok), n)]


# ----------------------------------------------------------------------------- drawing
def confusion_overlay(image, pred, gt, valid, dim=0.45):
    """Colour-coded (H,W,3) uint8: dimmed grey image, TP / FP / FN colours, invalid grey."""
    H, W = gt.shape
    base = np.full((H, W), 0.5) if image is None else image.astype(np.float32).mean(-1) / 255.0
    out = np.repeat((base * dim * 255)[..., None], 3, -1)
    out[~valid] = COLORS["invalid"]
    for name, m in (("tp", pred & gt), ("fp", pred & ~gt), ("fn", ~pred & gt)):
        out[m & valid] = COLORS[name]
    return out.astype(np.uint8)


def gt_panel(gt, valid):
    """GT dynamic in white, static black, invalid grey."""
    out = np.where(gt, 255, 0).astype(np.uint8)[..., None].repeat(3, -1)
    out[~valid] = COLORS["invalid"]
    return out


def score_range(score):
    """Colour scale for one model's heatmaps: [0,1] if the score lives there, else its 1st-99th percentile."""
    s = np.asarray(score, np.float32)
    if s.dtype == bool or (s.min() >= 0 and s.max() <= 1):
        return 0.0, 1.0
    lo, hi = np.nanpercentile(s, [1, 99])
    return float(lo), float(hi if hi > lo else lo + 1e-6)


def fmt_range(v):
    return f"{v:.2g}"


def heatmap_range(score, key, binary=False, thresh=float("nan"), mode="auto", pct=DEFAULT_HEATMAP_PCT):
    """Colour range for one model's heatmaps -> (vmin, vmax, label). `score` is the plotted frames only.
    fixed mode, binary masks, in-[0,1] cache fields: 0-1. Derived keys (DERIVED_KEYS): 0 to the pct-th
    percentile (from the (100-pct)-th if the score goes negative, e.g. deprecated vggt4d_unnorm), raised to
    the threshold if that lies above. Other cache fields: score_range (1st-99th percentile)."""
    if mode not in HEATMAP_RANGES:
        raise ValueError(f"heatmap range mode {mode!r} not in {HEATMAP_RANGES}")
    if mode == "fixed" or binary:
        return 0.0, 1.0, "0–1" + (" (fixed)" if mode == "fixed" and not binary else "")
    s = np.asarray(score, np.float32)
    if key in DERIVED_KEYS:
        if not 0 < pct <= 100:
            raise ValueError(f"--heatmap_pct must be in (0, 100], got {pct}")
        finite = s[np.isfinite(s)]
        if finite.size == 0:
            return 0.0, 1.0, "0–1 (no finite values)"
        hi = float(np.percentile(finite, pct))
        lo = 0.0 if finite.min() >= 0 else float(np.percentile(finite, 100 - pct))
        tag = f"p{pct:g}"
        if np.isfinite(thresh) and thresh > hi:
            hi, tag = float(thresh), f"t > p{pct:g}"
        if hi <= lo:
            hi = lo + 1e-6
        return lo, hi, f"{fmt_range(lo)}–{fmt_range(hi)} ({tag})"
    lo, hi = score_range(s)
    if (lo, hi) == (0.0, 1.0):
        return lo, hi, "0–1"
    return lo, hi, f"{fmt_range(lo)}–{fmt_range(hi)} (p1–p99)"


def mark_threshold(cb, thresh, vmin, vmax):
    """Threshold on a colour bar: a cyan line with a dark outline (shows on magma's black bottom), unclipped
    so it stays visible at the bar's edges, plus a "t" tick on the right."""
    import matplotlib.patheffects as pe
    if not (np.isfinite(thresh) and vmin <= thresh <= vmax):
        return False
    cb.ax.axhline(thresh, color="cyan", lw=2, clip_on=False,
                  path_effects=[pe.Stroke(linewidth=3.5, foreground="black"), pe.Normal()])
    cb.ax.plot([1.0], [thresh], marker="<", color="cyan", markersize=5, markeredgecolor="black",
               transform=cb.ax.get_yaxis_transform(), clip_on=False)
    ticks = [v for v in cb.get_ticks() if vmin <= v <= vmax and abs(v - thresh) > 0.08 * (vmax - vmin)]
    cb.set_ticks(ticks + [thresh])
    cb.set_ticklabels([f"{v:.2g}" for v in ticks] + ["t"])
    return True


def fmt(v):
    return "nan" if not np.isfinite(v) else f"{v:.2f}"


def draw_scene(scene, frames, images, gt, valid, entries, title, out_path, image_source):
    """frames: names (n,), images (n,H,W,3) or None, gt / valid (n,H,W), entries: model dicts sliced to frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n = len(frames)
    H, W = gt.shape[1:]
    n_rows = 2 + 2 * len(entries)
    panel_w = 3.2
    fig, axes = plt.subplots(n_rows, n + 1, squeeze=False,
                             figsize=(panel_w * n + 0.6, panel_w * H / W * n_rows + 1.2),
                             gridspec_kw={"width_ratios": [1] * n + [0.05]})
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    for r in range(n_rows):
        if r < 2 or r % 2 == 0:              # colour-bar column only used next to heatmap rows
            axes[r, n].axis("off")

    for j, name in enumerate(frames):
        a = axes[0, j]
        if images is None:
            a.imshow(np.full((H, W), 0.5), cmap="gray", vmin=0, vmax=1)
            a.text(0.5, 0.5, "no image", ha="center", va="center", transform=a.transAxes)
        else:
            a.imshow(images[j])
        a.set_title(name, fontsize=8)
        axes[1, j].imshow(gt_panel(gt[j], valid[j]))
    axes[0, 0].set_ylabel(f"image\n({image_source})", fontsize=8)
    axes[1, 0].set_ylabel("GT dynamic", fontsize=8)

    for e_i, e in enumerate(entries):
        r_mask, r_heat = 2 + 2 * e_i, 3 + 2 * e_i
        pred = binarize(e["score"], e["thresh"]) if not e["binary"] else e["score"]
        per_frame, _ = mask_metrics(pred, gt, valid=valid)
        vmin, vmax, range_label = e.get("vrange") or heatmap_range(e["score"], e["key"], e["binary"],
                                                                   e["thresh"])
        im = None
        for j in range(n):
            a = axes[r_mask, j]
            a.imshow(confusion_overlay(None if images is None else images[j], pred[j], gt[j], valid[j]))
            a.set_title(f"IoU {fmt(per_frame['iou'][j])}  FPR {fmt(per_frame['fpr'][j])}  "
                        f"miss {fmt(per_frame['miss_rate'][j])}", fontsize=7)
            im = axes[r_heat, j].imshow(np.asarray(e["score"][j], np.float32), cmap="magma",
                                        vmin=vmin, vmax=vmax)
        t = "mask" if e["binary"] else f"t={e['thresh']:g}\n({e['source']})"
        axes[r_mask, 0].set_ylabel(f"{e['model']}\n{t}", fontsize=8)
        axes[r_heat, 0].set_ylabel(f"{e['model']}\n{e['key']}\n{range_label}", fontsize=8)
        cb = fig.colorbar(im, cax=axes[r_heat, n])
        cb.ax.tick_params(labelsize=6)
        if not e["binary"]:
            mark_threshold(cb, e["thresh"], vmin, vmax)
        axes[r_mask, n].axis("off")

    handles = [Patch(color=np.array(COLORS[k]) / 255, label=l) for k, l in
               (("tp", "true positive"), ("fp", "false positive"), ("fn", "missed"),
                ("invalid", "invalid (no GT)"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- driver
def make_scene_figure(cfg, args, scene, thresholds, score_keys):
    """Draw one scene; returns the output path, or None if no model has a cache for it."""
    cond = getattr(args, "condition", None)
    entries, notes = load_models(cfg["cache_root"], args.dataset, sequence_name(scene, cond), args.models,
                                 score_keys, thresholds, args.thresh)
    for msg in notes:
        print(f"  skip {msg}")
    if not entries:
        print(f"{scene}: no model caches, skipped")
        return None
    ref = entries[0]
    names, hw = ref["names"], ref["score"].shape[1:]
    usable = [ref]
    for e in entries[1:]:                    # every model must cover the same frames at the same resolution
        if not set(names) <= set(e["names"]) or e["score"].shape[1:] != hw:
            print(f"  skip {e['model']}: frames / resolution differ from {ref['model']}")
            continue
        usable.append(e)

    gt_all, valid_all = load_gt(cfg, args.dataset, scene, names, hw, args.epe_thresh, not args.no_occlusions)
    idx = choose_frames(valid_all, args.n_frames)
    frames = [names[i] for i in idx]
    gt, valid = gt_all[idx], valid_all[idx]
    for e in usable:
        pos = {n: i for i, n in enumerate(e["names"])}
        e["score"] = e["score"][[pos[f] for f in frames]]
        e["vrange"] = heatmap_range(e["score"], e["key"], e["binary"], e["thresh"],   # plotted frames only
                                    getattr(args, "heatmap_range", "auto"),
                                    getattr(args, "heatmap_pct", DEFAULT_HEATMAP_PCT))
    images, image_source = load_images(cfg, args.dataset, scene, frames, hw, args.models, cond)

    split = split_columns(args.dataset, scene, ref["condition"])
    title = (f"{args.dataset}/{scene}" + (f" [{cond}]" if is_degraded(cond) else "")
             + f"   partition={split['partition']}"
             f"{'  unseen_type' if split['unseen_type'] else ''}   frames {', '.join(frames)}")
    out_path = os.path.join(cfg["cache_root"], "figures", "masks", *([cond] if is_degraded(cond) else []),
                            scene + ".png")
    draw_scene(scene, frames, images, gt, valid, usable, title, out_path, image_source)
    print(f"{scene}: {', '.join(e['model'] for e in usable)} -> {out_path}")
    return out_path


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml with cache_root, sintel_root")
    ap.add_argument("--dataset", default="sintel", choices=DATASETS)
    ap.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES),
                    help="sintel scene names (realx3d: cache file stems)")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=MODELS)
    ap.add_argument("--score_key", nargs="+", default=None,
                    help="score field for every model (KEY) and/or per model (MODEL=KEY); default dynamic_score")
    ap.add_argument("--thresh", type=float, default=DEFAULT_THRESH,
                    help="threshold for models without an entry in <cache_root>/results/thresholds.json")
    ap.add_argument("--n_frames", type=int, default=4)
    ap.add_argument("--epe_thresh", type=float, default=None,
                    help="sintel GT: px at native resolution (default data.sintel_masks.DEFAULT_EPE_THRESH)")
    ap.add_argument("--no_occlusions", action="store_true", help="sintel GT: keep occluded pixels")
    ap.add_argument("--heatmap_range", default="auto", choices=HEATMAP_RANGES,
                    help="auto: derived scores (easi3r_global, vggt4d_global) 0 to --heatmap_pct percentile, "
                         "[0,1] cache fields 0-1; fixed: 0-1 for every score")
    ap.add_argument("--heatmap_pct", type=float, default=DEFAULT_HEATMAP_PCT,
                    help="percentile (over the scene's plotted frames) for derived scores' colour maximum")
    ap.add_argument("--condition", default=None,
                    help="degraded condition (e.g. dynamic__haze_3): the <scene>__<condition>.npz caches, "
                         "figures to figures/masks/<condition>/. Default: clean")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 0 < args.heatmap_pct <= 100:
        ap.error(f"--heatmap_pct must be in (0, 100], got {args.heatmap_pct}")
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    thresholds = load_thresholds(cfg["cache_root"])
    score_keys = parse_score_keys(args.score_key)
    written = []
    for scene in args.scenes:
        try:
            p = make_scene_figure(cfg, args, scene, thresholds, score_keys)
            if p:
                written.append(p)
        except Exception as e:                 # one bad scene shouldn't kill the run
            print(f"FAILED {scene}: {e}")
    print(f"\nWrote {len(written)} figure(s)")
    return written


if __name__ == "__main__":
    main()
