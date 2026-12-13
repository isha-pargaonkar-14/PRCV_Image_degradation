"""
Check the Sintel / TUM loaders' pose and depth conventions on the real downloads by photometric warping.

For frame pairs (i, j = i + offset) we back-project frame i with its GT depth + K, move the points into
frame j with the GT poses, splat frame i's colours into frame j (nearest pixel, z-buffered) and compare
with frame j. Four readings of the loaded poses are tried; the loader's ("current") should win clearly:
    current          c2w as loaded (Sintel: inverted .cam w2c; TUM: groundtruth as c2w), OpenCV axes
    inverted         inv(c2w)        - the file actually stored the other direction
    opengl           c2w @ diag(1,-1,-1,1)   - camera axes are OpenGL (y up, z backward)
    inverted+opengl  both
A depth-scale sweep (current poses, depth x --depth_scales) checks the depth units (e.g. TUM PNG / 5000).
For Sintel, "depth ray" also reads the .dpt values as distance along the viewing ray rather than z-depth
(z = d / |K^-1 [u, v, 1]|); a WARN means the loader's z-depth reading is wrong.

Usage (from repo root; run once after downloading the data, before trusting any Sintel/TUM results):
    python -m scripts.check_dynamic_gt_alignment --paths configs/paths_<name>.yaml
    python -m scripts.check_dynamic_gt_alignment --paths configs/paths_<name>.yaml --datasets tum \
        --tum_scenes fr3_walking_xyz --offsets 1 3 5 --ratio 1.5
Output:
    stdout: a table per sequence x convention, a PASS / WARN line per sequence, and an OVERALL line
            (exit code 1 on any WARN)
    <cache_root>/results/gt_alignment.csv   one row per (pair, convention / depth scale) (level=pair)
                                            and per (sequence, convention) (level=sequence)
    <cache_root>/figures/gt_alignment/<dataset>/<scene>_<frame_i>_<frame_j>.png
                                            frame j | warped frame i | error | valid mask, for the
                                            current convention (top) and the best alternative (bottom)

Pixels left out of the error: invalid GT depth, points behind camera j or outside image j, z-buffer
losers / holes, and (Sintel) GT-dynamic pixels from data/sintel_masks.py in frame i or j, dilated by
--mask_dilate px. TUM has no motion masks (people walk through the scene), so a pair's score is the
median per-pixel error there; Sintel uses the mean. Both also report the fraction of pixels < --thresh.
Per-pixel error = mean |RGB difference| in [0, 1]. A convention with < --min_valid of frame j's pixels
valid gets score NaN (ranked last). A sequence's score per convention = median of its pairs' scores.

Note: the Sintel GT masks are themselves built with the loader's pose convention. If that convention
were wrong, most pixels would come out "dynamic": watch dyn_frac, or rerun with --no_dyn_mask.
Deterministic: no random draws, so there is no --seed.
"""
import argparse
import csv
import os
import warnings

import numpy as np

GL_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
CONVENTIONS = {                                      # loaded c2w (4,4) -> c2w under this reading
    "current": lambda c2w: c2w,
    "inverted": lambda c2w: np.linalg.inv(c2w),
    "opengl": lambda c2w: c2w @ GL_FLIP,
    "inverted+opengl": lambda c2w: np.linalg.inv(c2w) @ GL_FLIP,
}
DEFAULT_SINTEL = ("alley_2", "market_2", "temple_2")
DEFAULT_TUM = ("fr3_walking_xyz", "fr3_sitting_xyz")


# ----------------------------------------------------------------------------------------- warping
def warp_forward(img_i, depth_i, K_i, c2w_i, K_j, c2w_j, out_hw, src_exclude=None):
    """
    Splat frame i into frame j (nearest pixel, nearest depth wins).
    img_i (H,W,3) float, depth_i (H,W) z-depth (0 = invalid), K (3,3), c2w (4,4) OpenCV axes,
    out_hw = (Hj, Wj), src_exclude (H,W) bool: pixels of i whose splat must not be scored.
    Returns warped (Hj,Wj,3) float, valid (Hj,Wj) bool.
    """
    Hj, Wj = out_hw
    v, u = np.nonzero(depth_i > 0)                                      # (P,) valid source pixels
    z = depth_i[v, u].astype(np.float64)
    pix = np.stack([u, v, np.ones_like(u)]).astype(np.float64)          # (3, P)
    Xi = (np.linalg.inv(K_i) @ pix) * z                                 # (3, P) camera-i points
    M = np.linalg.inv(c2w_j) @ c2w_i                                    # camera i -> camera j
    Xj = M[:3, :3] @ Xi + M[:3, 3:]                                     # (3, P)
    zj = Xj[2]
    front = zj > 1e-6
    p = K_j @ Xj[:, front]
    uj = np.round(p[0] / p[2])
    vj = np.round(p[1] / p[2])
    inside = (uj >= 0) & (uj < Wj) & (vj >= 0) & (vj < Hj)
    src = np.flatnonzero(front)[inside]                                 # indices into the P points
    flat = vj[inside].astype(np.int64) * Wj + uj[inside].astype(np.int64)
    order = np.lexsort((zj[src], flat))                                 # by target pixel, then depth
    flat, src = flat[order], src[order]
    first = np.unique(flat, return_index=True)[1]                       # nearest point per pixel
    flat, src = flat[first], src[first]

    warped = np.zeros((Hj * Wj, 3))
    valid = np.zeros(Hj * Wj, bool)
    warped[flat] = img_i[v[src], u[src]]
    valid[flat] = True if src_exclude is None else ~src_exclude[v[src], u[src]]
    return warped.reshape(Hj, Wj, 3), valid.reshape(Hj, Wj)


def ray_norm(K, hw):
    """(H,W) |K^-1 [u, v, 1]|: ray distance = z-depth * ray_norm."""
    H, W = hw
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T              # (H, W, 3), z = 1
    return np.linalg.norm(rays, axis=-1)


def photometric_error(warped, img_j, valid, dest_exclude=None):
    """(H,W,3) x2, (H,W) bool -> err (H,W) mean |diff| over RGB (NaN where invalid), valid (H,W)."""
    if dest_exclude is not None:
        valid = valid & ~dest_exclude
    err = np.abs(warped - img_j).mean(-1)
    return np.where(valid, err, np.nan), valid


def error_stats(err, valid, metric, thresh, min_valid):
    """-> dict(score, mean, median, frac_below, valid_frac); stats are NaN below min_valid."""
    vf = float(valid.mean())
    if vf < min_valid or not valid.any():
        return dict(score=np.nan, mean=np.nan, median=np.nan, frac_below=np.nan, valid_frac=vf)
    e = err[valid]
    s = dict(mean=float(e.mean()), median=float(np.median(e)), frac_below=float((e < thresh).mean()),
             valid_frac=vf)
    s["score"] = s[metric]
    return s


# ----------------------------------------------------------------------------------------- data
def load_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), np.float64) / 255.0       # (H, W, 3)


def anchor_pairs(n, offsets, num_anchors, last_usable):
    """Pairs (i, i+off) with i evenly spaced so every j <= last_usable (index into n frames)."""
    hi = min(n - 1, last_usable) - max(offsets)
    if hi < 0:
        return []
    anchors = np.unique(np.linspace(0, hi, num_anchors).round().astype(int))
    return [(int(i), int(i + o)) for i in anchors for o in offsets]


def tum_time_gaps(root, scene, timestamps, max_dt):
    """Re-run data/tum.py's association -> per frame (depth_t - rgb_t, gt_t - rgb_t) in seconds."""
    from data import tum
    d = tum.scene_dir(root, scene)
    lists = [tum.read_file_list(os.path.join(d, f)) for f in ("rgb.txt", "depth.txt", "groundtruth.txt")]
    rgb_t, dep_t, gt_t = (np.array(sorted(x)) for x in lists)
    rd = dict(tum.associate(rgb_t, dep_t, max_dt))
    rg = dict(tum.associate(rgb_t, gt_t, max_dt))
    k = np.searchsorted(rgb_t, timestamps)
    return [(float(dep_t[rd[i]] - rgb_t[i]), float(gt_t[rg[i]] - rgb_t[i])) for i in k]


class Frames:
    """Uniform access to one Sintel / TUM sequence: image, depth, K, c2w, exclusion mask per frame."""

    def __init__(self, dataset, cfg, scene, args):
        self.dataset, self.scene, self.args = dataset, scene, args
        self.gaps, self.has_masks = None, False
        if dataset == "sintel":
            from data import sintel
            self.root = cfg["sintel_root"]
            self.seq = sintel.load_sequence(self.root, scene, pass_name=args.sintel_pass, max_frames=None)
            self.Ks = self.seq.Ks
            self._depth = sintel.load_gt_depth
            self.has_masks = not args.no_dyn_mask
            self.last_usable = len(self.seq) - 2              # the last frame has no flow -> no GT mask
        else:
            from data import tum
            self.root = cfg["tum_root"]
            self.seq = tum.load_sequence(self.root, scene, num_frames=None, stride=1, max_dt=args.tum_max_dt)
            self.Ks = np.repeat(self.seq.K[None], len(self.seq), 0)
            self._depth = tum.load_gt_depth
            self.last_usable = len(self.seq) - 1
        self._dyn = {}

    def image(self, k):
        return load_rgb(self.seq.image_paths[k])

    def depth(self, k, hw):
        return self._depth(self.seq.depth_paths[k], out_hw=hw)

    def dynamic(self, k):
        """(H,W) bool pixels to exclude as moving (Sintel GT masks, dilated), or None."""
        if not self.has_masks:
            return None
        if k not in self._dyn:
            from data.sintel_masks import frame_dynamic_mask
            names = self.seq.frame_names
            nxt = names[k + 1] if k + 1 < len(names) else None
            try:
                dyn, _ = frame_dynamic_mask(self.root, self.scene, names[k], nxt, split=self.seq.split)
            except FileNotFoundError as e:
                warnings.warn(f"sintel/{self.scene}: no GT flow ({e}); scoring without dynamic masks",
                              stacklevel=2)
                self.has_masks = False
                return None
            if self.args.mask_dilate > 0 and dyn.any():
                from scipy.ndimage import binary_dilation       # lazy: only needed for Sintel masks
                dyn = binary_dilation(dyn, iterations=self.args.mask_dilate)
            self._dyn[k] = dyn
        return self._dyn[k]


# ----------------------------------------------------------------------------------------- checking
RAY_LABEL = "depth ray"


def variants(args, dataset):
    """[(label, convention, depth_scale, depth_kind)]: the 4 pose readings, the depth-scale sweep, and
    (Sintel) depth read as ray distance. depth_kind "z" = loader's z-depth, "ray" = loaded value is
    distance along the ray, converted to z."""
    out = [(c, c, 1.0, "z") for c in CONVENTIONS]
    out += [(f"depth x{s:g}", "current", float(s), "z") for s in args.depth_scales if s != 1.0]
    if dataset == "sintel" and not args.no_ray_depth:
        out.append((RAY_LABEL, "current", 1.0, "ray"))
    return out


def check_pair(fr, i, j, args, metric):
    """-> (rows, figure payload) for the pair (i, j) of one sequence."""
    img_i, img_j = fr.image(i), fr.image(j)
    hw = img_j.shape[:2]
    depth_i = fr.depth(i, img_i.shape[:2])                              # (H, W)
    dyn_i, dyn_j = fr.dynamic(i), fr.dynamic(j)
    c2w = fr.seq.c2w
    rows, maps = [], {}
    for label, conv, scale, kind in variants(args, fr.dataset):
        f = CONVENTIONS[conv]
        d = depth_i * scale if kind == "z" else depth_i / ray_norm(fr.Ks[i], depth_i.shape)
        warped, valid = warp_forward(img_i, d, fr.Ks[i], f(c2w[i]), fr.Ks[j], f(c2w[j]),
                                     hw, src_exclude=dyn_i)
        err, valid = photometric_error(warped, img_j, valid, dest_exclude=dyn_j)
        s = error_stats(err, valid, metric, args.thresh, args.min_valid)
        rows.append({"variant": label, "convention": conv, "depth_scale": scale, "depth_kind": kind, **s})
        if label in CONVENTIONS:
            maps[label] = (warped, err, valid)
    return rows, (img_j, maps), (dyn_i, dyn_j)


def save_figure(path, title, img_j, maps, cur, alt, thresh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 2 * 4 * img_j.shape[0] / img_j.shape[1] + 1.2))
    for r, (label, score) in enumerate((cur, alt)):
        warped, err, valid = maps[label]
        panels = [(img_j, "frame j"), (np.clip(warped, 0, 1), f"warped i [{label}]"),
                  (np.nan_to_num(err, nan=0.0), f"error (score {score:.3f})"), (valid, "valid")]
        for c, (im, t) in enumerate(panels):
            ax = axes[r, c]
            if c == 2:
                ax.imshow(im, cmap="magma", vmin=0, vmax=max(4 * thresh, 1e-3))
            elif c == 3:
                ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(im)
            ax.set_title(t, fontsize=9)
            ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _fmt(x, spec=".4f"):
    return "nan" if x is None or not np.isfinite(x) else format(x, spec)


def check_sequence(dataset, scene, cfg, args):
    """-> (pair rows, sequence rows, summary dict). Prints the table and the PASS / WARN line."""
    metric = "mean" if dataset == "sintel" else "median"
    tag = f"{dataset}/{scene}"
    try:
        fr = Frames(dataset, cfg, scene, args)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"\nWARN {tag}: could not load ({type(e).__name__}: {e}); not checked")
        return [], [], {"dataset": dataset, "scene": scene, "status": "WARN", "reasons": ["not loaded"]}

    pairs = anchor_pairs(len(fr.seq), args.offsets, args.num_anchors, fr.last_usable)
    if not pairs:
        print(f"\nWARN {tag}: only {len(fr.seq)} frames, too short for offsets {args.offsets}")
        return [], [], {"dataset": dataset, "scene": scene, "status": "WARN", "reasons": ["too short"]}

    gaps = None
    if dataset == "tum":
        used = sorted({k for p in pairs for k in p})
        g = tum_time_gaps(fr.root, scene, fr.seq.timestamps[used], args.tum_max_dt)
        gaps = dict(zip(used, g))

    names = fr.seq.frame_names
    pair_rows, per_variant = [], {v[0]: [] for v in variants(args, dataset)}
    wins = {c: 0 for c in CONVENTIONS}
    for i, j in pairs:
        rows, (img_j, maps), (dyn_i, dyn_j) = check_pair(fr, i, j, args, metric)
        base = {"level": "pair", "dataset": dataset, "scene": scene, "frame_i": names[i], "frame_j": names[j],
                "idx_i": i, "idx_j": j, "offset": j - i, "metric": metric,
                "dyn_frac_i": float(dyn_i.mean()) if dyn_i is not None else np.nan,
                "dyn_frac_j": float(dyn_j.mean()) if dyn_j is not None else np.nan}
        if gaps is not None:
            base.update(dt_depth_i=gaps[i][0], dt_gt_i=gaps[i][1], dt_depth_j=gaps[j][0], dt_gt_j=gaps[j][1])
        for r in rows:
            pair_rows.append({**base, **r})
            per_variant[r["variant"]].append(r["score"])
        pose = {r["variant"]: r["score"] for r in rows if r["variant"] in CONVENTIONS}
        ranked = sorted(pose, key=lambda c: np.inf if not np.isfinite(pose[c]) else pose[c])
        if np.isfinite(pose[ranked[0]]):
            wins[ranked[0]] += 1
        if not args.no_figures:
            alt = ranked[1] if ranked[0] == "current" else ranked[0]
            path = os.path.join(cfg["cache_root"], "figures", "gt_alignment", dataset,
                                f"{scene}_{names[i]}_{names[j]}.png")
            save_figure(path, f"{tag}  i={names[i]}  j={names[j]}  (offset {j - i}, {metric} error)",
                        img_j, maps, ("current", pose["current"]), (alt, pose[alt]), args.thresh)

    # ---- aggregate: median over pairs, NaN (too few valid pixels) ranks last
    def agg(label):
        s = np.array(per_variant[label], np.float64)
        return float(np.median(np.where(np.isfinite(s), s, np.inf)))

    def col(label, key):
        v = np.array([r[key] for r in pair_rows if r["variant"] == label], np.float64)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan

    agg_score = {label: agg(label) for label in per_variant}
    pose_rank = sorted(CONVENTIONS, key=lambda c: agg_score[c])
    cur = agg_score["current"]
    alt_name = pose_rank[1] if pose_rank[0] == "current" else pose_rank[0]
    alt = agg_score[alt_name]
    ratio = alt / cur if np.isfinite(cur) and cur > 0 else (np.inf if cur == 0 else np.nan)

    dyn_med = np.nan
    if fr.has_masks:
        dyn_med = float(np.median([r["dyn_frac_i"] for r in pair_rows if r["variant"] == "current"]))
    reasons = []
    if not np.isfinite(cur):
        reasons.append(f"current convention has < {args.min_valid:.0%} valid pixels on most pairs")
    if dyn_med > 0.5:
        reasons.append(f"GT dynamic masks cover {100 * dyn_med:.0f}% of frame i: they are built with the "
                       f"loader's poses, so the convention is suspect; rerun with --no_dyn_mask")
    elif pose_rank[0] != "current":
        reasons.append(f"'{pose_rank[0]}' has lower error than the current convention")
    elif not ratio >= args.ratio:
        reasons.append(f"current wins by only x{ratio:.2f} over '{alt_name}' (< --ratio {args.ratio})")
    scale_labels = [v[0] for v in variants(args, dataset) if v[2] != 1.0]
    best_scale = min(scale_labels, key=lambda lab: agg_score[lab]) if scale_labels else None
    if best_scale is not None and np.isfinite(cur) and agg_score[best_scale] * (1 + args.depth_tol) < cur:
        reasons.append(f"'{best_scale}' beats depth x1 ({_fmt(agg_score[best_scale])} vs {_fmt(cur)}): "
                       f"depth units look wrong")
    ray = agg_score.get(RAY_LABEL)
    if ray is not None and np.isfinite(cur) and ray * (1 + args.depth_tol) < cur:
        reasons.append(f"'{RAY_LABEL}' beats z-depth ({_fmt(ray)} vs {_fmt(cur)}): the depth looks like "
                       f"distance along the ray, not z")
    max_gap = np.nan
    if gaps is not None:
        max_gap = max(max(abs(a), abs(b)) for a, b in gaps.values())
        if max_gap > args.gap_warn:
            reasons.append(f"timestamp gap up to {1000 * max_gap:.1f} ms (> --gap_warn {1000 * args.gap_warn:.0f} ms)")
    status = "WARN" if reasons else "PASS"

    # ---- print
    print(f"\n{tag}: {len(pairs)} pairs (offsets {' '.join(map(str, args.offsets))}), score = {metric} "
          f"|RGB diff|, frac<{args.thresh:g}" + (", Sintel GT dynamic masks" if fr.has_masks else ""))
    print(f"  {'variant':16s} {'score':>8s} {'mean':>8s} {'median':>8s} {'frac<thr':>9s} {'valid':>7s} {'wins':>6s}")
    seq_rows = []
    for label in per_variant:
        w = f"{wins[label]}/{len(pairs)}" if label in wins else ""
        print(f"  {label:16s} {_fmt(agg_score[label]):>8s} {_fmt(col(label, 'mean')):>8s} "
              f"{_fmt(col(label, 'median')):>8s} {_fmt(col(label, 'frac_below'), '.3f'):>9s} "
              f"{_fmt(col(label, 'valid_frac'), '.3f'):>7s} {w:>6s}")
        r0 = next(r for r in pair_rows if r["variant"] == label)
        seq_rows.append({"level": "sequence", "dataset": dataset, "scene": scene, "metric": metric,
                         "variant": label, "convention": r0["convention"], "depth_scale": r0["depth_scale"],
                         "depth_kind": r0["depth_kind"],
                         "score": agg_score[label] if np.isfinite(agg_score[label]) else np.nan,
                         "mean": col(label, "mean"), "median": col(label, "median"),
                         "frac_below": col(label, "frac_below"), "valid_frac": col(label, "valid_frac"),
                         "wins": wins.get(label, ""), "n_pairs": len(pairs), "status": status,
                         "ratio_vs_best_alt": ratio if label == "current" else ""})
    if fr.has_masks:
        print(f"  GT-dynamic pixels per source frame: median {100 * dyn_med:.1f}%")
    if gaps is not None:
        print(f"  {'frame':>20s} {'depth-rgb ms':>13s} {'gt-rgb ms':>10s}")
        for k, (a, b) in gaps.items():
            print(f"  {names[k]:>20s} {1000 * a:13.2f} {1000 * b:10.2f}")
    print(f"{status} {tag}: current {_fmt(cur)} vs best alternative '{alt_name}' {_fmt(alt)} "
          f"(x{_fmt(ratio, '.2f')}, need >= {args.ratio:g})"
          + (f"; best depth scale {best_scale} {_fmt(agg_score[best_scale])}" if best_scale else "")
          + (f"; {RAY_LABEL} {_fmt(ray)}" if ray is not None else "")
          + "".join(f"\n     - {r}" for r in reasons))

    summary = {"dataset": dataset, "scene": scene, "status": status, "reasons": reasons, "best": pose_rank[0],
               "best_alternative": alt_name, "ratio": ratio, "scores": agg_score, "wins": wins,
               "best_depth_scale": best_scale, "ray_depth_score": ray, "max_gap": max_gap, "dyn_frac": dyn_med, "n_pairs": len(pairs)}
    return pair_rows, seq_rows, summary


def write_csv(rows, out_csv):
    keys = list(dict.fromkeys(k for r in rows for k in r))      # union of columns, in order
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", required=True, help="configs/paths_<name>.yaml (sintel_root, tum_root, cache_root)")
    ap.add_argument("--datasets", nargs="+", default=["sintel", "tum"], choices=("sintel", "tum"))
    ap.add_argument("--sintel_scenes", nargs="+", default=list(DEFAULT_SINTEL))
    ap.add_argument("--tum_scenes", nargs="+", default=list(DEFAULT_TUM))
    ap.add_argument("--sintel_pass", default="final", help="final or clean (clean has no blur / fog)")
    ap.add_argument("--offsets", nargs="+", type=int, default=[1, 3, 5], help="j - i, in frames")
    ap.add_argument("--num_anchors", type=int, default=3, help="frames i per sequence, evenly spaced")
    ap.add_argument("--ratio", type=float, default=1.5,
                    help="WARN unless best alternative's score >= ratio x current's")
    ap.add_argument("--thresh", type=float, default=0.05, help="per-pixel error threshold for frac_below")
    ap.add_argument("--min_valid", type=float, default=0.05,
                    help="min fraction of frame j's pixels that must be valid, else score = NaN")
    ap.add_argument("--depth_scales", nargs="*", type=float, default=[0.2, 0.5, 2.0, 5.0],
                    help="extra depth multipliers tried with the current poses (none to skip)")
    ap.add_argument("--depth_tol", type=float, default=0.05,
                    help="WARN if another depth scale beats x1 by more than this fraction")
    ap.add_argument("--no_ray_depth", action="store_true",
                    help="Sintel: skip the 'depth as distance along the ray' variant")
    ap.add_argument("--mask_dilate", type=int, default=2, help="px to grow the Sintel dynamic masks by")
    ap.add_argument("--no_dyn_mask", action="store_true", help="Sintel: don't exclude GT-dynamic pixels")
    ap.add_argument("--tum_max_dt", type=float, default=0.02, help="association window, as in data/tum.py")
    ap.add_argument("--gap_warn", type=float, default=0.01, help="WARN on TUM timestamp gaps above this (s)")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--out_csv", default=None, help="default <cache_root>/results/gt_alignment.csv")
    return ap


def main(argv=None):
    import yaml

    args = build_parser().parse_args(argv)
    if min(args.offsets) < 1:
        raise SystemExit("--offsets must be >= 1")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)

    rows, seq_rows, summaries = [], [], []
    for dataset in args.datasets:
        if f"{dataset}_root" not in cfg:
            print(f"\nWARN {dataset}: no {dataset}_root in {args.paths}; not checked")
            summaries.append({"dataset": dataset, "scene": "", "status": "WARN", "reasons": ["no root"]})
            continue
        scenes = args.sintel_scenes if dataset == "sintel" else args.tum_scenes
        for scene in scenes:
            pr, sr, s = check_sequence(dataset, scene, cfg, args)
            rows += pr
            seq_rows += sr
            summaries.append(s)

    out_csv = args.out_csv or os.path.join(cfg["cache_root"], "results", "gt_alignment.csv")
    write_csv(rows + seq_rows, out_csv)
    n_warn = sum(s["status"] != "PASS" for s in summaries)
    ok = n_warn == 0 and len(summaries) > 0
    print(f"\nOVERALL: {'PASS' if ok else 'WARN'} ({len(summaries) - n_warn}/{len(summaries)} sequences pass)"
          f"\nwrote {len(rows) + len(seq_rows)} rows to {out_csv}")
    return {"ok": ok, "sequences": summaries, "csv": out_csv}


if __name__ == "__main__":
    raise SystemExit(0 if main()["ok"] else 1)
