"""
Week 3 qualitative failure cases: the degraded static scenes where a motion mask fires most, drawn next to the
clean capture of the same views. Picks the cases from the per-scene CSVs of scripts/degradation_study.py; no GPU.

For each mask spec (--specs, as in degradation_study: "model:score_key[@threshold]") and study (--sources):
    real     real_masks.csv     ranked by delta_fpr (degraded - clean capture)
    sweep    sweep_masks.csv    ranked by delta_fpr
    frame    temporal_masks.csv ranked by fpr_frame - ref_fpr_frame (the single degraded frame)
    patch    patch.csv          ranked by fpr_in - ref_fpr_in (inside the degraded patch)
the --top_k cases (at most --per_scene per scene, so one bad scene does not fill the list) are drawn, one figure
each, rows = the --n_frames frames with the largest false-positive increase (frame study: the degraded frame
first), columns:
    clean image | degraded image | clean mask | degraded mask | degraded score (float specs only)
Masks are drawn over the dimmed image, false positives (every flagged pixel: the scenes are static) in orange
(scripts/mask_figures.py colours); frame / patch cases outline the degraded region in cyan. Images come from the
VGGT4D / VGGT caches of the same sequence (`images`, VGGT's grid), grey if neither has them.

Usage (from repo root):
    python -m scripts.degradation_study --paths configs/paths_isha.yaml      # makes the input CSVs
    python -m scripts.failure_cases --paths configs/paths_isha.yaml
    python -m scripts.failure_cases --paths configs/paths_isha.yaml --specs easi3r:dynamic_mask_easi3r --top_k 4
Output: <cache_root>/analysis/failure_cases/<spec>/<source>_<rank>_<scene>_<condition>.png and
        <cache_root>/analysis/failure_cases/failure_cases.csv (the drawn cases and their numbers).
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

from data import static_synth as ss
from scripts.degradation_study import (NAN, Spec, fnum, fpr, load_thresholds, patch_region, read_csv,
                                       write_csv)

DEFAULT_SPECS = ("vggt4d:dyn_mask_stage1", "easi3r:dynamic_mask_easi3r")
SOURCES = {  # source: (csv, ranking value(row), region study?)
    "real": ("real_masks.csv", lambda r: fnum(r["delta_fpr"]), False),
    "sweep": ("sweep_masks.csv", lambda r: fnum(r["delta_fpr"]), False),
    "frame": ("temporal_masks.csv", lambda r: fnum(r["fpr_frame"]) - fnum(r["ref_fpr_frame"]), True),
    "patch": ("patch.csv", lambda r: fnum(r["fpr_in"]) - fnum(r["ref_fpr_in"]), True),
}
IMAGE_MODELS = ("vggt4d", "vggt")
FP_COLOR = np.array((0xD5, 0x5E, 0x00), np.uint8)
REGION_COLOR = np.array((0x56, 0xB4, 0xE9), np.uint8)


# ----------------------------------------------------------------------------- cases
def case_paths(cache_root, model, source, r):
    """-> (clean cache, degraded cache, sequence names (clean, degraded) for the image lookup)."""
    if source == "real":
        stem = f"{r['condition']}__{r['scene']}"
        return (os.path.join(cache_root, model, "realx3d", stem + "__val.npz"),
                os.path.join(cache_root, model, "realx3d", stem + "__train.npz"))
    return (ss.clean_ref_path(cache_root, model, r["source_condition"], r["scene"]),
            ss.synth_cache_path(cache_root, model, r["scene"], r["condition"]))


def pick_cases(rows, value, top_k, per_scene, min_value):
    scored = [(value(r), r) for r in rows]
    scored = [(v, r) for v, r in scored if not math.isnan(v) and v > min_value]
    scored.sort(key=lambda t: -t[0])
    out, per = [], {}
    for v, r in scored:
        if per.get(r["scene"], 0) >= per_scene:
            continue
        per[r["scene"]] = per.get(r["scene"], 0) + 1
        out.append((v, r))
        if len(out) == top_k:
            break
    return out


def image_stack(cache_root, path, model, hw):
    """(S, H, W, 3) uint8 from the image-storing caches of the same sequence, or None."""
    from scripts.mask_figures import to_hwc_uint8
    rel = os.path.relpath(path, os.path.join(cache_root, model))
    for m in IMAGE_MODELS:
        p = os.path.join(cache_root, m, rel)
        if not os.path.exists(p):
            continue
        with np.load(p, allow_pickle=False) as z:
            if "images" not in z.files:
                continue
            imgs = np.stack([to_hwc_uint8(im) for im in z["images"]])
        if imgs.shape[1:3] != tuple(hw):
            from PIL import Image
            imgs = np.stack([np.asarray(Image.fromarray(im).resize((hw[1], hw[0]), Image.BILINEAR)) for im in imgs])
        return imgs
    return None


def choose_frames(fc, fd, region, frame, n):
    """Frames with the largest per-frame increase of flagged pixels (in the region, if any)."""
    S = len(fd)
    if region is not None and frame is None:
        inc = np.array([fpr(fd[i], region[i]) - fpr(fc[i], region[i]) if fc is not None else fpr(fd[i], region[i])
                        for i in range(S)])
    else:
        inc = fd.reshape(S, -1).mean(1) - (fc.reshape(S, -1).mean(1) if fc is not None else 0)
    inc = np.nan_to_num(inc, nan=-1)
    order = [int(i) for i in np.argsort(-inc, kind="stable")]
    if frame is not None:
        order = [frame] + [i for i in order if i != frame]
    return sorted(order[:n], key=lambda i: (i != frame, i))


# ----------------------------------------------------------------------------- drawing
def overlay(image, flag, region=None, dim=0.45):
    H, W = flag.shape
    base = np.full((H, W), 0.5) if image is None else image.astype(np.float32).mean(-1) / 255.0
    out = np.repeat((base * dim * 255)[..., None], 3, -1).astype(np.uint8)
    out[flag] = FP_COLOR
    return outline(out, region)


def outline(img, region):
    if region is None or not region.any():
        return img
    r = region
    edge = r & ~(np.roll(r, 1, 0) & np.roll(r, -1, 0) & np.roll(r, 1, 1) & np.roll(r, -1, 1))
    edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    out = img.copy()
    out[edge] = REGION_COLOR
    return out


def draw_case(case, frames, imgs_c, imgs_d, sc, fc, sd, fd, region, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hw = (fd if fd is not None else sd).shape[1:]
    cols = ["clean image", "degraded image", "clean mask", "degraded mask"] + (["degraded score"] if sd is not None
                                                                                else [])
    fig, axes = plt.subplots(len(frames), len(cols), squeeze=False,
                             figsize=(2.6 * len(cols), 2.6 * len(frames) * hw[0] / hw[1] + 0.7))
    if sd is not None:
        lo, hi = np.nanpercentile(sd, [1, 99])
        hi = hi if hi > lo else lo + 1e-6
    grey = np.full((*hw, 3), 128, np.uint8)
    for i, f in enumerate(frames):
        reg = None if region is None else region[f]
        ic = grey if imgs_c is None else imgs_c[f]
        idg = grey if imgs_d is None else imgs_d[f]
        panels = [ic, outline(idg, reg),
                  overlay(None if imgs_c is None else ic, fc[f] if fc is not None else np.zeros(hw, bool), reg),
                  overlay(None if imgs_d is None else idg, fd[f] if fd is not None else np.zeros(hw, bool), reg)]
        titles = ["", "", f"FPR {fpr(fc[f]) if fc is not None else NAN:.3f}",
                  f"FPR {fpr(fd[f]) if fd is not None else NAN:.3f}"
                  + ("" if reg is None or fd is None else f"  in region {fpr(fd[f], reg):.3f}")]
        for j, (p, t) in enumerate(zip(panels, titles)):
            axes[i][j].imshow(p)
            axes[i][j].set_title(t, fontsize=7)
        if sd is not None:
            axes[i][4].imshow(sd[f], cmap="viridis", vmin=lo, vmax=hi)
        axes[i][0].set_ylabel(f"frame {f}", fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    for j, c in enumerate(cols):
        axes[0][j].set_title(c + ("\n" + axes[0][j].get_title() if axes[0][j].get_title() else ""), fontsize=8)
    fig.suptitle(f"{case['spec']}  {case['source']}  {case['scene']}  {case['condition']}  "
                 f"({case['partition']})  {case['rank_value_name']} = {case['rank_value']:+.3f}", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Qualitative failure cases: degraded static pixels flagged as motion.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS), help="model:score_key[@threshold]")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=tuple(SOURCES))
    ap.add_argument("--top_k", type=int, default=6, help="cases per (spec, source)")
    ap.add_argument("--per_scene", type=int, default=2, help="at most this many cases of one scene")
    ap.add_argument("--n_frames", type=int, default=3)
    ap.add_argument("--min_value", type=float, default=0.0, help="only cases whose ranking value exceeds this")
    ap.add_argument("--study_dir", default=None, help="default <cache_root>/analysis/degradation_study")
    ap.add_argument("--out_dir", default=None, help="default <cache_root>/analysis/failure_cases")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    study_dir = args.study_dir or os.path.join(root, "analysis", "degradation_study")
    out_dir = args.out_dir or os.path.join(root, "analysis", "failure_cases")
    thresholds = load_thresholds(root)
    drawn = []
    for text in args.specs:
        spec = Spec(text, cfg, thresholds)
        if spec.skip:
            print(f"  spec {spec.name}: skipped ({spec.skip})")
            continue
        for source in args.sources:
            fname, value, has_region = SOURCES[source]
            p = os.path.join(study_dir, fname)
            if not os.path.exists(p):
                print(f"  {source}: no {p} (python -m scripts.degradation_study)")
                continue
            rows = [r for r in read_csv(p) if r["model"] == spec.model and r["score_key"] == spec.key]
            if source != "real" and rows and "condition" not in rows[0]:
                print(f"  {source}: {fname} has no condition column - rerun scripts.degradation_study")
                continue
            for rank, (v, r) in enumerate(pick_cases(rows, value, args.top_k, args.per_scene, args.min_value), 1):
                p_clean, p_deg = case_paths(root, spec.model, source, r)
                try:
                    sc, fc = spec.load(p_clean)
                    sd, fd = spec.load(p_deg)
                    shape = (fd if fd is not None else sd).shape
                    region = patch_region(root, r["scene"], r["condition"], shape) if has_region else None
                except (FileNotFoundError, KeyError, ValueError) as e:
                    print(f"  {spec.name} {source} {r['scene']} {r.get('condition')}: {e}")
                    continue
                if fd is None:
                    print(f"  {spec.name}: no threshold, nothing to draw")
                    break
                frame = int(r["frame"]) if source == "frame" else None
                frames = choose_frames(fc, fd, region, frame, args.n_frames)
                case = {"spec": spec.label, "source": source, "rank": rank, "scene": r["scene"],
                        "condition": r.get("condition", ""), "partition": r.get("partition", ""),
                        "rank_value_name": {"real": "delta_fpr", "sweep": "delta_fpr", "frame": "delta_fpr_frame",
                                            "patch": "delta_fpr_in"}[source],
                        "rank_value": v, "frames": " ".join(map(str, frames))}
                out = os.path.join(out_dir, spec.name.replace(":", "_"),
                                   f"{source}_{rank:02d}_{r['scene']}_{case['condition']}.png")
                draw_case(case, frames, image_stack(root, p_clean, spec.model, shape[1:]),
                          image_stack(root, p_deg, spec.model, shape[1:]), sc, fc, sd, fd, region, out)
                case["figure"] = out
                drawn.append(case)
                print(f"  {spec.label:32s} {source:5s} #{rank} {r['scene']:20s} {case['condition']:28s} "
                      f"{case['rank_value_name']} {v:+.3f} -> {out}")
    if not drawn:
        print("  no failure cases drawn")
        return None
    write_csv(drawn, os.path.join(out_dir, "failure_cases.csv"))
    return drawn


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
