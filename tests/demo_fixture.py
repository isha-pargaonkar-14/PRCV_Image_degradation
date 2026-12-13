"""
Tiny fake versions of the two demo archives (README "Demo"), in their downloaded layouts:

    <data>/demo_assets/cache/{vggt4d,degscore,gt_masks}/sintel/...   + <data>/demo_assets/results/... (NEXT TO cache/)
    <data>/hinoki_demo/cache/{vggt4d,vggt4d_rerun,vggt4d_da,easi3r,degscore}/realx3d/... + cache/results/...

Part A: the synthetic Sintel world of tests/adaptive_fixture.py with temple_2 added as a held-out scene; the shipped
JSON files are made by the real fitting code (eval.fusion --include_degraded, scripts.tune_mask_threshold,
eval.adaptive_threshold), then temple_2 and its motion blur 3 copy are copied into the archive layout. No adaptive
fit is made for geometric (identically 0 here, t0 = 0) or fused_lr_deg, so the demo's "fixed only" path runs too.
Part B: hand-made 4-frame Hinoki captures whose numbers are known exactly: Isha's only_dark_channel model is
d = sigmoid((dark_channel - 0.5) / 0.1) with tau 0.5, so a pixel is un-flagged iff its dark channel > 0.5.
The smoke capture's cue file is shipped; the clean capture's is not (the demo computes it from RGB).

Usage:
    from tests.demo_fixture import build_demo_data, expected
    data, world_paths = build_demo_data(tmp_path)          # <tmp>/demo_data, the fit world's paths yaml
"""
import csv
import os
import shutil

import numpy as np

from tests.adaptive_fixture import BLUR3, SCENES

A_SCENE = "temple_2"                                   # heldout in configs/splits.yaml
B_HW = (28, 64)
B_FRAMES = 4
B_SMOKE, B_CLEAN = "smoke__Hinoki__train", "smoke__Hinoki__val"


# ----------------------------------------------------------------------------- Part A
def build_part_a(tmp_path, data):
    import json
    from data.sintel_masks import gt_dynamic_masks
    from eval import adaptive_threshold as at
    from eval import fusion as fu
    from scripts import tune_mask_threshold as tm
    from tests.adaptive_fixture import build_world
    from tests.mask_cache_fixture import HW
    world = tmp_path / "world"
    world.mkdir()
    paths, cfg = build_world(world, conditions=(BLUR3,), scenes={**SCENES, A_SCENE: False})
    root = cfg["cache_root"]
    fu.main(["--paths", paths, "--model", "vggt4d", "--include_degraded"])
    for key in ("vggt4d_global", "geometric", "fused_rule_mean", "fused_lr_deg"):
        tm.main(["--paths", paths, "--model", "vggt4d", "--score_key", key, "--static_datasets", "none"])
    for key in ("vggt4d_global", "fused_rule_mean"):     # geometric is 0 here (t0 = 0): no multiplicative fit
        at.main(["--paths", paths, "--model", "vggt4d", "--score_key", key])
    assets = data / "demo_assets"
    for sub, names in (("vggt4d", (A_SCENE, f"{A_SCENE}__{BLUR3}")), ("degscore", (A_SCENE, f"{A_SCENE}__{BLUR3}"))):
        d = assets / "cache" / sub / "sintel"
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(os.path.join(root, sub, "sintel", n + ".npz"), d / (n + ".npz"))
    with np.load(assets / "cache" / "vggt4d" / "sintel" / f"{A_SCENE}.npz") as z:
        names = [str(n) for n in z["frame_names"]]
    dyn, valid = gt_dynamic_masks(cfg["sintel_root"], A_SCENE, names, HW)
    g = assets / "cache" / "gt_masks" / "sintel"
    g.mkdir(parents=True)
    np.savez_compressed(g / f"{A_SCENE}.npz", dynamic=dyn, valid=valid, frame_names=np.array(names))
    res = assets / "results"
    (res / "fusion").mkdir(parents=True)
    for f in ("score_scales.json", "thresholds.json", "thresholds_adaptive.json", "degscore_model.json",
              os.path.join("fusion", "vggt4d.json")):
        shutil.copy(os.path.join(root, "results", f), res / f)
    assert not {"geometric", "fused_lr_deg"} & set(json.load(open(res / "thresholds_adaptive.json"))["vggt4d"])
    return assets, paths            # the demo's cfg has no sintel_root: it can only read the archive


# ----------------------------------------------------------------------------- Part B
def dark_channel_images(level, n=B_FRAMES, hw=B_HW, seed=0):
    """(S,3,H,W) uint8 whose per-pixel RGB minimum is `level` (0-1 map (S,H,W) or scalar) everywhere; the dark
    channel cue (a 15 px min filter) is then the local minimum of `level`."""
    rng = np.random.default_rng(seed)
    lv = np.broadcast_to(np.asarray(level, np.float32), (n, *hw))
    base = np.round(lv * 255)
    imgs = np.stack([base + rng.integers(0, 30, (n, *hw)) for _ in range(3)], 1)
    imgs[:, 0] = base                                   # red channel = the minimum
    return np.clip(imgs, 0, 255).astype(np.uint8)


def smoke_level():
    """Smoke capture: left half hazy (dark channel 0.8), right half clear (0.2), wide enough that the 15 px
    minimum filter keeps the left 24 columns above 0.5."""
    lv = np.full((B_FRAMES, *B_HW), 0.2, np.float32)
    lv[:, :, :40] = 0.8
    return lv


def flags(cols, n=B_FRAMES, hw=B_HW):
    m = np.zeros((n, *hw), np.uint8)
    m[:, 4:12, cols] = 1
    return m


def write_npz(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fields)


def meta(name):
    cond, scene, split = name.split("__")
    return dict(frame_names=np.array([f"{i:03d}" for i in range(B_FRAMES)]), scene=scene, condition=cond,
                split=split, dataset="realx3d")


# flagged regions: VGGT4D left 8 columns (hazy) + 4 right (clear); Easi3R 8 hazy + 0 clear
V_FLAG = np.r_[2:10, 50:54]
E_FLAG = np.r_[2:10]


def expected():
    """{(sequence, mask): (fpr_before, fpr_after)} the demo must report."""
    from scipy.ndimage import minimum_filter
    out = {}
    for name, lv in ((B_SMOKE, smoke_level()), (B_CLEAN, np.full((B_FRAMES, *B_HW), 0.1, np.float32))):
        dc = np.stack([minimum_filter(dark_channel_images(lv)[i].transpose(1, 2, 0).min(-1) / 255.0, 15,
                                      mode="reflect") for i in range(B_FRAMES)])
        hazy = 1 / (1 + np.exp(-(dc - 0.5) / 0.1)) > 0.5
        for lab, cols in (("VGGT4D", V_FLAG), ("Easi3R", E_FLAG)):
            m = flags(cols).astype(bool)
            out[(name, lab)] = (float(m.mean()), float((m & ~hazy).mean()))
    return out


def build_part_b(data):
    from degscore.cues import compute_cues
    from degscore.data import cue_path
    from degscore.scorer import DegradationScorer, save_model
    root = data / "hinoki_demo" / "cache"
    sc = DegradationScorer.from_dict({"combine": "logreg", "cues": ["dark_channel"], "mean": [0.5], "std": [0.1],
                                      "w": [1.0], "b": 0.0})
    full = DegradationScorer.from_dict({"combine": "logreg", "cues": ["blur"], "mean": [0.0], "std": [1.0],
                                        "w": [1.0], "b": 0.0})
    save_model(str(root), {"full": full, "only_dark_channel": sc}, 15, {"test": True},
               tau={"only_dark_channel": {"vggt4d:dyn_mask_stage1": 0.5, "easi3r:dynamic_mask_easi3r": 0.5},
                    "full": {"vggt4d:dyn_mask_stage1": 0.9}})
    levels = {B_SMOKE: smoke_level(), B_CLEAN: np.full((B_FRAMES, *B_HW), 0.1, np.float32)}
    for name, lv in levels.items():
        imgs = dark_channel_images(lv)
        conf = np.full((B_FRAMES, *B_HW), 2.0, np.float16)
        m = meta(name)
        write_npz(root / "vggt4d" / "realx3d" / f"{name}.npz", images=imgs, depth_conf=conf,
                  dyn_mask_stage1=flags(V_FLAG), dynamic_score=flags(V_FLAG).astype(np.float16), **m)
        write_npz(root / "easi3r" / "realx3d" / f"{name}.npz", dynamic_mask_easi3r=flags(E_FLAG).astype(bool), **m)
        write_npz(root / "vggt4d_rerun" / "realx3d" / f"{name}.npz", mask_used=flags(V_FLAG),
                  mask_source="vggt4d:dyn_mask_stage1", degscore_tau=np.float32(np.nan), **m)
        corr = flags(V_FLAG).astype(bool) & ~(lv > 0.5)          # matches the cue except at the 15 px border
        write_npz(root / "vggt4d_da" / "realx3d" / f"{name}.npz", mask_used=corr.astype(np.uint8),
                  mask_source="degscore:only_dark_channel@0.5", degscore_tau=np.float32(0.5), **m)
    cues = compute_cues(dark_channel_images(levels[B_SMOKE]), cues=("dark_channel",))
    p = cue_path(str(root), "realx3d", B_SMOKE)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, cue_dark_channel=cues["dark_channel"].astype(np.float16),
                        frame_names=meta(B_SMOKE)["frame_names"], window=15, cues_version=1)
    cols = ["condition", "scene", "split", "ATE", "RPE_trans", "AUC@30", "depth_AbsRel", "geom_Chamfer"]
    rows = {"vggt4d_rerun": [["smoke", "Hinoki", "train", 0.100, 0.02, 0.80, 0.050, 0.030],
                             ["smoke", "Hinoki", "val", 0.050, 0.01, 0.90, 0.040, 0.020],
                             ["smoke", "Koharu", "train", 9.0, 9.0, 0.1, 0.9, 0.9]],
            "vggt4d_da": [["smoke", "Hinoki", "train", 0.101, 0.02, 0.80, 0.050, 0.030],
                          ["smoke", "Hinoki", "val", 0.050, 0.01, 0.90, 0.040, 0.020]]}
    for m, rs in rows.items():
        with open(root / "results" / f"realx3d_{m}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(rs)
    return root


def build_demo_data(tmp_path, parts=("A", "B")):
    """-> (<tmp>/demo_data, paths yaml of the world Part A was fitted in, or None)."""
    data = tmp_path / "demo_data"
    data.mkdir()
    paths = None
    if "A" in parts:
        _, paths = build_part_a(tmp_path, data)
    if "B" in parts:
        build_part_b(data)
    return data, paths
