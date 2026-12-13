"""
scripts/layers_motion.py on fake VGGT4D v2 caches (Isha's format, tests/mask_cache_fixture.py) over synthetic
Sintel scenes with GT motion masks, with per-layer motion signals and a fake degradation layer study planted at
known (field, layer) cues. No GPU, no data.

Usage:
    python -m pytest tests/test_layers_motion.py -q
"""
import csv
import os

import numpy as np
import pytest

from scripts import layers_motion as lm
from tests.mask_cache_fixture import TOK, sintel_scene, vggt4d_cache, write_paths

# configs/splits.yaml: alley_2 / bamboo_1 train, cave_2 heldout
SCENES = ("alley_2", "bamboo_1", "cave_2")
MOTION = {("qq_mean", 5): 3.0, ("kk_std", 12): -2.5}        # planted: shift on moving tokens
DEGRAD = {("qq_mean", 20): 0.9, ("kk_std", 12): 0.8}         # fake layer_study shift_strength


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def planted_cache(path, names, scene, moving_tok, rng):
    """v2 cache whose layer_* stats are N(0,1) noise plus MOTION[(field, layer)] on moving tokens."""
    vggt4d_cache(path, names, scene, moving_tok.astype(np.float32))
    with np.load(path) as z:
        full = {k: z[k] for k in z.files}
    S, h, w = moving_tok.shape
    for f in lm.FIELDS:
        x = rng.standard_normal((S, 24, h, w)).astype(np.float32)
        for (field, layer), shift in MOTION.items():
            if field == f:
                x[:, layer] += shift * moving_tok
        full[f"layer_{f}"] = x.astype(np.float16)
    np.savez_compressed(path, **full)


def token_truth(gt, valid):
    lab, mov = lm.token_labels(gt, valid, TOK)
    return lab, mov


@pytest.fixture
def world(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "sintel"
    rng = np.random.default_rng(0)
    truth = {}
    for scene in SCENES:
        names, gt, valid = sintel_scene(cfg, scene, n=6)
        lab, mov = token_truth(gt, valid)
        assert (lab & mov).sum() > 5 and (lab & ~mov).sum() > 5, "fixture needs both token classes"
        planted_cache(out / f"{scene}.npz", names, scene, mov & lab, rng)
        truth[scene] = (lab, mov)
    return {"paths": paths, "cfg": cfg, "out": out, "tmp": tmp_path, "truth": truth}


def write_layer_summary(path, sources=("real", "sweep")):
    """Fake scripts/layer_study.py layer_summary.csv: shift_strength 0.02-0.1 noise, DEGRAD planted."""
    rng = np.random.default_rng(1)
    rows = []
    for src in sources:
        for f in lm.FIELDS:
            for layer in range(24):
                s = DEGRAD.get((f, layer), rng.uniform(0.02, 0.1))
                rows.append({"source": src, "model": "vggt4d", "condition": "lowlight", "type": "lowlight",
                             "severity": "", "field": f, "layer": layer, "in_vggt4d_band": False, "n": 3,
                             "effect_mean": 3 * s, "abs_effect_mean": 3 * s, "shift_auroc_mean": 0.5 + s / 2,
                             "shift_strength_mean": s})
        rows.append({"source": src, "model": "vggt4d", "condition": "lowlight", "field": "term_mean1", "layer": "",
                     "shift_strength_mean": 0.99, "abs_effect_mean": 9})            # not a layer: ignored
        rows.append({"source": src, "model": "easi3r", "condition": "lowlight", "field": "qq_mean", "layer": 3,
                     "shift_strength_mean": 0.99, "abs_effect_mean": 9})            # other model: ignored
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, restval="")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- units
def test_token_labels_majority_of_valid_pixels():
    dyn = np.zeros((1, 4, 4), bool)
    valid = np.ones((1, 4, 4), bool)
    dyn[0, :2, :2] = [[1, 1], [1, 0]]          # token (0,0): 3/4 moving -> moving
    dyn[0, :2, 2:] = [[1, 1], [0, 0]]          # token (0,1): 2/4 -> not "most" -> static
    dyn[0, 2:, :2] = [[1, 0], [0, 0]]          # token (1,0): 1/2 valid moving ...
    valid[0, 2:, :2] = [[1, 1], [0, 0]]        # ... -> static; 2/4 valid, labelled at min_valid_frac 0.5
    dyn[0, 2:, 2:] = [[1, 0], [0, 0]]          # token (1,1): its only valid pixel moves -> moving ...
    valid[0, 2:, 2:] = [[1, 0], [0, 0]]        # ... but 1/4 valid: unlabelled at 0.5, labelled at 0.25
    lab, mov = lm.token_labels(dyn, valid, (2, 2))
    assert lab[0].tolist() == [[True, True], [True, False]]
    assert mov[0].tolist() == [[True, False], [False, False]]
    lab, mov = lm.token_labels(dyn, valid, (2, 2), min_valid_frac=0.25)
    assert lab[0, 1, 1] and mov[0, 1, 1]


def test_token_labels_non_divisible_grid():
    dyn = np.zeros((2, 7, 9), bool)
    dyn[:, :4, :5] = True
    lab, mov = lm.token_labels(dyn, np.ones_like(dyn), (2, 2))
    assert lab.all() and mov[:, 0, 0].all() and not mov[:, 1, 1].any()


def test_cohen_d_and_auroc_direction():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, 4000), rng.normal(0, 1, 6000)
    d = lm.cohen_d(pos, neg)
    sp = np.sqrt((3999 * pos.var(ddof=1) + 5999 * neg.var(ddof=1)) / 9998)
    assert d == pytest.approx((pos.mean() - neg.mean()) / sp, rel=1e-9)
    e = lm.effect_row(pos, neg, 10_000)
    assert 0.7 < e["auroc"] < 0.8 and e["strength"] == pytest.approx(2 * (e["auroc"] - 0.5))
    e2 = lm.effect_row(neg, pos, 10_000)
    assert e2["cohen_d"] == pytest.approx(-d) and e2["strength"] == pytest.approx(e["strength"], abs=1e-6)
    assert np.isnan(lm.effect_row(pos, [], 100)["auroc"]) and np.isnan(lm.cohen_d([1.0], neg))


def test_tercile_classes():
    assert lm.tercile_class([0, 1, 2, 3, 4, 5]) == ["low", "low", "", "", "high", "high"]
    assert lm.tercile_class([0, 1, 2, 3, 4, 5], floor=4.5) == ["low"] * 4 + ["low", "high"]
    assert lm.tercile_class([1.0, np.nan]) == ["", ""]


# ----------------------------------------------------------------------------- end to end
def test_planted_motion_layers_ranked_first_train_only(world):
    res = lm.main(["--paths", world["paths"], "--no_figures"])
    assert res["scenes"] == {"train": ["alley_2", "bamboo_1"], "heldout": ["cave_2"]}
    ranked = lm.rank_layers(res["pooled"], "train")
    assert {(r["field"], r["layer"]) for r in ranked[:2]} == set(MOTION)
    top = {(r["field"], r["layer"]): r for r in ranked}
    assert top[("qq_mean", 5)]["auroc"] > 0.9 and top[("qq_mean", 5)]["cohen_d"] > 2
    assert top[("kk_std", 12)]["auroc"] < 0.1 and top[("kk_std", 12)]["cohen_d"] < -1.5
    assert np.nanmedian([r["strength"] for r in ranked[2:]]) < 0.4          # noise layers
    held = {(r["field"], r["layer"]): r for r in res["pooled"] if r["partition"] == "heldout"}
    assert held[("qq_mean", 5)]["auroc"] > 0.9 and held[("qq_mean", 5)]["n_scenes"] == 1
    assert len(ranked) == 6 * 24 and len(held) == 6 * 24
    # pooled token counts are the truth from the GT masks
    lab, mov = zip(*(world["truth"][s] for s in ("alley_2", "bamboo_1")))
    assert top[("qq_mean", 5)]["n_moving"] == sum(int((a & b).sum()) for a, b in zip(lab, mov))
    assert top[("qq_mean", 5)]["n_static"] == sum(int((a & ~b).sum()) for a, b in zip(lab, mov))
    rows = read_rows(os.path.join(world["cfg"]["cache_root"], "results", "layers_motion_scenes.csv"))
    assert len(rows) == 3 * 6 * 24 and {r["partition"] for r in rows} == {"train", "heldout"}
    band = [r for r in rows if r["field"] == "qq_mean" and r["layer"] in ("3", "7")]
    assert all(r["in_vggt4d_band"] == "True" for r in band)
    md = open(os.path.join(world["cfg"]["cache_root"], "results", "layers_motion.md")).read()
    assert "| 1 |" in md and "No degradation layer effects found" in md and "cave_2" in md


def test_comparison_with_layer_study(world):
    cache = world["cfg"]["cache_root"]
    write_layer_summary(os.path.join(cache, "analysis", "layer_study", "layer_summary.csv"))
    res = lm.main(["--paths", world["paths"]])
    comp = {(r["field"], r["layer"]): r for r in res["comparison"]}
    assert len(comp) == 144
    assert comp[("qq_mean", 5)]["class"] == "motion_only"
    assert comp[("qq_mean", 20)]["class"] == "degradation_only"
    assert comp[("kk_std", 12)]["class"] == "both"
    assert comp[("qq_mean", 20)]["deg_measure"] == "strength" and comp[("qq_mean", 20)]["deg_n"] == 2
    assert comp[("qq_mean", 3)]["deg_strength"] < 0.2                     # easi3r row did not leak in
    for f in ("effect_vs_layer.png", "motion_vs_degradation.png"):
        assert os.path.getsize(os.path.join(cache, "figures", "layers_motion", f)) > 0
    md = open(os.path.join(cache, "results", "layers_motion.md")).read()
    assert "Respond to motion but not degradation" in md and "Spearman" in md
    assert os.path.exists(os.path.join(cache, "results", "layers_motion_vs_degradation.csv"))
    # --deg_sources restricts the averaged rows
    res = lm.main(["--paths", world["paths"], "--no_figures", "--deg_sources", "real"])
    assert {r["deg_n"] for r in res["comparison"]} == {1}


def test_signal_check_all_fallback(world):
    cache = world["cfg"]["cache_root"]
    os.makedirs(os.path.join(cache, "analysis"))
    row = {"scene": "Akikaze", "condition": "lowlight"}
    for f in lm.FIELDS:
        for layer in range(24):
            row[f"d_{f}_L{layer}"] = {("qq_mean", 20): -4.0, ("kk_std", 12): 3.5}.get((f, layer), 0.1 * (layer % 3))
    with open(os.path.join(cache, "analysis", "signal_check_all.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(row))
        w.writeheader()
        w.writerow(row)
    res = lm.main(["--paths", world["paths"], "--no_figures"])
    comp = {(r["field"], r["layer"]): r for r in res["comparison"]}
    assert comp[("qq_mean", 20)]["deg_measure"] == "abs_d" and comp[("qq_mean", 20)]["deg_abs_d"] == 4.0
    assert comp[("qq_mean", 20)]["class"] == "degradation_only" and comp[("kk_std", 12)]["class"] == "both"


def test_cached_gt_masks_used_and_mismatch_recomputed(world, capsys):
    """A matching <cache_root>/gt_masks/sintel/<scene>.npz is used as is; a stale one is recomputed."""
    cache = world["cfg"]["cache_root"]
    gdir = os.path.join(cache, "gt_masks", "sintel")
    os.makedirs(gdir)
    with np.load(world["out"] / "alley_2.npz") as z:
        names, (S, H, W) = list(z["frame_names"]), z["dynamic_score"].shape
    np.savez_compressed(os.path.join(gdir, "alley_2.npz"), dynamic=np.zeros((S, H, W), bool),
                        valid=np.ones((S, H, W), bool), frame_names=np.array(names))      # nothing moves
    np.savez_compressed(os.path.join(gdir, "bamboo_1.npz"), dynamic=np.zeros((S, H, W), bool),
                        valid=np.ones((S, H, W), bool), frame_names=np.array(["x"] * S))  # stale
    res = lm.main(["--paths", world["paths"], "--no_figures"])
    assert "bamboo_1.npz does not match" in capsys.readouterr().out
    per = {(r["scene"], r["field"], r["layer"]): r for r in res["scene_rows"]}
    assert per[("alley_2", "qq_mean", 5)]["n_moving"] == 0 and np.isnan(per[("alley_2", "qq_mean", 5)]["auroc"])
    assert per[("bamboo_1", "qq_mean", 5)]["auroc"] > 0.9


def test_v1_and_lite_caches_skipped(world, capsys):
    p = world["out"] / "bamboo_1.npz"
    with np.load(p) as z:
        full = {k: z[k] for k in z.files if not k.startswith("layer_")}
    np.savez_compressed(p, **full)
    (world["out"] / "alley_2__jpeg_3.npz").write_bytes(p.read_bytes())          # degraded: not a clean cache
    res = lm.main(["--paths", world["paths"], "--no_figures"])
    assert "skip bamboo_1.npz" in capsys.readouterr().out
    assert res["scenes"] == {"train": ["alley_2"], "heldout": ["cave_2"]}


def test_no_caches(tmp_path):
    paths, cfg = write_paths(tmp_path)
    assert lm.main(["--paths", paths]) is None
    assert "No VGGT4D v2 caches" in open(os.path.join(cfg["cache_root"], "results", "layers_motion.md")).read()
