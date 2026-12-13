"""
eval/adaptive_threshold.py, eval/run_mask_eval.py --adaptive_threshold, scripts/degradation_motion.py
--adaptive_threshold and scripts/adaptive_threshold_compare.py: synthetic motion scores that SHRINK with the
degradation, where the adaptive threshold t0 * g(d) recovers the misses the fixed clean threshold makes, within
the static-scene FPR constraint, fitted on train-partition seen-type sequences only.

Usage:
    python -m pytest tests/test_adaptive_threshold.py -q
"""
import csv
import json

import numpy as np
import pytest

from eval import adaptive_threshold as at
from tests.adaptive_fixture import BLUR3, CONDITIONS, HAZE3, JPEG1, SCENES, STRONG_SHRINK, build_world

TRAIN_MOVING, HELDOUT = ("alley_2", "bamboo_1"), ("cave_2", "market_2")


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- the threshold itself
def test_g_is_monotone_decreasing_and_one_at_zero():
    d = np.linspace(0, 1, 11)
    for fam, p in (("exp", {"k": 2.0}), ("exp_hinge", {"k": 2.0, "d0": 0.3})):
        v = at.g(d, fam, p)
        assert v[0] == 1 and np.all(np.diff(v) <= 0) and np.all(v > 0)
    assert np.all(at.g(np.array([0.0, 0.1, 0.25]), "exp_hinge", {"k": 5.0, "d0": 0.3}) == 1)   # below d0: t0
    assert np.all(at.g(d, "exp", {"k": 0.0}) == 1)                          # k = 0: the fixed threshold
    with pytest.raises(ValueError):
        at.g(d, "exp", {"k": -1.0})
    assert at.threshold_map(0.4, np.array([np.nan]), "exp", {"k": 3.0})[0] == pytest.approx(0.4)   # NaN d -> t0


def test_frame_and_sequence_levels():
    d = np.zeros((2, 3, 4), np.float32)
    d[0, 0, :2] = 1.0
    valid = np.ones_like(d, bool)
    f = at.frame_level(d, "frame", valid)
    assert f.shape == d.shape and np.allclose(f[0], 2 / 12) and np.allclose(f[1], 0)
    assert np.allclose(at.frame_level(d, "sequence"), 2 / 24)
    np.testing.assert_array_equal(at.frame_level(d, "pixel"), d)


@pytest.mark.parametrize("family,d0", [("exp", 0.0), ("exp_hinge", 0.4)])
def test_exact_counts_equal_direct_thresholding(family, d0):
    rng = np.random.default_rng(0)
    S, H, W = 3, 9, 11
    score = rng.random((S, H, W)).astype(np.float32)
    score[0, 0, :3] = (0.0, np.nan, -0.2)
    d = rng.random((S, H, W)).astype(np.float32)
    d[1] = 0.0
    gt, valid = rng.random((S, H, W)) < 0.3, rng.random((S, H, W)) < 0.9
    t0, ks = 0.6, np.array([0.0, 0.37, 1.3, 4.1, 9.0])
    c = at.sequence_counts(score, d, gt, valid, t0, ks, (d0,))
    for j, k in enumerate(ks):
        params = {"k": k, "d0": d0} if family == "exp_hinge" else {"k": k}
        t = t0 * at.g(d, family, params)
        pred = np.nan_to_num(score, nan=-1) > t
        assert c["tp"][0, j] == (pred & gt & valid).sum() and c["fp"][0, j] == (pred & ~gt & valid).sum()
    assert c["n_dyn"] == (gt & valid).sum() and c["n_static"] == (~gt & valid).sum()


# ----------------------------------------------------------------------------- selection on synthetic scores
def synthetic_records(rng, a=1.2, sevs=(0.25, 0.5, 0.75), t0=0.5, static_range=(0.0, 0.18)):
    """Moving sequences: moving pixels score U(0.55, 1) * exp(-a d), static ones U(0, 0.4) * exp(-a d); static
    sequences keep U(*static_range) at every d (degradation does not make them move, it only lowers t)."""
    recs = []
    for d in (0.0,) + tuple(sevs):
        for static in (False, True):
            S, H, W = 2, 20, 20
            gt = np.zeros((S, H, W), bool)
            if not static:
                gt[:, 5:12, 5:12] = True
            s = np.where(gt, rng.uniform(0.55, 1.0, gt.shape), rng.uniform(0, 0.4, gt.shape))
            s = s * np.exp(-a * d) if not static else rng.uniform(*static_range, gt.shape)
            dm = np.full(gt.shape, d, np.float32)
            c = at.sequence_counts(s, dm, gt, np.ones_like(gt), t0, at.k_grid_of(), (0.0,))
            recs.append({"name": f"{'static' if static else 'moving'}_{d}", "static": static, "degraded": d > 0,
                         "d": d, **c})
    return recs


def miss_at(r, j):
    return 1 - r["tp"][0, j] / r["n_dyn"]


def test_adaptive_recovers_the_misses_the_fixed_threshold_makes():
    recs = synthetic_records(np.random.default_rng(0))
    kg = at.k_grid_of()
    curves = at.pooled_curves(recs)
    i, j, ok = at.select(curves, kg, (0.0,), 0.1)
    assert ok and kg[j] > 0
    moving = {r["d"]: r for r in recs if not r["static"]}
    fixed = [miss_at(moving[d], 0) for d in sorted(moving)]
    adaptive = [miss_at(moving[d], j) for d in sorted(moving)]
    assert fixed[0] == 0 and fixed[-1] > 0.5 and np.all(np.diff(fixed) >= 0)     # misses grow with d (fixed t)
    assert max(adaptive) < 0.05                                                  # ... and come back (adaptive)
    assert curves["static_fpr"][i, j] <= 0.1 and curves["miss_rate"][i, j] < curves["miss_rate"][i, 0]


def test_static_fpr_constraint_binds():
    """Static scores just under t0: lowering t flags them, so k stops where the static FPR reaches 0.1."""
    recs = synthetic_records(np.random.default_rng(1), static_range=(0.3, 0.48))
    kg = at.k_grid_of()
    curves = at.pooled_curves(recs)
    _, j, ok = at.select(curves, kg, (0.0,), 0.1)
    free_j = int(np.nanargmin(curves["miss_rate"][0]))
    assert ok and 0 < j < free_j                                # stopped before the unconstrained optimum
    assert curves["static_fpr"][0, j] <= 0.1 < curves["static_fpr"][0, j + 1]
    assert curves["miss_rate"][0, j] < curves["miss_rate"][0, 0]


def test_infeasible_keeps_the_fixed_threshold_and_no_static_is_an_error():
    recs = synthetic_records(np.random.default_rng(2), static_range=(0.3, 0.6))      # 1/3 above t0 already
    kg = at.k_grid_of()
    curves = at.pooled_curves(recs)
    assert curves["static_fpr"][0, 0] > 0.1
    assert at.select(curves, kg, (0.0,), 0.1) == (0, 0, False)
    with pytest.raises(ValueError, match="static"):
        at.select(at.pooled_curves([r for r in recs if not r["static"]]), kg, (0.0,), 0.1)


# ----------------------------------------------------------------------------- fake caches end to end
def tune(paths, model, key):
    from scripts import tune_mask_threshold as tm
    tm.main(["--paths", paths, "--model", model, "--score_key", key, "--static_datasets", "none"])
    root = paths.replace("paths_test.yaml", "cache")
    return json.load(open(f"{root}/results/thresholds.json"))[model][key]


@pytest.fixture
def vggt4d_world(tmp_path):
    paths, cfg = build_world(tmp_path)
    t0 = tune(paths, "vggt4d", "vggt4d_global")
    return paths, cfg, t0, tmp_path / "cache" / "results"


def test_fit_reads_train_seen_type_sequences_only(vggt4d_world, monkeypatch):
    paths, cfg, t0, res = vggt4d_world
    root = res.parent / "vggt4d" / "sintel"
    forbidden = [root / f"{s}.npz" for s in HELDOUT] + [root / f"{s}__{c}.npz" for s in HELDOUT for c in CONDITIONS] \
        + [root / f"{s}__{HAZE3}.npz" for s in SCENES]
    for f in forbidden:                                       # unreadable: opening one would fail the fit
        f.write_bytes(b"not an npz")
    opened, real_load = [], np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (opened.append(str(f)), real_load(f, *a, **k))[1])
    e = at.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global"])
    assert not {str(f) for f in forbidden} & set(opened)
    assert str(root / f"alley_2__{BLUR3}.npz") in opened
    train = ("alley_2", "bamboo_1", "sleeping_1")
    assert sorted(e["sequences"]) == sorted([s for s in train] + [f"{s}__{c}" for s in train for c in (JPEG1, BLUR3)])
    assert sorted(e["static_sequences"]) == sorted(["sleeping_1"] + [f"sleeping_1__{c}" for c in (JPEG1, BLUR3)])
    assert e["conditions"] == sorted([JPEG1, BLUR3])
    assert {n for n, r in e["excluded"].items() if r == "heldout scene"} == \
        set(HELDOUT) | {f"{s}__{c}" for s in HELDOUT for c in CONDITIONS}
    assert {n for n, r in e["excluded"].items() if r.startswith("unseen type")} == {f"{s}__{HAZE3}" for s in train}
    assert e["t0"] == t0 and e["feasible"] and e["params"]["k"] > 0
    assert e["fixed"]["miss_rate_degraded"] > 0.3 and e["fit"]["miss_rate_degraded"] < 0.05
    assert e["fit"]["static_fpr"] <= 0.1
    saved = json.load(open(res / "thresholds_adaptive.json"))["vggt4d"]["vggt4d_global"]
    assert saved["params"] == e["params"]
    curve = read_rows(res / "adaptive_threshold" / "vggt4d__vggt4d_global_curve.csv")
    assert sum(r["selected"] == "True" for r in curve) == 1


def test_mask_eval_and_degradation_motion_fixed_vs_adaptive(vggt4d_world, capsys):
    from eval import run_mask_eval as rme
    from scripts import degradation_motion as dm
    paths, cfg, t0, res = vggt4d_world
    at.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global"])
    base = ["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global"]
    with pytest.raises(SystemExit, match="drop --dyn_thresh"):
        rme.main(base + ["--adaptive_threshold", "--dyn_thresh", "0.3"])
    rme.main(base + ["--condition", BLUR3, "--adaptive_threshold"])
    rows = [r for r in read_rows(res / BLUR3 / f"masks_sintel_vggt4d__vggt4d_global__t{t0:g}__adaptive.csv")
            if r["level"] == "sequence"]
    assert len(rows) == len(SCENES) and {r["threshold_mode"] for r in rows} == {"adaptive"}
    assert {r["threshold_source"] for r in rows} == {"thresholds_adaptive.json"}
    assert all(float(r["thresh_mean"]) < t0 and float(r["deg_mean"]) > 0.7 for r in rows)

    dm.main(["--paths", paths, "--models", "vggt4d", "--datasets", "sintel", "--adaptive_threshold",
             "--run_missing", "--no_regions"])
    out = capsys.readouterr().out
    assert "FAILED" not in out
    fva = read_rows(res / "degradation_motion__adaptive_fixed_vs_adaptive.csv")
    get = {(r["type"], r["severity"], r["group"]): r for r in fva}
    for group in ("train", "heldout"):                         # heldout: never fitted on, recovers too
        r = get[("motion_blur", "3", group)]
        assert float(r["deg_miss_rate_fixed"]) > 0.3 and float(r["deg_miss_rate_adaptive"]) < 0.05
        assert float(r["recovered_miss_rate"]) > 0.9 and float(r["deg_iou_adaptive"]) > float(r["deg_iou_fixed"])
    haze = get[("haze", "3", "heldout")]
    assert haze["unseen_type"] == "True" and float(haze["deg_miss_rate_adaptive"]) < float(haze["deg_miss_rate_fixed"])
    assert ("all unseen", "3", "train") in get and ("all seen", "3", "train") in get
    st = get[("all seen", "3", "static")]
    assert float(st["deg_fpr_adaptive"]) <= 0.1
    md = (res / "degradation_motion__adaptive.md").read_text()
    assert "Fixed vs adaptive threshold: vggt4d" in md and "unseen type" in md and "recovered" in md
    assert (res.parent / "figures" / "degradation_motion__adaptive" / "vggt4d_fixed_vs_adaptive_miss_rate.png").exists()
    assert not (res / "degradation_motion.md").exists()                # the default report is not overwritten


def test_stale_fit_and_missing_cue_file(vggt4d_world, capsys):
    from eval import run_mask_eval as rme
    from degscore import cue_path
    paths, cfg, t0, res = vggt4d_world
    at.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global"])
    import os
    os.remove(cue_path(cfg["cache_root"], "sintel", f"cave_2__{BLUR3}"))
    rme.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--condition", BLUR3,
              "--adaptive_threshold"])
    assert "FAILED cave_2__" in capsys.readouterr().out
    th = json.load(open(res / "thresholds.json"))
    th["vggt4d"]["vggt4d_global"] = t0 * 1.1                            # re-tuned: the fit is stale
    json.dump(th, open(res / "thresholds.json", "w"))
    with pytest.raises(SystemExit, match="refit"):
        rme.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--adaptive_threshold"])


def test_easi3r_constraint_binds_and_hinge_family(tmp_path):
    paths, cfg = build_world(tmp_path, models=("easi3r",), shrink=STRONG_SHRINK)
    tune(paths, "easi3r", "easi3r_global")
    e = at.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global"])
    assert e["feasible"] and 0.05 < e["fit"]["static_fpr"] <= 0.1                    # the constraint binds
    assert e["fit"]["miss_rate"] < e["fixed"]["miss_rate"]
    h = at.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global", "--family", "exp_hinge",
                 "--deg_level", "frame"])
    assert set(h["params"]) == {"k", "d0"} and h["deg_level"] == "frame"
    assert h["fit"]["miss_rate"] <= e["fit"]["miss_rate"] and h["fit"]["static_fpr"] <= 0.1


def test_fused_keys_and_compare_includes_fused_lr_deg(tmp_path, capsys):
    from eval import fusion as fu
    from scripts import adaptive_threshold_compare as ac
    paths, cfg = build_world(tmp_path, conditions=(JPEG1, BLUR3, HAZE3))
    res = tmp_path / "cache" / "results"
    ac.main(["--paths", paths, "--specs", "vggt4d:fused_lr_deg", "--list_commands"])
    assert "--include_degraded" in capsys.readouterr().out                       # prerequisite listed
    fu.main(["--paths", paths, "--model", "vggt4d", "--include_degraded"])
    for key in ("vggt4d_global", "fused_rule_mean", "fused_lr_deg"):
        tune(paths, "vggt4d", key)
    for key in ("vggt4d_global", "fused_rule_mean"):                             # fused_lr_deg: fixed only
        e = at.main(["--paths", paths, "--model", "vggt4d", "--score_key", key])
        assert e["fit"]["static_fpr"] <= 0.1
    specs = ["vggt4d:vggt4d_global", "vggt4d:fused_rule_mean", "vggt4d:fused_lr_deg"]
    ac.main(["--paths", paths, "--specs", *specs, "--run_missing"])
    rows = read_rows(res / "adaptive_threshold_compare.csv")
    assert {r["spec"] for r in rows} == set(specs)
    lr = [r for r in rows if r["spec"] == "vggt4d:fused_lr_deg"]
    assert all(r["has_adaptive"] == "False" for r in lr) and all(r["deg_miss_rate_adaptive"] == "nan" for r in lr)
    g = [r for r in rows if r["spec"] == "vggt4d:vggt4d_global" and r["type"] == "all seen" and r["severity"] == "3"
         and r["group"] == "train"][0]
    assert float(g["deg_miss_rate_adaptive"]) < float(g["deg_miss_rate_fixed"])
    md = (res / "adaptive_threshold_compare.md").read_text()
    assert "`vggt4d:fused_lr_deg` | fixed" in md and "`vggt4d:vggt4d_global` | adaptive" in md
    assert "unseen s3" in md and "Static scenes" in md and "no adaptive fit" in md
