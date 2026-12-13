"""
Fused motion score (eval/fusion.py): synthetic cues where each cue is right on different pixels / scenes and the
fusion beats both; the parallax gate (predicted poses + depth, scale-free); train-partition, clean-only fitting;
missing-cue handling; Isha's degradation score as an optional regression input; the regression variants (no
per-sequence parallax, stronger L2); leave-one-scene-out CV exposing an over-parameterised fit that wins on train,
and LOSO-only key selection (folds never see the held scene, no heldout pixel is sampled); the fused keys through every
--score_key reader (run_mask_eval, tune_mask_threshold, mask_figures, lite degraded caches, degradation_motion)
and scripts/fusion_compare.py's per-scene oracle. Fake caches in Isha's v2 VGGT4D format (tests/fusion_fixture.py).

Usage:
    python -m pytest tests/test_fusion.py -q
"""
import csv
import json

import numpy as np
import pytest

from eval import fusion as fu
from eval import mask_scores as ms
from eval import run_mask_eval
from eval.mask import auroc
from scripts import degradation_motion as dm
from scripts import fusion_compare as fc
from scripts import mask_figures as mf
from scripts import tune_mask_threshold as tm
from tests.fusion_fixture import HELDOUT_SCENES, JPEG3, TRAIN_SCENES, build_caches


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- synthetic cues (no caches)
def synthetic_sequence(rng, regime, S=4, H=16, W=16):
    """Raw cues of one sequence + GT. 'translate': geometric right, attention noise, large parallax; 'still':
    the reverse, ~zero parallax; 'conf': parallax constant, geometric right where depth_conf is high and
    attention right where it is low."""
    gt = np.zeros((S, H, W), bool)
    r, c = rng.integers(0, H - 6), rng.integers(0, W - 6)
    gt[:, r:r + 6, c:c + 6] = True
    good = lambda: 0.6 * gt + 0.4 * rng.random(gt.shape)              # noqa: E731
    noise = lambda: rng.random(gt.shape)                               # noqa: E731
    conf = np.log(rng.uniform(1, 3, gt.shape))
    if regime == "translate":
        att, geo, pf = noise(), good(), rng.uniform(0.1, 0.3, S)
    elif regime == "still":
        att, geo, pf = good(), noise(), rng.uniform(0.0, 0.003, S)
    else:
        hi = rng.random(gt.shape) < 0.5
        conf = np.where(hi, np.log(5.0), np.log(1.2)) + 0.05 * rng.standard_normal(gt.shape)
        att, geo = np.where(hi, noise(), good()), np.where(hi, good(), noise())
        pf = np.full(S, 0.05)
    cues = {"attention": att.astype(np.float32) * 1e-3,                # any monotone scale: the fit takes the CDF
            "geometric": geo.astype(np.float32), "conf": conf.astype(np.float32),
            "parallax_frame": pf.astype(np.float32), "parallax_seq": float(np.median(pf))}
    return cues, gt


def samples(seqs):
    """Every pixel of the sequences -> (sampled cues, labels), the layout collect() returns."""
    out, ys = {}, []
    for cues, gt in seqs:
        S, H, W = gt.shape
        idx = np.arange(gt.size)
        for k, v in fu.gather(cues, idx, H * W).items():
            out.setdefault(k, []).append(v)
        ys.append(gt.ravel())
    return {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(ys)


def pooled_auroc(seqs, score_fn):
    s = np.concatenate([score_fn(c).ravel() for c, _ in seqs])
    return auroc(s, np.concatenate([g.ravel() for _, g in seqs]))


def fit_synthetic(regimes, seed=0, n_each=6):
    rng = np.random.default_rng(seed)
    train = [synthetic_sequence(rng, r) for r in regimes for _ in range(n_each)]
    test = [synthetic_sequence(rng, r) for r in regimes for _ in range(n_each)]
    bal, y = samples(train)
    return fu.fit_from_samples(bal, y, bal, "vggt4d"), test


def test_parallax_fusion_beats_each_cue_on_new_sequences():
    params, test = fit_synthetic(("translate", "still"))
    single = {c: pooled_auroc(test, lambda cues, c=c: cues[c]) for c in ("attention", "geometric")}
    best = max(single.values())
    assert best < 0.85
    for key in ("fused_rule_parallax", "fused_lr"):
        assert pooled_auroc(test, lambda cues: fu.fuse(cues, key, params)) > best + 0.1, key
    g = params["gates"]["parallax"]
    assert np.log(0.003) < g["centre"] < np.log(0.1)                      # the gate sits between the regimes
    lr = params["lr"]["fused_lr"]
    w = dict(zip(lr["features"], lr["w"]))
    assert w["geometric*lpf"] > 0 > w["attention*lpf"]                    # geometric up-weighted with parallax
    assert "fused_lr_deg" not in params["lr"] and "fused_lr_deg" in params["lr_notes"]


def test_conf_rule_uses_geometric_where_depth_confidence_is_high():
    params, test = fit_synthetic(("conf",))
    best = max(pooled_auroc(test, lambda cues, c=c: cues[c]) for c in ("attention", "geometric"))
    for key in ("fused_rule_conf", "fused_lr"):
        assert pooled_auroc(test, lambda cues: fu.fuse(cues, key, params)) > best + 0.1, key
    # parallax is constant here, so the parallax gate is just a fixed blend: the conf gate does better
    assert pooled_auroc(test, lambda cues: fu.fuse(cues, "fused_rule_conf", params)) > \
        pooled_auroc(test, lambda cues: fu.fuse(cues, "fused_rule_parallax", params)) + 0.03


def test_rules_are_bounded_and_cdf_normalised():
    params, test = fit_synthetic(("translate", "still"), n_each=2)
    cues = test[0][0]
    for key in fu.available_keys(params):
        s = fu.fuse(cues, key, params)
        assert s.shape == cues["attention"].shape and s.dtype == np.float32
        assert np.nanmin(s) >= 0 and np.nanmax(s) <= 1
    n = fu.normalised(cues, params)
    assert 0.3 < float(np.mean(n["attention"])) < 0.7                     # CDF over the train pixels
    np.testing.assert_allclose(fu.fuse(cues, "fused_rule_max", params), np.maximum(n["attention"], n["geometric"]))


def test_degradation_feature_and_interactions():
    """Degraded static pixels look like motion to attention; the degradation input lets the regression undo it."""
    rng = np.random.default_rng(3)
    seqs = []
    for _ in range(16):
        cues, gt = synthetic_sequence(rng, "still")
        deg = (rng.random(gt.shape) < 0.3) & ~gt
        cues["attention"] = np.where(deg, 0.6 + 0.4 * rng.random(gt.shape), cues["attention"] * 1e3).astype(np.float32)
        cues["degradation"] = np.where(deg, 0.9, 0.1).astype(np.float32)
        seqs.append((cues, gt))
    bal, y = samples(seqs[:8])
    params = fu.fit_from_samples(bal, y, bal, "vggt4d")
    assert "degradation" in params["cues"]
    feats = params["lr"]["fused_lr_deg"]["features"]
    assert {"degradation", "attention*degradation", "geometric*degradation"} <= set(feats)
    assert "degradation" not in params["lr"]["fused_lr"]["features"]
    a_lr = pooled_auroc(seqs[8:], lambda c: fu.fuse(c, "fused_lr", params))
    a_deg = pooled_auroc(seqs[8:], lambda c: fu.fuse(c, "fused_lr_deg", params))
    assert a_deg > a_lr + 0.05


# ----------------------------------------------------------------------------- LR variants + LOSO (no caches)
def test_lr_variants_noseq_and_stronger_l2():
    rng = np.random.default_rng(1)
    bal, y = samples([synthetic_sequence(rng, r) for r in ("translate", "still") for _ in range(4)])
    p = fu.fit_from_samples(bal, y, bal, "vggt4d", lr_reg_C=0.05)
    lr, ns = p["lr"]["fused_lr"], p["lr"]["fused_lr_noseq"]
    assert "lps" in lr["features"] and "lps" not in ns["features"]
    assert {"lpf", "geometric*lpf", "attention*lpf"} <= set(ns["features"])            # per-frame terms stay
    assert set(p["lr"]["fused_lr_noseq_reg"]["features"]) == set(ns["features"])
    assert p["lr"]["fused_lr_reg"]["l2"] == pytest.approx(1 / 0.05) and lr["l2"] == fu.DEFAULT_L2
    assert p["lr_reg_C"] == 0.05
    assert np.linalg.norm(p["lr"]["fused_lr_reg"]["w"]) < 0.5 * np.linalg.norm(lr["w"])  # shrunk
    assert {"fused_lr_noseq", "fused_lr_reg", "fused_lr_noseq_reg"} <= set(fu.available_keys(p))
    cues = synthetic_sequence(rng, "still")[0]
    for k in fu.LR_VARIANTS:
        s = fu.fuse(cues, k, p)
        assert s.shape == cues["attention"].shape and 0 <= s.min() and s.max() <= 1
    with pytest.raises(ValueError, match="lr_reg_C"):
        fu.fit_from_samples(bal, y, bal, "vggt4d", lr_reg_C=0)


def overfit_scenes(seed=0, n=4000, S=4):
    """Three scenes, each in its own corner of (parallax, depth confidence), with the good cue chosen so that the
    regression can fit all three (geometric iff parallax OR conf is high) but every scene contradicts what the
    other two imply: s1 low / low -> attention, s2 high parallax -> geometric, s3 high conf -> geometric.
    Per-frame parallax jitters around the scene value. -> (sample, y, scene per sample)."""
    rng = np.random.default_rng(seed)
    spec = {"s1": ("attention", 0.002, 1.2), "s2": ("geometric", 0.2, 1.2), "s3": ("geometric", 0.002, 5.0)}
    parts, ys, sc = [], [], []
    for name, (good, par, conf) in spec.items():
        y = rng.random(n) < 0.2
        g, z = 0.6 * y + 0.4 * rng.random(n), rng.random(n)
        att, geo = (g, z) if good == "attention" else (z, g)
        pf = (par * np.exp(0.1 * rng.standard_normal(S)))[rng.integers(0, S, n)]
        parts.append({"attention": att.astype(np.float32), "geometric": geo.astype(np.float32),
                      "conf": (np.log(conf) + 0.1 * rng.standard_normal(n)).astype(np.float32),
                      "parallax_frame": pf.astype(np.float32),
                      "parallax_seq": np.full(n, np.median(pf), np.float32)})
        ys.append(y)
        sc += [name] * n
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate(ys), np.array(sc)


def test_loso_exposes_an_overfit_regression():
    smp, y, sc = overfit_scenes()
    res = fu.loso_from_samples(smp, y, smp, y, sc, sc, "vggt4d")
    summ = {s["key"]: s for s in res["summary"]}
    fused = [k for k, s in summ.items() if s["kind"] != "single"]
    assert res["scenes"] == ["s1", "s2", "s3"] and all(s["n_scenes"] == 3 for s in summ.values())
    # the over-parameterised regression is the best fit on train ...
    assert summ["fused_lr"]["train_ap"] > 0.95
    assert summ["fused_lr"]["train_ap"] > max(summ[k]["train_ap"] for k in fused) - 0.005   # (noseq ties)
    assert summ["fused_lr"]["train_ap"] > summ["fused_rule_mean"]["train_ap"] + 0.15
    # ... but the worst kind of choice once each scene is scored by a fit that never saw it
    assert summ["fused_lr"]["loso_ap"] < summ["fused_rule_mean"]["loso_ap"] - 0.3
    assert summ["fused_lr"]["gap_ap"] > 0.5
    # selection follows LOSO, not train
    sel = res["selected"]
    assert sel != "fused_lr" and sel == fu.select_key(res["summary"])
    assert summ[sel]["loso_ap"] == max(summ[k]["loso_ap"] for k in fused)
    # unfitted single cues: train == LOSO, never selected
    for c in ("attention", "geometric"):
        assert summ[c]["kind"] == "single" and summ[c]["train_ap"] == summ[c]["loso_ap"]
    assert all(r["fold_error"] == "" for r in res["rows"])


def test_loso_folds_never_see_the_held_scene(monkeypatch):
    smp, y, sc = overfit_scenes(n=600)
    seen, real = [], fu.fit_from_samples

    def spy(bal, yb, uni, *a, **kw):
        tag = lambda d: {round(float(v), 6) for v in np.unique(d["parallax_seq"])}      # noqa: E731 one per scene
        seen.append((tag(bal), tag(uni)))
        return real(bal, yb, uni, *a, **kw)

    monkeypatch.setattr(fu, "fit_from_samples", spy)
    fu.loso_from_samples(smp, y, smp, y, sc, sc, "vggt4d")
    per_scene = {s: round(float(smp["parallax_seq"][sc == s][0]), 6) for s in ("s1", "s2", "s3")}
    everything = set(per_scene.values())
    assert seen[0] == (everything, everything)                            # the "train" fit: all scenes
    assert [b for b, _ in seen[1:]] == [everything - {per_scene[s]} for s in ("s1", "s2", "s3")]
    assert all(b == u for b, u in seen[1:])                               # CDFs / conf gate too


def test_select_key_uses_loso_results_only():
    def row(k, ap, auc=0.8, n=3):
        return {"key": k, "kind": fu.key_kind(k), "loso_ap": ap, "loso_auroc": auc, "n_scenes": n,
                "train_ap": 1.0}
    summ = [row("geometric", 0.9), row("fused_lr", 0.6), row("fused_rule_mean", 0.7),
            row("fused_rule_conf", 0.7, 0.9), row("fused_lr_reg", 0.95, n=2), row("fused_rule_max", float("nan"))]
    assert fu.select_key(summ) == "fused_rule_conf"       # single excluded; full coverage only; AUROC tie-break
    assert fu.select_key([row("geometric", 0.9)]) is None
    import inspect
    assert list(inspect.signature(fu.select_key).parameters) == ["summary"]


# ----------------------------------------------------------------------------- parallax from predicted poses
def test_parallax_is_scale_free_and_zero_without_translation():
    S, H, W = 5, 8, 10
    K = np.tile(np.array([[10, 0, 5], [0, 10, 4], [0, 0, 1]], np.float64), (S, 1, 1))

    def cache(step, depth):
        R = np.eye(3)
        w2c = np.stack([np.hstack([R, -R @ np.array([[step * i], [0.0], [0.0]])]) for i in range(S)])
        return {"depth": np.full((S, H, W), depth, np.float32), "extrinsic": w2c, "intrinsic": K,
                "frame_indices": np.arange(S)}

    pf, ps = fu.parallax(cache(0.5, 5.0), k=2)
    pf10, ps10 = fu.parallax(cache(5.0, 50.0), k=2)                       # same scene, 10x the scale
    np.testing.assert_allclose(pf, pf10, rtol=1e-5)
    assert ps == pytest.approx(ps10) and ps > 0
    assert pf[2] == pytest.approx(0.5 * 1 / 5.0)                          # neighbours 1 and 3, both 1 step away
    pf0, ps0 = fu.parallax(cache(0.0, 5.0), k=2)
    assert ps0 == 0 and np.all(pf0 == 0)
    C = fu.camera_centres(cache(0.5, 5.0)["extrinsic"])
    np.testing.assert_allclose(C[:, 0], 0.5 * np.arange(S))


# ----------------------------------------------------------------------------- fake caches
def test_fit_is_train_partition_clean_only(tmp_path):
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3,))
    prep = ms.prepare_score(cfg, "vggt4d", "fused_lr")
    p = prep["fusion"]
    assert sorted(p["train_sequences"]) == sorted(TRAIN_SCENES)            # no heldout, no degraded cache
    assert p["cues"] == ["attention", "geometric", "conf", "parallax"]
    assert p["include_degraded"] is False and "degraded_sequences" not in p           # default off
    saved = json.load(open(fu.fusion_path(cfg["cache_root"], "vggt4d")))
    assert saved["lr"]["fused_lr"]["w"] == p["lr"]["fused_lr"]["w"]
    assert (tmp_path / "cache" / "results" / "fusion" / "vggt4d_coefficients.csv").exists()

    # wreck every heldout and degraded cache: refitting gives the same fusion
    root = tmp_path / "cache" / "vggt4d" / "sintel"
    for f in root.glob("*.npz"):
        name = f.stem
        if name.split("__")[0] in HELDOUT_SCENES or "__" in name:
            with np.load(f) as z:
                d = {k: z[k] for k in z.files}
            d["depth"] = np.full_like(d["depth"], 1.0)
            for k in [k for k in d if k.startswith("term_")]:
                d[k] = -d[k]
            np.savez_compressed(f, **d)
    again = fu.fit_fusion(cfg, "vggt4d")
    assert again["lr"]["fused_lr"]["w"] == p["lr"]["fused_lr"]["w"]
    assert again["gates"] == p["gates"] and again["cdf"] == p["cdf"]


def test_missing_cues_are_skipped_cleanly(tmp_path):
    # easi3r without its reference VGGT caches: attention only
    paths, cfg, _ = build_caches(tmp_path, models=("easi3r",))
    prep = ms.prepare_score(cfg, "easi3r", "fused_rule_max")
    assert prep["fusion"]["cues"] == ["attention"]
    assert set(fu.available_keys(prep["fusion"])) == {"fused_rule_max", "fused_rule_mean", "fused_rule_product",
                                                      "fused_lr", "fused_lr_reg"}
    assert "fused_lr_noseq" in prep["fusion"]["lr_notes"]                 # no parallax: no lps to leave out
    with pytest.raises(ValueError, match="geometric"):
        ms.prepare_score(cfg, "easi3r", "fused_rule_parallax")
    with pytest.raises(ValueError, match="degradation score"):
        ms.prepare_score(cfg, "easi3r", "fused_lr_deg")
    with np.load(tmp_path / "cache" / "easi3r" / "sintel" / "cave_2.npz") as z:
        s = ms.load_score(z, "fused_rule_max", prep)
        np.testing.assert_allclose(s, fu.apply_cdf(ms.load_score(z, "easi3r_global",
                                                                 prep["ctx"]["attention_scale"]),
                                                   prep["fusion"]["cdf"]["attention"]))


def test_vggt_has_no_attention_and_easi3r_uses_the_reference_geometry(tmp_path):
    paths, cfg, _ = build_caches(tmp_path, models=("vggt", "easi3r"))
    pv = ms.prepare_score(cfg, "vggt", "fused_lr")["fusion"]
    assert pv["cues"] == ["geometric", "conf", "parallax"]
    with pytest.raises(ValueError, match="attention"):
        ms.prepare_score(cfg, "vggt", "fused_rule_parallax")
    pe = ms.prepare_score(cfg, "easi3r", "fused_rule_parallax")
    assert pe["fusion"]["cues"] == ["attention", "geometric", "conf", "parallax"]
    assert pe["fusion"]["settings"]["geometry"] == "vggt"
    (tmp_path / "cache" / "vggt" / "sintel" / "cave_2.npz").unlink()
    with np.load(tmp_path / "cache" / "easi3r" / "sintel" / "cave_2.npz") as z:
        with pytest.raises(KeyError, match="reference geometry cache"):
            ms.load_score(z, "fused_rule_parallax", pe)


def write_degscore(cfg, scenes):
    """A fitted degscore model (one cue) + cue files, in Isha's formats (degscore/scorer.py, degscore/data.py)."""
    from degscore.data import CUES_VERSION, cue_path
    from degscore.scorer import DegradationScorer, save_model
    rng = np.random.default_rng(0)
    x, y = rng.random(200), rng.random(200) > 0.5
    sc = DegradationScorer.fit({"blur": x + y}, y, "logreg", ["blur"])
    save_model(cfg["cache_root"], {"full": sc}, 15, {"test": True})
    for name, shape in scenes.items():
        p = cue_path(cfg["cache_root"], "sintel", name)
        import os
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, cue_blur=rng.random(shape).astype(np.float16), window=15, cues_version=CUES_VERSION,
                            frame_names=np.array([]), source_cache="")


def test_degradation_score_from_degscore_files(tmp_path):
    from tests.fusion_fixture import N_FRAMES
    from tests.mask_cache_fixture import HW
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3,))
    shape = (N_FRAMES, *HW)
    write_degscore(cfg, {s: shape for s in TRAIN_SCENES})
    prep = ms.prepare_score(cfg, "vggt4d", "fused_lr_deg")
    assert "degradation" in prep["fusion"]["cues"]
    assert "attention*degradation" in prep["fusion"]["lr"]["fused_lr_deg"]["features"]
    with np.load(tmp_path / "cache" / "vggt4d" / "sintel" / "alley_2.npz") as z:
        s = ms.load_score(z, "fused_lr_deg", prep)
        assert s.shape == shape and np.isfinite(s).all()
    with np.load(tmp_path / "cache" / "vggt4d" / "sintel" / f"cave_2__{JPEG3}.npz") as z:
        with pytest.raises(KeyError, match="degradation"):              # no cue file for this sequence yet
            ms.load_score(z, "fused_lr_deg", prep)
        ms.load_score(z, "fused_lr", ms.prepare_score(cfg, "vggt4d", "fused_lr"))   # fused_lr does not need it


HAZE3 = "dynamic__haze_3"                     # configs/splits.yaml: haze is the unseen synthetic type


def test_include_degraded_uses_train_seen_conditions_only(tmp_path, monkeypatch):
    from tests.fusion_fixture import N_FRAMES
    from tests.mask_cache_fixture import HW
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3, HAZE3))
    root = tmp_path / "cache" / "vggt4d" / "sintel"
    shape = (N_FRAMES, *HW)
    write_degscore(cfg, {**{s: shape for s in TRAIN_SCENES},
                         **{f"{s}__{c}": shape for s in {**TRAIN_SCENES, **HELDOUT_SCENES} for c in (JPEG3, HAZE3)}})
    forbidden = [root / f"{s}__{c}.npz" for s in HELDOUT_SCENES for c in (JPEG3, HAZE3)] + \
        [root / f"{s}__{HAZE3}.npz" for s in TRAIN_SCENES]
    for f in forbidden:                                   # unreadable: opening one would fail the fit
        f.write_bytes(b"not an npz")
    opened, real_load = [], np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (opened.append(str(f)), real_load(f, *a, **k))[1])

    p = fu.main(["--paths", paths, "--model", "vggt4d", "--include_degraded"]) or \
        json.load(open(fu.fusion_path(cfg["cache_root"], "vggt4d")))
    assert str(root / f"alley_2__{JPEG3}.npz") in opened                 # the spy sees the files the fit reads
    assert not {str(f) for f in forbidden} & set(opened)
    assert p["include_degraded"] is True
    assert p["degraded_conditions"] == [JPEG3]
    assert sorted(p["degraded_sequences"]) == sorted(f"{s}__{JPEG3}" for s in TRAIN_SCENES)
    assert sorted(p["train_sequences"]) == sorted(TRAIN_SCENES)           # the clean part is unchanged
    ex = p["degraded_excluded"]
    assert {n for n, r in ex.items() if r == "heldout scene"} == {f"{s}__{c}" for s in HELDOUT_SCENES
                                                                 for c in (JPEG3, HAZE3)}
    assert {n for n, r in ex.items() if r.startswith("unseen type")} == {f"{s}__{HAZE3}" for s in TRAIN_SCENES}
    assert p["n_degraded_lr_pixels"] > 0
    assert "fused_lr_deg" in p["lr"]
    assert p["lr"]["fused_lr"]["n_pixels"] == p["lr"]["fused_lr_deg"]["n_pixels"]

    # LOSO of this fit: each fold also drops the held scene's degraded sequences from the regressions
    extras, real_fit = [], fu.fit_from_samples
    monkeypatch.setattr(fu, "fit_from_samples", lambda *a, **k: (extras.append(len(k["lr_extra"][1])),
                                                                  real_fit(*a, **k))[1])
    opened.clear()
    doc = fu.loso_fusion(cfg, "vggt4d")
    assert not {str(f) for f in forbidden} & set(opened)
    assert doc["include_degraded"] and doc["full_fit_matches_saved"] and "fused_lr_deg" in doc["keys"]
    full, folds = extras[0], extras[1:]
    assert full == p["n_degraded_lr_pixels"] and len(folds) == len(TRAIN_SCENES)
    assert all(0 < f < full for f in folds) and sum(full - f for f in folds) == full
    monkeypatch.setattr(fu, "fit_from_samples", real_fit)

    clean = fu.fit_fusion(cfg, "vggt4d")                   # default off: fewer regression pixels, same rules
    assert clean["lr"]["fused_lr"]["n_pixels"] + p["n_degraded_lr_pixels"] == p["lr"]["fused_lr"]["n_pixels"]
    assert clean["gates"] == p["gates"] and clean["cdf"] == p["cdf"]


def test_stale_fit_is_an_error(tmp_path):
    paths, cfg, _ = build_caches(tmp_path)
    ms.prepare_score(cfg, "vggt4d", "fused_lr")
    p = tmp_path / "cache" / "results" / "score_scales.json"
    d = json.load(open(p))
    d["vggt4d"]["geometric"]["sigma"] *= 2
    json.dump(d, open(p, "w"))
    with pytest.raises(ValueError, match="--recompute"):
        ms.prepare_score(cfg, "vggt4d", "fused_lr")
    assert ms.prepare_score(cfg, "vggt4d", "fused_lr", recompute=True)["fusion"]["settings"]["geometric"]["sigma"] \
        == d["vggt4d"]["geometric"]["sigma"]


def test_readers_tune_and_degraded_condition(tmp_path, monkeypatch):
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3,))
    res = tmp_path / "cache" / "results"
    key = "fused_rule_parallax"
    with pytest.raises(SystemExit, match="clean evaluation first"):     # never fitted on degraded caches
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3, "--score_key", key,
                            "--dyn_thresh", "0.5"])
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", key, "--dyn_thresh", "0.5"])
    rows = [r for r in read_rows(res / f"masks_sintel_vggt4d__{key}.csv") if r["level"] == "sequence"]
    assert len(rows) == 6 and all(float(r["auroc"]) > 0.95 for r in rows)
    tm.main(["--paths", paths, "--model", "vggt4d", "--score_key", key, "--static_datasets", "none",
             "--rule", "max_iou"])
    thr = json.load(open(res / "thresholds.json"))["vggt4d"][key]
    assert 0 < thr < 1
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3, "--score_key", key])
    deg = [r for r in read_rows(res / JPEG3 / f"masks_sintel_vggt4d__{key}__t{thr:g}.csv") if r["level"] == "sequence"]
    assert len(deg) == 6 and {r["threshold_source"] for r in deg} == {"thresholds.json"}
    assert all(float(r["auroc"]) > 0.95 for r in deg)

    calls = []
    monkeypatch.setattr(mf, "draw_scene", lambda *a: calls.append(a))
    mf.main(["--paths", paths, "--scenes", "cave_2", "--models", "vggt4d", "--score_key", f"vggt4d={key}"])
    (e,) = calls[0][5]
    assert e["key"] == key and e["thresh"] == thr and 0 <= e["score"].min() and e["score"].max() <= 1


def test_fusion_compare_oracle(tmp_path):
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3,))
    fc.main(["--paths", paths, "--model", "vggt4d"])
    res = tmp_path / "cache" / "results"
    rows = read_rows(res / "fusion_compare_sintel_vggt4d.csv")
    assert len(rows) == 6
    picks = {r["scene"]: r["oracle_pick"] for r in rows}
    regimes = {**TRAIN_SCENES, **HELDOUT_SCENES}
    assert all(picks[s] == ("geometric" if regimes[s] == "translate" else "attention") for s in regimes)
    for r in rows:
        assert float(r["oracle_ap"]) == max(float(r["ap_attention"]), float(r["ap_geometric"]))
        assert (float(r["parallax_seq"]) > 0.01) == (regimes[r["scene"]] == "translate")
    summ = {r["partition"]: r for r in read_rows(res / "fusion_compare_sintel_vggt4d_summary.csv")}
    held = summ["heldout"]
    assert float(held["ap_fused_rule_parallax"]) > float(held["best_single_ap"]) + 0.2
    assert float(held["gap_closed_ap_fused_rule_parallax"]) > 0.8
    fc.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3])     # clean fit, lite degraded caches
    assert len(read_rows(res / JPEG3 / "fusion_compare_sintel_vggt4d.csv")) == 6


def test_loso_on_fake_caches_never_reads_heldout(tmp_path, monkeypatch):
    paths, cfg, _ = build_caches(tmp_path, degraded=(JPEG3,))
    prep = fu.get_fusion(cfg, "vggt4d", "fused_lr")
    sampled, real_collect = [], fu.collect          # every cache whose cues / GT enter a sample goes through collect
    monkeypatch.setattr(fu, "collect", lambda cfg_, files, *a, **kw: (sampled.extend(map(str, files)),
                                                                      real_collect(cfg_, files, *a, **kw))[1])
    doc = fu.loso_fusion(cfg, "vggt4d", prep=prep)
    monkeypatch.undo()
    assert doc["train_scenes"] == sorted(TRAIN_SCENES) and doc["full_fit_matches_saved"]
    assert sorted(f.rsplit("/", 1)[1][:-4] for f in sampled) == sorted(TRAIN_SCENES)      # no heldout, no degraded
    assert set(doc["keys"]) == set(fu.available_keys(prep["fusion"])) >= set(fu.LR_VARIANTS)
    assert doc["selected"] in doc["keys"] and doc["selected"] == fu.select_key(doc["summary"])
    res = tmp_path / "cache" / "results" / "fusion"
    loso = read_rows(res / "vggt4d_loso.csv")
    assert sum(r["selected"] == "True" for r in loso) == 1
    assert len(read_rows(res / "vggt4d_loso_scenes.csv")) == len(TRAIN_SCENES)
    assert fu.loso_fusion(cfg, "vggt4d", prep=prep)["created"] == doc["created"]          # cached for this fit
    fu.fit_fusion(cfg, "vggt4d")                                                          # new fit -> recomputed
    assert fu.loso_fusion(cfg, "vggt4d")["fit_created"] == fu.load_fusion(cfg["cache_root"], "vggt4d")["created"]


def test_fusion_compare_prints_loso_selection_before_heldout(tmp_path, capsys):
    paths, cfg, _ = build_caches(tmp_path)
    fc.main(["--paths", paths, "--model", "vggt4d"])
    out = capsys.readouterr().out
    assert "LOSO over 4 train-partition scenes" in out
    i_sel, i_held = out.index("selected:"), out.index("NOT used for selection")
    assert i_sel < i_held
    rows = read_rows(tmp_path / "cache" / "results" / "fusion_compare_sintel_vggt4d_loso.csv")
    keys = [r["key"] for r in rows]
    assert {"attention", "geometric", "fused_lr", "fused_lr_noseq", "fused_lr_reg", "fused_rule_mean"} <= set(keys)
    (sel,) = [r for r in rows if r["selected"] == "True"]
    assert sel["kind"] != "single" and float(sel["loso_ap"]) == max(float(r["loso_ap"]) for r in rows
                                                                      if r["kind"] != "single")
    assert all(int(r["n_heldout"]) == len(HELDOUT_SCENES) for r in rows)
    fc.main(["--paths", paths, "--model", "vggt4d", "--no_loso"])
    assert "LOSO" not in capsys.readouterr().out


def test_degradation_motion_mask_scores():
    scores, suffix = dm.parse_mask_scores(["vggt4d=fused_rule_parallax"])
    assert scores == {"vggt4d": "fused_rule_parallax", "easi3r": "easi3r_global"}
    assert suffix == "__vggt4d-fused_rule_parallax"
    assert dm.parse_mask_scores(None) == (dm.MASK_SCORES, "")
    with pytest.raises(SystemExit):
        dm.parse_mask_scores(["vggt4d"])
