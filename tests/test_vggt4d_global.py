"""
vggt4d_global (eval/mask_scores.py): VGGT4D's five raw terms scaled by one fixed train-only percentile scale,
clipped to [0, 1], then combined as VGGT4D does; and the deprecated vggt4d_unnorm it replaces. Synthetic
terms in the ranges seen on the real VGGT4D v2 caches (term_mean1 14-26, term_mean2 10-19, term_var1 0.5-3,
term_mean3 0.7-11, term_var3 0.7-5), in fake caches in Isha's v2 format and their lite degraded copies.

Usage:
    python -m pytest tests/test_vggt4d_global.py -q
"""
import csv
import json

import numpy as np
import pytest

from data.degraded import sequence_name
from eval import mask_scores as ms
from eval import run_mask_eval
from eval.mask import auroc
from run.lite_cache import is_lite, lite_fields
from scripts import mask_figures as mf
from scripts import tune_mask_threshold as tm
from tests.mask_cache_fixture import HW, easi3r_cache, sintel_scene, to_tokens, vggt4d_cache, write_paths

# configs/splits.yaml: alley_2 / bamboo_1 train, cave_2 heldout
OBSERVED = {"mean1": (14, 26), "mean2": (10, 19), "var1": (0.5, 3), "mean3": (0.7, 11), "var3": (0.7, 5)}
JPEG3 = "dynamic__jpeg_3"


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def real_range_terms(score_tok, mean3_regime="high", seed=0):
    """Raw VGGT4D terms (S,h,w) in the OBSERVED ranges whose VGGT4D reading is "dynamic where score_tok is
    high" (low mean1 / var1 / mean3, high mean2 / var3), with noise. mean3_regime "low" keeps term_mean3 just
    below 1 (0.7-1) for the whole scene, as in the real scenes at the low end of its range; "high": 3-11."""
    s = np.asarray(score_tok, np.float32)
    rng = np.random.default_rng(seed)

    def noise(a):
        return a * (rng.random(s.shape, dtype=np.float32) - 0.5) * 2

    t = {"mean1": 25.5 - 10 * s + noise(0.5), "var1": 2.6 - 2 * s + noise(0.2), "mean2": 10.5 + 8 * s + noise(0.5),
         "var3": 0.8 + 4 * s + noise(0.1)}
    t["mean3"] = (0.95 - 0.22 * s + noise(0.02)) if mean3_regime == "low" else (10.5 - 7 * s + noise(0.4))
    return {n: np.clip(v, *OBSERVED[n]).astype(np.float32) for n, v in t.items()}


def build(tmp_path, scenes=(("alley_2", "low"), ("bamboo_1", "high"), ("cave_2", "low"))):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "sintel"
    for i, (scene, regime) in enumerate(scenes):
        names, gt, _ = sintel_scene(cfg, scene)
        tok = to_tokens(gt)
        vggt4d_cache(out / f"{scene}.npz", names, scene, tok, terms=real_range_terms(tok, regime, seed=i))
    return paths, cfg, out


def lite_copy(src, dst, condition, term_fn=None):
    """A lite degraded VGGT4D cache made from a clean v2 cache the way run/cache_vggt4d_degraded.py does
    (run.lite_cache.lite_fields on the prediction, GT / frame fields added back); term_fn edits the terms."""
    meta_keys = ("frame_names", "frame_indices", "scene", "dataset", "split", "gt_c2w", "gt_K", "gt_wh",
                 "runtime_s", "cache_version")
    with np.load(src) as z:
        full = {k: z[k] for k in z.files}
    meta = {k: full.pop(k) for k in meta_keys}
    full.pop("condition")
    if term_fn is not None:
        full.update({f"term_{n}": v for n, v in term_fn({n: full[f"term_{n}"] for n in ms.VGGT4D_TERM_NAMES}).items()})
    np.savez_compressed(dst, **lite_fields("vggt4d", full), **meta, condition=condition)


# ----------------------------------------------------------------------------- the score itself
def test_fixture_terms_are_in_the_observed_ranges(tmp_path):
    _, _, out = build(tmp_path)
    for f in out.glob("*.npz"):
        with np.load(f) as z:
            for n, (lo, hi) in OBSERVED.items():
                assert lo <= z[f"term_{n}"].min() and z[f"term_{n}"].max() <= hi, (f.name, n)


def test_vggt4d_unnorm_sign_flip_and_vggt4d_global_ranking(tmp_path):
    """Raw terms far outside [0, 1]: (1 - mean1) < 0 always, (1 - var1) changes sign at var1 = 1. In a scene
    whose term_mean3 is just below 1, the static pixels (var1 > 1) get a POSITIVE raw product and the moving
    ones (var1 < 1) a NEGATIVE one, so vggt4d_unnorm ranks every static pixel above every moving pixel.
    vggt4d_global (terms on the train scale, in [0, 1]) ranks the moving pixels on top."""
    paths, cfg, out = build(tmp_path)
    scale = ms.prepare_score(cfg, "vggt4d", "vggt4d_global")
    for scene in ("alley_2", "cave_2"):                                         # train and heldout
        _, gt, valid = sintel_scene(cfg, scene)
        with np.load(out / f"{scene}.npz") as z:
            unnorm = ms.load_score(z, "vggt4d_unnorm")
            glob = ms.load_score(z, "vggt4d_global", scale)
            tok = ms.vggt4d_product(ms.vggt4d_terms(z))
            moving_tok = np.asarray(z["dyn_score_token"], np.float32)
        assert (tok[moving_tok == 1] < 0).all() and (tok[moving_tok == 0] > 0).all()     # the sign flip
        y = gt[valid]
        assert auroc(unnorm[valid], y) < 0.1                                    # inverted
        assert auroc(glob[valid], y) > 0.95
        assert glob.min() >= 0 and glob.max() <= 1 and glob.dtype == np.float32
        assert np.median(glob[gt & valid]) > np.median(glob[~gt & valid])
        assert np.median(unnorm[gt & valid]) < 0 < np.median(unnorm[~gt & valid])


def test_vggt4d_unnorm_direction_flips_with_mean3_but_vggt4d_global_does_not():
    """var1 is LOW on moving pixels in VGGT4D, so raising it should never make a pixel look more dynamic.
    With raw terms, (1 - var1) crosses 0 at var1 = 1 (the product changes sign), and whether raising var1
    raises or lowers vggt4d_unnorm depends on the sign of (1 - mean3), i.e. on whether term_mean3 is below
    or above 1 (both inside its observed 0.7-11 range). vggt4d_global falls with var1 at any mean3."""

    class Z(dict):
        files = property(lambda self: list(self))

    var1 = np.linspace(0.5, 3.0, 26, dtype=np.float32)[None, None]               # (1,1,26)
    scale = {n: list(map(float, OBSERVED[n])) for n in ms.VGGT4D_TERM_NAMES}
    slopes = {}
    for mean3 in (0.9, 5.0):
        t = {"mean1": np.full_like(var1, 20), "var1": var1, "mean2": np.full_like(var1, 15),
             "mean3": np.full_like(var1, mean3), "var3": np.full_like(var1, 3)}
        raw = ms.vggt4d_product(t).ravel()
        assert raw.min() < 0 < raw.max()                                         # sign flips along var1
        slopes[mean3] = np.sign(np.diff(raw))
        z = Z({f"term_{n}": v for n, v in t.items()}, dynamic_score=np.zeros((1, 1, 26), np.float32))
        g = ms.vggt4d_global(z, scale).ravel()
        assert (np.diff(g) <= 0).all() and g[0] > g[-1] == 0                     # var1 at the top of its scale
        assert 0 <= g.min() and g.max() <= 1
    assert (slopes[0.9] > 0).all() and (slopes[5.0] < 0).all()                   # unnorm: wrong way at mean3 0.9


def test_formula_fixed_scale_and_no_per_frame_minmax(tmp_path):
    paths, cfg, out = build(tmp_path)
    scale = ms.prepare_score(cfg, "vggt4d", "vggt4d_global")
    with np.load(out / "bamboo_1.npz") as z:
        got = ms.load_score(z, "vggt4d_global", scale)
        terms = ms.vggt4d_terms(z)
    scaled = {n: np.clip((v - scale[n][0]) / (scale[n][1] - scale[n][0]), 0, 1) for n, v in terms.items()}
    want = ms.upsample_bilinear((1 - scaled["mean1"]) * (1 - scaled["var1"]) * scaled["mean2"]
                                * (1 - scaled["mean3"]) * scaled["var3"], HW)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    assert got.shape == (5, *HW)

    # no per-frame min-max: a frame whose terms are all one mid value stays one mid value (min-max would
    # make it 0), and changing one frame's terms leaves the other frames' scores unchanged
    mid = {n: (scale[n][0] + scale[n][1]) / 2 for n in ms.VGGT4D_TERM_NAMES}
    edited = {f"term_{n}": v.copy() for n, v in terms.items()}
    for n in ms.VGGT4D_TERM_NAMES:
        edited[f"term_{n}"][0] = mid[n]
    edited["dynamic_score"] = np.zeros((5, *HW), np.float16)
    p = tmp_path / "edited.npz"
    np.savez(p, **edited)
    with np.load(p) as z:
        g2 = ms.load_score(z, "vggt4d_global", scale)
    assert np.allclose(g2[0], 0.5 ** 5, atol=1e-6)                               # every factor 0.5
    np.testing.assert_allclose(g2[1:], got[1:], rtol=1e-6)


# ----------------------------------------------------------------------------- the scale file
def test_scale_fit_on_train_scenes_saved_under_vggt4d_beside_easi3r(tmp_path):
    paths, cfg, out = build(tmp_path)
    names, gt, _ = sintel_scene(cfg, "cave_2")                                   # heldout: huge terms ...
    tok = to_tokens(gt)
    vggt4d_cache(out / "cave_2.npz", names, "cave_2", tok,
                 terms={n: v * 50 for n, v in real_range_terms(tok).items()})
    names, gt, _ = sintel_scene(cfg, "alley_1")                                  # ... and an unseen type
    vggt4d_cache(out / "alley_1.npz", names, "alley_1", to_tokens(gt), condition="dynamic__haze_3",
                 terms={n: v * 80 for n, v in real_range_terms(to_tokens(gt)).items()})
    for scene in ("alley_2", "bamboo_1"):                                        # an easi3r_global entry first
        n_, g_, _ = sintel_scene(cfg, scene)
        easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{scene}.npz", n_, scene, g_.astype(np.float32))
    ms.prepare_score(cfg, "easi3r", "easi3r_global")
    sp = tmp_path / "cache" / "results" / "score_scales.json"
    easi3r_entry = json.load(open(sp))["easi3r"]

    scale = ms.prepare_score(cfg, "vggt4d", "vggt4d_global")
    saved = json.load(open(sp))
    assert saved["easi3r"] == easi3r_entry                                       # not disturbed
    entry = saved["vggt4d"]["vggt4d_global"]
    assert set(saved["vggt4d"]) == {"vggt4d_global"}
    assert sorted(entry["sequences"]) == ["alley_2", "bamboo_1"] and entry["percentiles"] == [1.0, 99.0]
    assert entry["scale"] == scale and set(scale) == set(ms.VGGT4D_TERM_NAMES)
    allv = {n: np.concatenate([np.load(out / f"{s}.npz")[f"term_{n}"].ravel() for s in ("alley_2", "bamboo_1")])
            for n in ms.VGGT4D_TERM_NAMES}
    for n in ms.VGGT4D_TERM_NAMES:                                               # every token sampled here
        assert scale[n] == pytest.approx([np.percentile(allv[n], 1), np.percentile(allv[n], 99)], rel=1e-6)
        assert OBSERVED[n][0] <= scale[n][0] < scale[n][1] <= OBSERVED[n][1]     # cave_2 / alley_1 ignored

    # reused, not refitted; other percentiles are an error unless --recompute_scale
    with np.load(out / "alley_2.npz") as z:
        np.savez_compressed(out / "alley_2.npz", **{k: (z[k] * 0.01 if k.startswith("term_") else z[k])
                                                     for k in z.files})
    assert ms.prepare_score(cfg, "vggt4d", "vggt4d_global") == scale
    with pytest.raises(ValueError, match="percentiles"):
        ms.prepare_score(cfg, "vggt4d", "vggt4d_global", percentiles=(0, 100))
    assert ms.prepare_score(cfg, "vggt4d", "vggt4d_global", percentiles=None) == scale     # mask_figures
    plain = ms.prepare_score(cfg, "vggt4d", "vggt4d_global", percentiles=(0, 100), recompute=True)
    assert plain["mean1"][0] < scale["mean1"][0]
    saved = json.load(open(sp))
    assert saved["easi3r"] == easi3r_entry and saved["vggt4d"]["vggt4d_global"]["percentiles"] == [0.0, 100.0]


def test_mask_scores_cli_defaults_to_vggt4d_model(tmp_path, capsys):
    paths, cfg, _ = build(tmp_path)
    ms.main(["--paths", paths, "--score_key", "vggt4d_global"])
    assert "vggt4d_global: fitted" in capsys.readouterr().out
    assert "vggt4d_global" in ms.read_scales(cfg["cache_root"])["vggt4d"]
    assert ms.needs_scale("vggt4d_global") and ms.needs_scale("easi3r_global")
    assert not ms.needs_scale("vggt4d_unnorm") and not ms.needs_scale("dynamic_score")


# ----------------------------------------------------------------------------- the eval scripts
def test_run_mask_eval_vggt4d_global_and_mismatch(tmp_path):
    paths, cfg, _ = build(tmp_path)
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--dyn_thresh", "0.05"])
    res = tmp_path / "cache" / "results"
    seq = {r["scene"]: r for r in read_rows(res / "masks_sintel_vggt4d__vggt4d_global__t0.05.csv")
           if r["level"] == "sequence"}
    assert set(seq) == {"alley_2", "bamboo_1", "cave_2"}
    assert all(float(r["auroc"]) > 0.95 for r in seq.values())
    assert {r["partition"] for r in seq.values()} == {"train", "heldout"}
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_unnorm", "--dyn_thresh", "0"])
    old = {r["scene"]: r for r in read_rows(res / "masks_sintel_vggt4d__vggt4d_unnorm__t0.csv")
           if r["level"] == "sequence"}
    assert float(old["alley_2"]["auroc"]) < 0.1 and float(old["cave_2"]["auroc"]) < 0.1    # still runs
    with pytest.raises(ValueError, match="recompute_scale"):
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global",
                            "--scale_percentiles", "5", "95"])
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global",
                        "--scale_percentiles", "5", "95", "--recompute_scale"])
    assert ms.read_scales(cfg["cache_root"])["vggt4d"]["vggt4d_global"]["percentiles"] == [5.0, 95.0]


def test_tune_and_degraded_evals_on_lite_caches(tmp_path):
    paths, cfg, out = build(tmp_path)
    res = tmp_path / "cache" / "results"
    for scene in ("alley_2", "bamboo_1", "cave_2"):                              # lite degraded copies
        lite_copy(out / f"{scene}.npz", out / f"{sequence_name(scene, JPEG3)}.npz", JPEG3,
                  term_fn=lambda t: {**t, "var1": np.clip(t["var1"] + 0.3, 0.5, 3)})
    with np.load(out / f"alley_2__{JPEG3}.npz") as z:
        assert is_lite(z) and "layer_qq_mean" not in z.files and "term_var3" in z.files

    with pytest.raises(SystemExit, match="clean evaluation first"):            # never fitted on degraded caches
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3,
                            "--score_key", "vggt4d_global", "--dyn_thresh", "0.05"])
    with pytest.raises(RuntimeError):                                            # no clean threshold / scale yet
        tm.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--condition", JPEG3])

    tm.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--static_datasets", "none",
             "--rule", "max_iou"])
    thr = json.load(open(res / "thresholds.json"))["vggt4d"]["vggt4d_global"]
    assert 0 < thr < 1
    entry = ms.read_scales(cfg["cache_root"])["vggt4d"]["vggt4d_global"]
    assert sorted(entry["sequences"]) == ["alley_2", "bamboo_1"]
    tuned = {r["scene"]: r for r in read_rows(res / "masks_sintel_vggt4d__vggt4d_global__tuned.csv")
             if r["level"] == "sequence"}
    assert float(tuned["cave_2"]["iou"]) > 0.8                                   # heldout, at the train threshold

    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3, "--score_key", "vggt4d_global"])
    rows = [r for r in read_rows(res / JPEG3 / f"masks_sintel_vggt4d__vggt4d_global__t{thr:g}.csv")
            if r["level"] == "sequence"]
    assert len(rows) == 3 and {r["condition"] for r in rows} == {JPEG3}
    assert {r["threshold_source"] for r in rows} == {"thresholds.json"}
    assert all(float(r["auroc"]) > 0.9 for r in rows)
    tm.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--condition", JPEG3])
    deg = read_rows(res / JPEG3 / "masks_sintel_vggt4d__vggt4d_global__tuned.csv")
    assert {float(r["dyn_thresh"]) for r in deg} == {thr}
    assert ms.read_scales(cfg["cache_root"])["vggt4d"]["vggt4d_global"] == entry          # not refitted
    with pytest.raises(SystemExit, match="clean caches"):
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", JPEG3,
                            "--score_key", "vggt4d_global", "--recompute_scale"])


def test_mask_figures_vggt4d_global(tmp_path, monkeypatch):
    paths, cfg, _ = build(tmp_path)
    calls = []
    monkeypatch.setattr(mf, "draw_scene", lambda *a: calls.append(a))
    args = ["--paths", paths, "--scenes", "cave_2", "--models", "vggt4d", "--score_key", "vggt4d=vggt4d_global"]
    mf.main(args)
    assert not calls                                                             # no scale yet: skipped
    ms.prepare_score(cfg, "vggt4d", "vggt4d_global")
    tm.write_json_merged(str(tmp_path / "cache" / "results" / "thresholds.json"), "vggt4d", "vggt4d_global", 0.07)
    mf.main(args)
    (e,) = calls[0][5]
    assert e["key"] == "vggt4d_global" and e["thresh"] == 0.07 and not e["binary"]
    assert 0 <= e["score"].min() and e["score"].max() <= 1
