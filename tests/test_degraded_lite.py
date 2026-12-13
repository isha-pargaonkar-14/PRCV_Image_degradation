"""
Lite caches of the degraded Sintel / TUM conditions (run/lite_cache.py) in the three caching scripts, the
readers that use them (run_dynamic_eval, mask_figures), run_mask_eval --condition's automatic clean threshold,
scripts/make_degraded.py's frame cleanup (--delete_frames_for / --cleanup / --regenerate) and its lite estimate.
Fake data and fake models only (no GPU).

Usage:
    python -m pytest tests/test_degraded_lite.py -q
"""
import json
import os
import sys
import types

import numpy as np
import pytest
import yaml
from PIL import Image

from data import degraded as dg
from run import cache_vggt_dynamic as cvd
from run import lite_cache as lc
from scripts import make_degraded as md
from tests.test_degraded_dynamic import HAZE3, fake_vggt, fake_vggt4d_pred, read_csv, run_md, setup  # noqa: F401

SEQS = (("sintel", "alley_2"), ("sintel", "cave_2"), ("tum", "fr3_walking_xyz"))


# ----------------------------------------------------------------------------- run/lite_cache.py
def test_lite_fields_and_switch():
    pred = fake_vggt4d_pred(3)
    pred["depth_conf"][0, 0, 0] = 1e6                                  # above float16's max
    with pytest.warns(UserWarning, match="clipped"):
        z = lc.lite_fields("vggt4d", pred)
    assert z["lite"] is True and z["depth"].dtype == np.float16 and z["depth_conf"].dtype == np.float16
    assert z["depth_conf"][0, 0, 0] == np.float16(lc.FP16_MAX)
    kept = {"extrinsic", "extrinsic_stage1", "intrinsic", "depth", "depth_conf", "dynamic_score",
            "dyn_score_token", "dyn_threshold", "dyn_mask_stage1", "dyn_mask_refined", "images"}
    terms = {f"term_{n}" for n in ("mean1", "var1", "mean2", "mean3", "var3")}
    assert set(z) - {"lite", "lite_dropped"} == kept | terms
    assert set(z["lite_dropped"]) == set(pred) - kept - terms
    assert {"world_points", "world_points_conf", "cam2world", "dyn_map_raw", "layer_qq_mean"} <= set(z["lite_dropped"])
    pred["depth_conf"][0, 0, 0] = 1.0
    v = lc.lite_fields("vggt", pred)
    assert set(v) == {"extrinsic", "intrinsic", "depth", "depth_conf", "lite", "lite_dropped"}
    assert lc.is_lite(v) and not lc.is_lite(pred)
    with pytest.raises(ValueError):
        lc.lite_fields("dust3r", pred)

    ns = lambda **kw: types.SimpleNamespace(**{"condition": None, "lite": None, **kw})
    assert lc.use_lite(ns(condition=HAZE3)) and not lc.use_lite(ns()) and not lc.use_lite(ns(condition="dynamic"))
    assert not lc.use_lite(ns(condition=HAZE3, lite=False))
    with pytest.raises(SystemExit, match="degraded conditions only"):
        lc.use_lite(ns(lite=True))
    p = lc.add_lite_args(__import__("argparse").ArgumentParser())
    assert p.parse_args([]).lite is None and p.parse_args(["--no_lite"]).lite is False
    with pytest.raises(SystemExit):
        p.parse_args(["--lite", "--no_lite"])


# ----------------------------------------------------------------------------- caching scripts
def test_vggt_lite_by_default_for_conditions(setup, monkeypatch):
    paths, cfg = setup
    calls = []
    fake_vggt(monkeypatch, calls)
    run_md(paths, "--conditions", HAZE3, "dynamic__jpeg_1")
    cvd.main(["--paths", paths, "--condition", HAZE3])
    z = np.load(os.path.join(cfg["cache_root"], "vggt", "sintel", f"alley_2__{HAZE3}.npz"))
    assert bool(z["lite"]) and z["depth"].dtype == np.float16 and z["depth_conf"].dtype == np.float16
    assert {"world_points", "world_points_conf", "images"}.isdisjoint(z.files)
    assert set(z["lite_dropped"]) == {"world_points", "world_points_conf", "images"}
    assert {"extrinsic", "intrinsic", "gt_c2w", "frame_names", "frame_indices", "degrade_params"} <= set(z.files)
    assert str(z["condition"]) == HAZE3
    cvd.main(["--paths", paths, "--condition", "dynamic__jpeg_1", "--no_lite"])
    z = np.load(os.path.join(cfg["cache_root"], "vggt", "sintel", "alley_2__dynamic__jpeg_1.npz"))
    assert "lite" not in z.files and "images" in z.files and z["depth"].dtype == np.float32
    with pytest.raises(SystemExit, match="degraded conditions only"):            # clean caches stay full
        cvd.main(["--paths", paths, "--lite"])


def test_vggt4d_lite_and_currentness(setup, monkeypatch):
    from run import cache_vggt4d as v4
    from run import cache_vggt4d_degraded as v4d
    paths, cfg = setup
    cfg.update(vggt4d_root="/fake", vggt4d_ckpt="/fake.pt")
    with open(paths, "w") as fh:
        yaml.safe_dump(cfg, fh)
    calls = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(device=lambda d: d))
    monkeypatch.setattr(v4, "setup_vggt4d", lambda root: None)
    monkeypatch.setattr(v4, "load_model", lambda ckpt, device: "model")
    monkeypatch.setattr(v4, "run_vggt4d", lambda model, p, device, layer_stats=True:
                        calls.append(layer_stats) or fake_vggt4d_pred(len(p)))
    run_md(paths, "--conditions", HAZE3)
    v4d.main(["--paths", paths, "--condition", HAZE3])
    assert calls == [True] * 3                                    # layer stats still computed (term_* need them)
    f = os.path.join(cfg["cache_root"], "vggt4d", "sintel", f"alley_2__{HAZE3}.npz")
    z = np.load(f)
    assert bool(z["lite"]) and z["images"].dtype == np.uint8 and z["depth"].dtype == np.float16
    assert {"dyn_mask_stage1", "dyn_mask_refined", "dyn_threshold", "extrinsic_stage1", "term_var3"} <= set(z.files)
    assert not any(k.startswith("layer_") for k in z.files) and "world_points" not in z.files
    calls.clear()
    v4d.main(["--paths", paths, "--condition", HAZE3])                       # lite caches are current
    assert calls == []
    v4d.main(["--paths", paths, "--condition", HAZE3, "--no_lite"])          # a lite file is no full cache
    assert len(calls) == 3
    z = np.load(f)
    assert "lite" not in z.files and "layer_qq_mean" in z.files
    calls.clear()
    v4d.main(["--paths", paths, "--condition", HAZE3])                       # a full cache serves a lite run
    assert calls == []


def test_easi3r_lite_drops_only_raw(setup, monkeypatch):
    from run import cache_easi3r as ce
    from run import easi3r_model as e3
    from tests.test_cache_easi3r import fake_runner
    paths, cfg = setup
    for ds in ("sintel", "tum"):
        for f in dg.cache_files(cfg["cache_root"], "vggt", ds):
            z = dict(np.load(f))
            hw = ce.vggt_hw(tuple(int(v) for v in z["gt_wh"]))
            np.savez_compressed(f, **z, depth=np.ones((len(z["frame_names"]), *hw), np.float32))
    monkeypatch.setattr(e3, "load_model", lambda repo, weights, device="cuda": "model")
    monkeypatch.setattr(e3, "repo_commit", lambda repo: "abc123")
    monkeypatch.setattr(e3, "run_easi3r", fake_runner(calls=[]))
    run_md(paths, "--conditions", HAZE3, "--datasets", "sintel", "--scenes", "alley_2")
    ce.main(["--paths", paths, "--dataset", "sintel", "--scenes", "alley_2", "--condition", HAZE3])
    z = np.load(os.path.join(cfg["cache_root"], "easi3r", "sintel", f"alley_2__{HAZE3}.npz"))
    assert bool(z["lite"]) and list(z["lite_dropped"]) == ["dynamic_score_raw"]
    assert "dynamic_score_raw" not in z.files and "dynamic_score_raw" not in list(z["score_fields"])
    assert len(z["score_fields"]) == len(z["score_normalization"]) == 6
    assert {"dynamic_score", "dynamic_score_unnorm", "dynamic_mask_easi3r", "easi3r_threshold",
            "frame_names", "degrade_params"} <= set(z.files)
    assert sum(k.startswith("easi3r_term_") for k in z.files) == 4


# ----------------------------------------------------------------------------- readers
def test_run_dynamic_eval_reads_float16_depth(tmp_path):
    from eval import run_dynamic_eval
    from tests.mask_cache_fixture import vggt4d_cache
    from tests.sintel_motion_fixture import make_sintel_motion
    cfg = {"sintel_root": str(tmp_path / "sintel"), "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump(cfg))
    names = make_sintel_motion(cfg["sintel_root"], scene="alley_2", n=5)
    from data.sintel import load_sequence
    seq = load_sequence(cfg["sintel_root"], "alley_2", max_frames=None)
    d = tmp_path / "cache" / "vggt4d" / "sintel"
    rng = np.random.default_rng(0)
    for name, cond in (("alley_2", "dynamic"), (f"alley_2__{HAZE3}", HAZE3)):
        vggt4d_cache(d / f"{name}.npz", names, "alley_2", np.zeros((5, 14, 32), np.float32), condition=cond)
        z = dict(np.load(d / f"{name}.npz"))
        z["gt_c2w"] = seq.c2w[[seq.frame_names.index(n) for n in names]]
        z["depth"] = (1 + rng.random(z["depth"].shape)).astype(np.float32) if cond == "dynamic" else depth
        if cond != "dynamic":
            z = {k: v for k, v in z.items() if k not in ("depth", "depth_conf")}
            z.update(lc.lite_fields("vggt4d", {"depth": depth, "depth_conf": np.ones_like(depth)}))
        depth = z["depth"]
        np.savez_compressed(d / f"{name}.npz", **z)
    assert np.load(d / f"alley_2__{HAZE3}.npz")["depth"].dtype == np.float16
    run_dynamic_eval.main(["--paths", str(p), "--model", "vggt4d", "--datasets", "sintel"])
    run_dynamic_eval.main(["--paths", str(p), "--model", "vggt4d", "--datasets", "sintel", "--condition", HAZE3])
    clean = read_csv(tmp_path / "cache" / "results" / "dynamic_sintel_vggt4d.csv")[0]
    deg = read_csv(tmp_path / "cache" / "results" / HAZE3 / "dynamic_sintel_vggt4d.csv")[0]
    assert deg["depth_AbsRel"] != "" and "depth" not in deg["status"]
    assert abs(float(deg["depth_AbsRel"]) - float(clean["depth_AbsRel"])) < 2e-3   # float16 rounding only


def test_run_mask_eval_reads_clean_threshold(tmp_path):
    from eval import run_mask_eval
    from tests.test_degraded_dynamic import tune_setup
    paths, cfg = tune_setup(tmp_path, model="vggt4d")
    res = tmp_path / "cache" / "results"
    with pytest.raises(SystemExit, match="no clean threshold for model 'vggt4d'.*thresholds.json"):
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3])
    res.mkdir(parents=True, exist_ok=True)
    (res / "thresholds.json").write_text(json.dumps({"vggt4d": {"dynamic_score": 0.4}}))
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3])
    rows = read_csv(res / HAZE3 / "masks_sintel_vggt4d__t0.4.csv")
    assert {float(r["dyn_thresh"]) for r in rows} == {0.4} and {r["threshold_source"] for r in rows} == {"thresholds.json"}
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3, "--dyn_thresh", "0.45"])
    rows = read_csv(res / HAZE3 / "masks_sintel_vggt4d__t0.45.csv")                  # --dyn_thresh overrides
    assert {float(r["dyn_thresh"]) for r in rows} == {0.45} and {r["threshold_source"] for r in rows} == {"--dyn_thresh"}
    with pytest.raises(SystemExit, match="score_key 'vggt4d_unnorm'"):              # per score key
        run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3,
                            "--score_key", "vggt4d_unnorm"])
    (res / "thresholds.json").write_text(json.dumps({"vggt4d": 0.3}))               # the old {model: t} form
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3])
    assert (res / HAZE3 / "masks_sintel_vggt4d__t0.3.csv").exists()
    # binary masks need no threshold, and clean runs keep the 0.5 default (thresholds.json is not read)
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3, "--score_key", "dyn_mask_stage1"])
    rows = read_csv(res / HAZE3 / "masks_sintel_vggt4d__dyn_mask_stage1.csv")
    assert {r["threshold_source"] for r in rows} == {"binary"} and {r["dyn_thresh"] for r in rows} == {"nan"}
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d"])
    clean = read_csv(res / "masks_sintel_vggt4d.csv")
    assert {float(r["dyn_thresh"]) for r in clean} == {0.5} and "threshold_source" not in clean[0]


def test_mask_figures_images_for_lite_caches(tmp_path, monkeypatch):
    from scripts import mask_figures as mf
    from tests.test_mask_figures import OUT_HW, SCENE, easi3r_cache, vggt4d_cache, write_paths
    from tests.sintel_motion_fixture import make_sintel_motion
    from data.sintel_masks import gt_dynamic_masks
    paths, cfg = write_paths(tmp_path)
    names = make_sintel_motion(cfg["sintel_root"], scene=SCENE, n=8, static_frames=(2,))
    gt, _ = gt_dynamic_masks(cfg["sintel_root"], SCENE, names, OUT_HW)
    cache = tmp_path / "cache"
    vggt4d_cache(cache / "vggt4d" / "sintel" / f"{SCENE}.npz", gt, names)                # clean: red images
    deg = f"{SCENE}__{HAZE3}"
    easi3r_cache(cache / "easi3r" / "sintel" / f"{deg}.npz", gt, names)                    # no images
    z = dict(np.load(cache / "easi3r" / "sintel" / f"{deg}.npz"))
    np.savez_compressed(cache / "easi3r" / "sintel" / f"{deg}.npz", **{**z, "condition": HAZE3})
    calls = []
    monkeypatch.setattr(mf, "draw_scene", lambda *a: calls.append(a))
    run = lambda: mf.main(["--paths", paths, "--scenes", SCENE, "--models", "vggt4d", "easi3r",
                           "--condition", HAZE3])

    run()                                       # degraded: only Easi3R, no frames -> the CLEAN cache's images
    *_, title, out_path, source = calls[-1]
    assert source == "vggt4d cache (CLEAN images)" and HAZE3 in title
    assert out_path.endswith(f"figures/masks/{HAZE3}/{SCENE}.png")
    assert [e["model"] for e in calls[-1][5]] == ["easi3r"]

    d = dg.condition_dir(cfg["cache_root"], "sintel", SCENE, HAZE3)                       # degraded frames
    os.makedirs(d)
    for n in names:
        Image.fromarray(np.full((28, 64, 3), 7, np.uint8)).save(os.path.join(d, n + ".png"))
    with open(os.path.join(d, "params.json"), "w") as fh:
        json.dump({"frame_names": names}, fh)
    run()
    images, source = calls[-1][2], calls[-1][-1]
    assert source == f"degraded frames ({HAZE3})" and (images == 7).all()

    p = cache / "vggt4d" / "sintel" / f"{deg}.npz"                                         # lite VGGT4D: its images
    vggt4d_cache(p, gt, names)
    z = dict(np.load(p))
    z["images"][:] = 50
    np.savez_compressed(p, **{**{k: v for k, v in z.items() if lc.keeps("vggt4d", k) or k in
                                 ("frame_names", "frame_indices", "scene", "dataset", "split")},
                              "condition": HAZE3, "lite": True})
    run()
    images, source = calls[-1][2], calls[-1][-1]
    assert source == "vggt4d cache" and (images == 50).all()
    assert [e["model"] for e in calls[-1][5]] == ["vggt4d", "easi3r"]


# ----------------------------------------------------------------------------- cleanup
def fake_caches(cfg, condition, models=("vggt", "vggt4d", "easi3r"), skip=()):
    for ds, scene in SEQS:
        params = dg.read_params(dg.condition_dir(cfg["cache_root"], ds, scene, condition))
        for m in models:
            if (m, scene) in skip:
                continue
            d = os.path.join(cfg["cache_root"], m, ds)
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, dg.sequence_name(scene, condition) + ".npz"),
                                frame_names=np.array(params["frame_names"]), condition=condition, lite=True)


def pngs(cfg, condition):
    return sorted(f for ds, scene in SEQS
                  for f in os.listdir(dg.condition_dir(cfg["cache_root"], ds, scene, condition)) if f.endswith(".png"))


def test_cleanup_deletes_only_when_every_model_is_cached(setup, monkeypatch, capsys):
    paths, cfg = setup
    run_md(paths, "--conditions", HAZE3, "dynamic__jpeg_3__frame2")
    n_png = len(pngs(cfg, HAZE3))
    assert n_png == 90
    d = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", HAZE3)
    before = {n: np.asarray(Image.open(os.path.join(d, n))) for n in os.listdir(d) if n.endswith(".png")}
    assert set(dg.read_params(d)["pixel_sha1"]) == {n[:-4] for n in before}

    fake_caches(cfg, HAZE3, skip={("easi3r", "cave_2")})                   # one cache missing
    res = run_md(paths, "--delete_frames_for", HAZE3)
    assert res[HAZE3]["deleted"] == 0 and "easi3r cache" in res[HAZE3]["blockers"][0]
    assert len(pngs(cfg, HAZE3)) == n_png and "KEPT" in capsys.readouterr().out
    fake_caches(cfg, HAZE3)
    res = run_md(paths, "--delete_frames_for", HAZE3, "--dry_run")         # report only
    assert res[HAZE3]["deleted"] == n_png and len(pngs(cfg, HAZE3)) == n_png
    res = run_md(paths, "--cleanup", "--conditions", HAZE3, "dynamic__jpeg_3__frame2")
    assert res[HAZE3]["deleted"] == n_png and pngs(cfg, HAZE3) == []
    assert res["dynamic__jpeg_3__frame2"]["blockers"] and pngs(cfg, "dynamic__jpeg_3__frame2")   # not cached
    p = dg.read_params(d)
    assert p["frames_deleted"] and p["frames_deleted_models"] == ["vggt", "vggt4d", "easi3r"]
    assert run_md(paths, "--delete_frames_for", HAZE3)[HAZE3]["already"] == 3              # idempotent

    # only the cache models matter: --models vggt deletes the other condition once its VGGT caches exist
    fake_caches(cfg, "dynamic__jpeg_3__frame2", models=("vggt",))
    run_md(paths, "--delete_frames_for", "dynamic__jpeg_3__frame2", "--models", "vggt")
    fd = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", "dynamic__jpeg_3__frame2")
    assert pngs(cfg, "dynamic__jpeg_3__frame2") == [] and sorted(os.listdir(fd)) == [dg.MASK_FILE, dg.PARAMS_FILE]

    # loaders say how to get the frames back; make_degraded and the caching scripts skip what is done
    from data import sintel
    with pytest.raises(FileNotFoundError, match="--regenerate"):
        sintel.load_sequence(cfg["sintel_root"], "alley_2", condition=HAZE3,
                             degraded_root=dg.degraded_root(cfg["cache_root"], "sintel"))
    capsys.readouterr()
    run_md(paths, "--conditions", HAZE3)
    assert "3 with frames deleted by a cleanup" in capsys.readouterr().out and pngs(cfg, HAZE3) == []
    calls = []
    fake_vggt(monkeypatch, calls)
    cvd.main(["--paths", paths, "--condition", HAZE3])                     # cached already: no error, no run
    assert calls == []

    # --regenerate rewrites exactly the same pixels (checked against pixel_sha1)
    capsys.readouterr()
    run_md(paths, "--conditions", HAZE3, "--regenerate")
    assert "PROBLEM" not in capsys.readouterr().out and len(pngs(cfg, HAZE3)) == n_png
    assert all(np.array_equal(np.asarray(Image.open(os.path.join(d, n))), a) for n, a in before.items())
    assert not dg.read_params(d).get("frames_deleted")


def test_regenerated_frames_that_differ_are_reported(setup, capsys):
    paths, cfg = setup
    run_md(paths, "--conditions", HAZE3, "--datasets", "sintel", "--scenes", "alley_2")
    d = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", HAZE3)
    p = dg.read_params(d)
    p["frames_deleted"] = "2026-01-01T00:00:00"
    p["pixel_sha1"][p["frame_names"][3]] = "0" * 40                        # as if the config had changed
    md.write_params(d, p)
    for n in p["frame_names"]:
        os.remove(os.path.join(d, n + ".png"))
    with pytest.raises(SystemExit):
        run_md(paths, "--conditions", HAZE3, "--datasets", "sintel", "--scenes", "alley_2", "--regenerate")
    assert f"1 frame(s) differ from the deleted ones (first {p['frame_names'][3]})" in capsys.readouterr().out


# ----------------------------------------------------------------------------- estimate
def test_lite_estimate_measured_on_clean_caches(setup):
    paths, cfg = setup
    d = os.path.join(cfg["cache_root"], "vggt4d", "sintel")
    os.makedirs(d)
    rng = np.random.default_rng(0)
    for scene in ("alley_2", "cave_2"):
        pred = {k: (rng.random(v.shape) * 10).astype(v.dtype) if v.dtype.kind == "f" and v.ndim > 1 else v
                for k, v in fake_vggt4d_pred(30, H=56, W=128, h_tok=4, w_tok=9).items()}
        np.savez_compressed(os.path.join(d, scene + ".npz"), **pred, frame_names=np.arange(30), cache_version=2)
    f = os.path.join(d, "alley_2.npz")
    lite = md.lite_bytes_of(f, "vggt4d")
    assert 0 < lite < 0.6 * os.path.getsize(f)                                             # layer stats + points dropped
    est = run_md(paths, "--dry_run", "--datasets", "sintel")
    full = run_md(paths, "--dry_run", "--datasets", "sintel", "--full_caches")
    assert est["datasets"]["sintel"]["cache_bytes"]["vggt4d"][1] == "lite fields of clean caches"
    assert full["datasets"]["sintel"]["cache_bytes"]["vggt4d"][1] == "mean of clean caches"
    assert est["cache_bytes"]["vggt4d"] < full["cache_bytes"]["vggt4d"]
    assert est["cache_bytes"]["vggt4d"] == pytest.approx(
        np.mean([md.lite_bytes_of(os.path.join(d, s + ".npz"), "vggt4d") for s in ("alley_2", "cave_2")])
        * 2 * est["n_conditions"])
