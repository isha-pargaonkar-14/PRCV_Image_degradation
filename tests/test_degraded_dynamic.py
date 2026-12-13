"""
Degraded Sintel / TUM conditions (Week 3): scripts/make_degraded.py, the degraded loaders (data/degraded.py,
data/sintel.py, data/tum.py), --condition in the caching scripts (VGGT, VGGT4D, Easi3R) and in the evals
(run_mask_eval, run_dynamic_eval, tune_mask_threshold). Fake data and fake models only (no GPU).

Usage:
    python -m pytest tests/test_degraded_dynamic.py -q
"""
import csv
import json
import os
import sys
import types

import numpy as np
import pytest
import yaml
from PIL import Image

from data import degraded as dg
from degrade import condition_mode, condition_name, degrade_sequence, mode_suffix, parse_condition, parse_mode_suffix
from eval.run_mask_eval import split_columns
from run import cache_vggt_dynamic as cvd
from scripts import make_degraded as md
from tests.fixtures import make_sintel, make_tum

HAZE3 = "dynamic__haze_3"


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- names
def test_condition_names_with_mode_suffix():
    assert mode_suffix("all") == "" and mode_suffix("frame", 10) == "frame10"
    assert mode_suffix("patch") == "patch" and mode_suffix("patch", 3) == "patch_frame3"
    for mode, frame in (("all", None), ("frame", 10), ("patch", None), ("patch", 3)):
        assert parse_mode_suffix(mode_suffix(mode, frame)) == (mode, frame)
    c = condition_name("dynamic", "haze", 3, mode_suffix("patch", 3))
    assert c == "dynamic__haze_3__patch_frame3"
    assert parse_condition(c) == ("dynamic", "haze", 3) and condition_mode(c) == "patch_frame3"
    assert condition_name("dynamic", "haze", 3) == HAZE3 and condition_mode(HAZE3) == ""
    with pytest.raises(ValueError):
        mode_suffix("frame")
    with pytest.raises(ValueError):
        parse_mode_suffix("blob")
    # the held-out split sees the op through a mode suffix too: haze is an unseen type
    assert split_columns("sintel", "alley_2", c)["unseen_type"] is True
    assert split_columns("sintel", "alley_2", "dynamic__jpeg_5__frame2")["unseen_type"] is False


def test_sequence_names_and_cache_files(tmp_path):
    assert dg.sequence_name("alley_2") == dg.sequence_name("alley_2", "dynamic") == "alley_2"
    assert dg.sequence_name("alley_2", HAZE3) == "alley_2__dynamic__haze_3"
    assert dg.split_sequence_name("alley_2__dynamic__haze_3") == ("alley_2", HAZE3)
    assert dg.split_sequence_name("fr3_walking_xyz") == ("fr3_walking_xyz", None)
    d = tmp_path / "vggt" / "sintel"
    d.mkdir(parents=True)
    for n in ("alley_2", "alley_2__dynamic__haze_3", "alley_2__dynamic__haze_5", "cave_2__dynamic__haze_3",
              "alley_2__dynamic__haze_3__frame2"):
        (d / f"{n}.npz").write_bytes(b"")
    names = lambda fs: [os.path.basename(f) for f in fs]
    assert names(dg.cache_files(str(tmp_path), "vggt", "sintel")) == ["alley_2.npz"]
    assert names(dg.cache_files(str(tmp_path), "vggt", "sintel", HAZE3)) == [
        "alley_2__dynamic__haze_3.npz", "cave_2__dynamic__haze_3.npz"]
    assert names(dg.cache_files(str(tmp_path), "vggt", "sintel", "dynamic__haze_3__frame2")) == [
        "alley_2__dynamic__haze_3__frame2.npz"]
    r = tmp_path / "vggt" / "realx3d"
    r.mkdir(parents=True)
    (r / "lowlight__Akikaze__train.npz").write_bytes(b"")
    assert names(dg.cache_files(str(tmp_path), "vggt", "realx3d")) == ["lowlight__Akikaze__train.npz"]
    assert dg.results_dir("/c") == "/c/results" and dg.results_dir("/c", HAZE3) == f"/c/results/{HAZE3}"


# ----------------------------------------------------------------------------- fake data
def textured_images(paths, seed=0):
    """Overwrite fixture frames (black) with random textures, so degradations change something."""
    rng = np.random.default_rng(seed)
    for p in paths:
        w, h = Image.open(p).size
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(p)


@pytest.fixture
def setup(tmp_path):
    """Sintel alley_2 (50 frames) + cave_2 (40) and TUM fr3_walking_xyz, with clean VGGT reference caches."""
    make_sintel(str(tmp_path / "sintel"), scene="alley_2", n=50)
    make_sintel(str(tmp_path / "sintel"), scene="cave_2", n=40, seed=1)
    make_tum(str(tmp_path / "tum"), n_rgb=300)
    cfg = {"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
           "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    args = cvd.build_parser().parse_args(["--paths", str(p)])
    for ds, scene in (("sintel", "alley_2"), ("sintel", "cave_2"), ("tum", "fr3_walking_xyz")):
        seq = cvd.load_dataset_sequence(ds, cfg[f"{ds}_root"], scene, args)
        textured_images(seq.image_paths, seed=len(scene))
        out = tmp_path / "cache" / "vggt" / ds
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{scene}.npz", **cvd.gt_fields(seq, ds, args))
    return str(p), cfg


def run_md(paths, *extra):
    return md.main(["--paths", paths, *extra])


# ----------------------------------------------------------------------------- make_degraded
def test_make_degraded_writes_frames_params_and_skips(setup, capsys):
    paths, cfg = setup
    run_md(paths, "--types", "haze", "jpeg", "--severities", "1", "3")
    conds = ["dynamic__haze_1", "dynamic__haze_3", "dynamic__jpeg_1", "dynamic__jpeg_3"]
    root = os.path.join(cfg["cache_root"], "degraded")
    assert sorted(os.listdir(os.path.join(root, "conditions"))) == sorted(c + ".json" for c in conds)
    assert sorted(os.listdir(os.path.join(root, "sintel"))) == ["alley_2", "cave_2"]
    clean = np.load(os.path.join(cfg["cache_root"], "vggt", "sintel", "alley_2.npz"))
    names = [str(n) for n in clean["frame_names"]]
    for c in conds:
        d = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", c)
        assert sorted(os.listdir(d)) == sorted([n + ".png" for n in names] + ["params.json"])   # no mask, no tmp
        p = json.load(open(os.path.join(d, "params.json")))
        assert p["condition"] == c and p["frame_names"] == names and p["seed"] == 0 and p["mode"] == "all"
        assert p["frame_indices"] == [int(i) for i in clean["frame_indices"]]
        assert p["native_wh"] == [64, 28] and p["dataset"] == "sintel" and p["scene"] == "alley_2"
        assert p["haze_depth"] == ("gt" if "haze" in c else None)
        assert p["params"] == json.load(open(os.path.join(root, "conditions", c + ".json")))["params"]
    assert json.load(open(os.path.join(root, "conditions", "dynamic__haze_3.json")))["params"]["beta"] == 1.0
    tum = dg.condition_dir(cfg["cache_root"], "tum", "fr3_walking_xyz", "dynamic__jpeg_3")
    assert len([f for f in os.listdir(tum) if f.endswith(".png")]) == 30

    # haze uses the GT depth of the same frames
    from data.sintel import load_gt_depth
    seq = cvd.load_dataset_sequence("sintel", cfg["sintel_root"], "alley_2",
                                    cvd.build_parser().parse_args(["--paths", paths]))
    imgs = [np.asarray(Image.open(q).convert("RGB")) for q in seq.image_paths]
    want, _ = degrade_sequence(imgs, "haze", 3, seed=0, depths=[load_gt_depth(q) for q in seq.depth_paths])
    got = [np.asarray(Image.open(os.path.join(dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", HAZE3),
                                              n + ".png"))) for n in names]
    assert all(np.array_equal(a, b) for a, b in zip(want, got))
    nodepth, _ = degrade_sequence(imgs, "haze", 3, seed=0)
    assert not np.array_equal(nodepth[0], got[0])

    # existing folders are skipped (files untouched) unless --overwrite
    f = os.path.join(dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", HAZE3), names[0] + ".png")
    os.utime(f, (1, 1))
    capsys.readouterr()
    run_md(paths, "--types", "haze", "jpeg", "--severities", "1", "3")
    assert "0 written, 12 already there" in capsys.readouterr().out and os.path.getmtime(f) == 1
    run_md(paths, "--conditions", HAZE3, "--scenes", "alley_2", "--overwrite")
    assert os.path.getmtime(f) > 1


def test_patch_and_frame_modes_save_masks(setup):
    paths, cfg = setup
    run_md(paths, "--datasets", "sintel", "--scenes", "alley_2", "--types", "defocus_blur", "--severities", "5",
           "--mode", "patch", "--patch_center", "0.5", "0.3", "--patch_size", "0.5", "0.25")
    c = "dynamic__defocus_blur_5__patch"
    d = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", c)
    m = np.load(os.path.join(d, dg.MASK_FILE))
    p = json.load(open(os.path.join(d, "params.json")))
    assert m["mask"].shape == (30, 28, 64) and m["mask"].dtype == bool
    assert m["mask_vggt"].shape == (30, 224, 518) and m["mask_vggt"].any()       # VGGT resolution
    y0, y1, x0, x1 = p["patch_box"]
    assert m["mask"][:, y0:y1, x0:x1].all() and m["mask"].sum() == 30 * (y1 - y0) * (x1 - x0)
    assert p["patch_center"] == [0.5, 0.3] and p["patch_size"] == [0.5, 0.25] and p["mask_file"] == dg.MASK_FILE
    # frame mode via a condition name
    run_md(paths, "--datasets", "sintel", "--scenes", "alley_2", "--conditions", "dynamic__jpeg_5__frame4")
    d = dg.condition_dir(cfg["cache_root"], "sintel", "alley_2", "dynamic__jpeg_5__frame4")
    m = np.load(os.path.join(d, dg.MASK_FILE))["mask"]
    assert m[4].all() and not np.delete(m, 4, axis=0).any()
    seq = cvd.load_dataset_sequence("sintel", cfg["sintel_root"], "alley_2",
                                    cvd.build_parser().parse_args(["--paths", paths]))
    a = np.asarray(Image.open(seq.image_paths[0]))
    b = np.asarray(Image.open(os.path.join(d, seq.frame_names[0] + ".png")))
    assert np.array_equal(a, b)                                                  # untouched frame
    with pytest.raises(SystemExit):
        md.main(["--paths", paths, "--mode", "frame"])                           # frame mode needs --frame


def test_frames_must_match_clean_cache(setup, capsys):
    paths, cfg = setup
    with pytest.raises(SystemExit):
        run_md(paths, "--datasets", "tum", "--types", "jpeg", "--severities", "1", "--tum_stride", "5")
    with pytest.raises(SystemExit):                                       # exit code 1 after the others
        run_md(paths, "--types", "jpeg", "--severities", "1", "--max_frames", "20")
    out = capsys.readouterr().out
    assert out.count("PROBLEM") == 3 and "frames differ" in out and "1 written" in out   # TUM is fine here
    assert out.count("frames differ") == 3
    assert not os.path.exists(os.path.join(cfg["cache_root"], "degraded", "sintel", "alley_2"))
    os.remove(os.path.join(cfg["cache_root"], "vggt", "sintel", "cave_2.npz"))
    with pytest.raises(SystemExit):
        run_md(paths, "--datasets", "sintel", "--types", "jpeg", "--severities", "1")
    assert "no clean reference cache" in capsys.readouterr().out
    run_md(paths, "--datasets", "sintel", "--scenes", "cave_2", "--types", "jpeg", "--severities", "1", "--no_ref_check")


def test_bad_conditions_refused():
    for bad in ("dynamic", "lowlight__haze_3", "dynamic__blob_3", "dynamic__haze_3__frame"):
        with pytest.raises(ValueError):
            md.main(["--list_conditions", "--conditions", bad])


def test_default_grid_and_estimate(setup, capsys):
    paths, cfg = setup
    conds = md.main(["--list_conditions"])
    assert len(conds) == 15 and conds[0]["condition"] == "dynamic__motion_blur_1"
    assert {c["type"] for c in conds} == set(md.DEFAULT_TYPES) and {c["severity"] for c in conds} == {1, 3, 5}
    assert "gaussian_noise" not in md.DEFAULT_TYPES                                  # still selectable:
    assert [c["condition"] for c in md.main(["--list_conditions", "--types", "gaussian_noise",
                                             "--severities", "3"])] == ["dynamic__gaussian_noise_3"]
    est = run_md(paths, "--dry_run")
    out = capsys.readouterr().out
    assert est["n_conditions"] == 15 and est["n_sequences_per_model"] == 15 * 3 and est["lite"]
    assert est["array_tasks"] == {"degrade": 15, "vggt": 15, "vggt4d": 15, "easi3r": 15}
    assert est["total_jobs"] == 60 and "60 tasks" in out
    assert est["datasets"]["sintel"]["png_source"].startswith("measured")
    assert est["datasets"]["sintel"]["cache_bytes"]["vggt"][1] == "lite fields of clean caches"
    assert est["datasets"]["sintel"]["cache_bytes"]["easi3r"][1] == "nominal"
    assert "after --cleanup" in out and "lite caches" in out
    assert est["png_bytes"] > 0 and est["total_bytes"] > est["png_bytes"]
    assert not os.path.exists(os.path.join(cfg["cache_root"], "degraded"))           # dry run writes nothing
    # no data at all: nominal Sintel / TUM sizes (23 + 6 scenes)
    p = os.path.join(os.path.dirname(paths), "paths_nodata.yaml")
    with open(p, "w") as fh:
        yaml.safe_dump({"cache_root": cfg["cache_root"] + "_x", "sintel_root": "/nonexistent"}, fh)
    est = run_md(p, "--dry_run")
    assert est["n_sequences_per_model"] == 15 * 29 and est["total_jobs"] == 60
    full = run_md(p, "--dry_run", "--full_caches")
    assert not full["lite"] and full["png_bytes"] == est["png_bytes"]
    for m in md.MODELS:                                  # nominal lite caches are a fraction of the full ones
        assert est["cache_bytes"][m] < 0.8 * full["cache_bytes"][m]
    assert full["cache_total_bytes"] > 2 * est["cache_total_bytes"]


# ----------------------------------------------------------------------------- loaders
def test_loaders_read_degraded_frames(setup):
    paths, cfg = setup
    run_md(paths, "--types", "jpeg", "--severities", "3")
    from data import sintel, tum
    c = "dynamic__jpeg_3"
    for mod, ds, scene, kw in ((sintel, "sintel", "alley_2", {}), (tum, "tum", "fr3_walking_xyz", {})):
        clean = mod.load_sequence(cfg[f"{ds}_root"], scene, **kw)
        deg = mod.load_sequence(cfg[f"{ds}_root"], scene, condition=c,
                                degraded_root=dg.degraded_root(cfg["cache_root"], ds), **kw)
        assert deg.name == f"{scene}__{c}" and clean.name == scene and deg.condition == c
        assert deg.frame_names == clean.frame_names and np.array_equal(deg.c2w, clean.c2w)
        assert deg.depth_paths == clean.depth_paths and np.array_equal(deg.frame_indices, clean.frame_indices)
        assert all(p.startswith(dg.condition_dir(cfg["cache_root"], ds, scene, c)) for p in deg.image_paths)
        assert clean.degraded_dir is None and deg.degraded_dir is not None
    with pytest.raises(ValueError, match="other frames"):
        sintel.load_sequence(cfg["sintel_root"], "alley_2", max_frames=20, condition=c,
                             degraded_root=dg.degraded_root(cfg["cache_root"], "sintel"))
    with pytest.raises(FileNotFoundError, match="make_degraded"):
        sintel.load_sequence(cfg["sintel_root"], "alley_2", condition=HAZE3,
                             degraded_root=dg.degraded_root(cfg["cache_root"], "sintel"))
    with pytest.raises(ValueError, match="degraded_root"):
        sintel.load_sequence(cfg["sintel_root"], "alley_2", condition=c)


# ----------------------------------------------------------------------------- caching scripts
def fake_vggt(monkeypatch, calls):
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16",
        cuda=types.SimpleNamespace(get_device_capability=lambda: (8, 0), empty_cache=lambda: None))
    isha = types.ModuleType("run.cache_vggt")
    isha.CACHE_VERSION = 1
    isha.get_model = lambda device: "model"

    def run_vggt(model, paths, device, dtype):
        calls.append(list(paths))
        S, H, W = len(paths), 16, 32
        return {"extrinsic": np.zeros((S, 3, 4), np.float32), "intrinsic": np.zeros((S, 3, 3), np.float32),
                "depth": np.ones((S, H, W), np.float32), "depth_conf": np.ones((S, H, W), np.float32),
                "world_points": np.zeros((S, H, W, 3), np.float16),
                "world_points_conf": np.ones((S, H, W), np.float32), "images": np.zeros((S, 3, H, W), np.uint8)}
    isha.run_vggt = run_vggt
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "run.cache_vggt", isha)


def test_cache_vggt_dynamic_condition(setup, monkeypatch, capsys):
    paths, cfg = setup
    calls = []
    fake_vggt(monkeypatch, calls)
    clean_before = {f: os.path.getmtime(f) for f in dg.cache_files(cfg["cache_root"], "vggt", "sintel")}
    with pytest.raises(SystemExit, match="without degraded frames"):          # frames not made yet
        cvd.main(["--paths", paths, "--condition", HAZE3])
    assert calls == [] and "PROBLEM" in capsys.readouterr().out
    run_md(paths, "--conditions", HAZE3)
    cvd.main(["--paths", paths, "--condition", HAZE3])
    out = os.path.join(cfg["cache_root"], "vggt")
    assert sorted(os.listdir(os.path.join(out, "sintel"))) == [
        "alley_2.npz", "alley_2__dynamic__haze_3.npz", "cave_2.npz", "cave_2__dynamic__haze_3.npz"]
    assert len(calls) == 3 and all(f"/degraded/" in p for c in calls for p in c)
    z = np.load(os.path.join(out, "sintel", "alley_2__dynamic__haze_3.npz"))
    c = np.load(os.path.join(out, "sintel", "alley_2.npz"))
    assert str(z["condition"]) == HAZE3 and str(z["scene"]) == "alley_2"
    assert list(z["frame_names"]) == list(c["frame_names"]) and np.array_equal(z["gt_c2w"], c["gt_c2w"])
    assert json.loads(str(z["degrade_params"]))["condition"] == HAZE3
    assert "degrade_params" not in c.files
    assert {f: os.path.getmtime(f) for f in dg.cache_files(cfg["cache_root"], "vggt", "sintel")} == clean_before
    calls.clear()
    cvd.main(["--paths", paths, "--condition", HAZE3])                         # existing caches skipped
    assert calls == []


def test_isha_vggt4d_call_still_clean(setup):
    """run/cache_vggt4d.py dynamic_jobs calls build_parser / load_dataset_sequence / gt_fields without a
    condition: same clean sequence and fields as before."""
    paths, cfg = setup
    dargs = cvd.build_parser().parse_args(["--paths", paths, "--max_frames", "30"])
    seq = cvd.load_dataset_sequence("sintel", cfg["sintel_root"], "alley_2", dargs)
    assert seq.name == "alley_2" and seq.condition == "dynamic" and "/degraded/" not in seq.image_paths[0]
    assert "degrade_params" not in cvd.gt_fields(seq, "sintel", dargs)


def fake_vggt4d_pred(S, H=16, W=32, h_tok=8, w_tok=16):
    """run_vggt4d's output in Isha's v2 format (run/cache_vggt4d.py)."""
    rng = np.random.default_rng(0)
    up = rng.random((S, H, W)).astype(np.float32)
    return {"dyn_score_token": rng.random((S, h_tok, w_tok)).astype(np.float16),
            "dynamic_score": up.astype(np.float16), "dyn_threshold": np.float32(0.5),
            "dyn_mask_stage1": (up > 0.5).astype(np.uint8), "dyn_mask_refined": (up > 0.5).astype(np.uint8),
            "dyn_map_raw": rng.random((S, h_tok, w_tok)).astype(np.float16),
            **{f"layer_{p}_{s}": rng.random((S, 24, h_tok, w_tok)).astype(np.float16)
               for p in ("qq", "kk", "qk") for s in ("mean", "std")},
            **{f"term_{n}": rng.random((S, h_tok, w_tok)).astype(np.float32)
               for n in ("mean1", "var1", "mean2", "mean3", "var3")},
            "extrinsic": np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
            "extrinsic_stage1": np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
            "cam2world": np.tile(np.eye(4), (S, 1, 1)).astype(np.float32),
            "intrinsic": np.tile(np.eye(3), (S, 1, 1)).astype(np.float32),
            "depth": np.ones((S, H, W), np.float32), "depth_conf": np.ones((S, H, W), np.float32),
            "world_points": np.zeros((S, H, W, 3), np.float16), "images": np.zeros((S, 3, H, W), np.uint8),
            "world_points_conf": np.ones((S, H, W), np.float32)}


def test_cache_vggt4d_degraded_with_fake_vggt4d(setup, monkeypatch):
    from run import cache_vggt4d as v4
    from run import cache_vggt4d_degraded as v4d
    paths, cfg = setup
    cfg.update(vggt4d_root="/fake", vggt4d_ckpt="/fake.pt")
    with open(paths, "w") as fh:
        yaml.safe_dump(cfg, fh)
    calls = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(device=lambda d: d))
    monkeypatch.setattr(v4, "setup_vggt4d", lambda root: calls.append(("setup", root)))
    monkeypatch.setattr(v4, "load_model", lambda ckpt, device: "model")
    monkeypatch.setattr(v4, "run_vggt4d", lambda model, paths_, device, layer_stats=True:
                        calls.append(list(paths_)) or fake_vggt4d_pred(len(paths_)))
    with pytest.raises(SystemExit, match="--condition"):
        v4d.main(["--paths", paths])
    run_md(paths, "--conditions", HAZE3)
    v4d.main(["--paths", paths, "--condition", HAZE3])
    assert calls[0] == ("setup", "/fake") and len(calls) == 4
    out = os.path.join(cfg["cache_root"], "vggt4d")
    assert sorted(os.listdir(os.path.join(out, "sintel"))) == ["alley_2__dynamic__haze_3.npz",
                                                               "cave_2__dynamic__haze_3.npz"]
    f = os.path.join(out, "tum", "fr3_walking_xyz__dynamic__haze_3.npz")
    z = np.load(f)
    a = types.SimpleNamespace(no_layer_stats=False)
    assert int(z["cache_version"]) == v4.CACHE_VERSION and v4d.lite_is_current(f, a)
    assert not v4.cache_is_current(f, a)                                       # lite: no layer stats
    assert str(z["condition"]) == HAZE3 and z["gt_c2w"].shape == (30, 4, 4) and "term_mean1" in z.files
    calls.clear()
    v4d.main(["--paths", paths, "--condition", HAZE3])                         # current caches skipped
    assert calls == []


def test_cache_easi3r_condition(setup, monkeypatch):
    from run import cache_easi3r as ce
    from run import easi3r_model as e3
    from tests.test_cache_easi3r import fake_runner
    paths, cfg = setup
    for ds in ("sintel", "tum"):                                   # reference caches need VGGT's resolution
        for f in dg.cache_files(cfg["cache_root"], "vggt", ds):
            z = dict(np.load(f))
            hw = ce.vggt_hw(tuple(int(v) for v in z["gt_wh"]))
            np.savez_compressed(f, **z, depth=np.ones((len(z["frame_names"]), *hw), np.float32))
    calls = []
    monkeypatch.setattr(e3, "load_model", lambda repo, weights, device="cuda": "model")
    monkeypatch.setattr(e3, "repo_commit", lambda repo: "abc123")
    monkeypatch.setattr(e3, "run_easi3r", fake_runner(calls=calls))
    run_md(paths, "--conditions", HAZE3)
    ce.main(["--paths", paths, "--dataset", "sintel", "--condition", HAZE3, "--dry_run"])
    assert calls == []
    ce.main(["--paths", paths, "--dataset", "sintel", "--condition", HAZE3])
    ce.main(["--paths", paths, "--dataset", "tum", "--condition", HAZE3])
    out = os.path.join(cfg["cache_root"], "easi3r")
    assert sorted(os.listdir(os.path.join(out, "sintel"))) == ["alley_2__dynamic__haze_3.npz",
                                                               "cave_2__dynamic__haze_3.npz"]
    assert len(calls) == 3 and all("/degraded/" in p for c in calls for p in c["paths"])
    z = np.load(os.path.join(out, "sintel", "alley_2__dynamic__haze_3.npz"))
    assert str(z["condition"]) == HAZE3 and z["dynamic_score"].shape == (30, 224, 518)
    assert json.loads(str(z["degrade_params"]))["type"] == "haze"
    calls.clear()
    ce.main(["--paths", paths, "--dataset", "sintel", "--condition", HAZE3])   # skipped
    ce.main(["--paths", paths, "--dataset", "sintel", "--dry_run"])            # clean still matches
    assert calls == []
    with pytest.raises(SystemExit, match="without degraded frames"):
        ce.main(["--paths", paths, "--dataset", "sintel", "--condition", "dynamic__jpeg_1"])


# ----------------------------------------------------------------------------- evals
def test_run_dynamic_eval_condition(tmp_path):
    from eval import run_dynamic_eval
    from tests.sintel_motion_fixture import make_sintel_motion
    cfg = {"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
           "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump(cfg))
    names = make_sintel_motion(cfg["sintel_root"], scene="alley_2", n=5)
    from data.sintel import load_sequence
    seq = load_sequence(cfg["sintel_root"], "alley_2", max_frames=None)
    from tests.mask_cache_fixture import vggt4d_cache
    d = tmp_path / "cache" / "vggt4d" / "sintel"
    tok = np.zeros((5, 14, 32), np.float32)
    for name, cond in (("alley_2", "dynamic"), (f"alley_2__{HAZE3}", HAZE3),
                       ("alley_2__dynamic__jpeg_1", "dynamic__jpeg_1")):
        vggt4d_cache(d / f"{name}.npz", names, "alley_2", tok, condition=cond)
        z = dict(np.load(d / f"{name}.npz"))
        z["gt_c2w"] = seq.c2w[[seq.frame_names.index(n) for n in names]]
        np.savez_compressed(d / f"{name}.npz", **z)
    (d / "cave_2__dynamic__haze_3.npz").write_bytes(b"broken")
    run_dynamic_eval.main(["--paths", str(p), "--model", "vggt4d", "--datasets", "sintel"])
    clean = read_csv(tmp_path / "cache" / "results" / "dynamic_sintel_vggt4d.csv")
    assert [(r["scene"], r["condition"]) for r in clean] == [("alley_2", "dynamic")]
    run_dynamic_eval.main(["--paths", str(p), "--model", "vggt4d", "--datasets", "sintel", "--condition", HAZE3])
    rows = read_csv(tmp_path / "cache" / "results" / HAZE3 / "dynamic_sintel_vggt4d.csv")
    assert [(r["scene"], r["condition"]) for r in rows] == [("alley_2", HAZE3), ("cave_2", HAZE3)]
    assert rows[0]["unseen_type"] == "True" and rows[0]["partition"] == "train"
    assert rows[1]["status"].startswith("FAILED") and rows[1]["partition"] == "heldout"
    assert rows[0]["depth_AbsRel"] != "" and rows[0]["stage1_ATE"] != ""            # VGGT4D blocks ran
    assert rows[0]["depth_AbsRel"] == clean[0]["depth_AbsRel"]                       # same GT, same preds


def tune_setup(tmp_path, model="easi3r"):
    from tests.mask_cache_fixture import easi3r_cache, sintel_scene, to_tokens, vggt4d_cache, write_paths
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / model / "sintel"
    for scene in ("alley_2", "bamboo_1", "cave_2"):
        names, gt, _ = sintel_scene(cfg, scene)
        for cond, (dyn, sta) in (("dynamic", (0.6, 0.2)), (HAZE3, (0.5, 0.45)), ("dynamic__jpeg_3", (0.3, 0.1))):
            name = dg.sequence_name(scene, cond)
            s = np.where(gt, dyn, sta).astype(np.float32)
            if model == "easi3r":
                easi3r_cache(out / f"{name}.npz", names, scene, s, condition=cond)
            else:
                vggt4d_cache(out / f"{name}.npz", names, scene, to_tokens(gt) * (dyn - sta) + sta, condition=cond)
    return paths, cfg


def test_run_mask_eval_condition(tmp_path):
    from eval import run_mask_eval
    paths, cfg = tune_setup(tmp_path, model="vggt4d")
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d"])
    res = tmp_path / "cache" / "results"
    clean = [r for r in read_csv(res / "masks_sintel_vggt4d.csv") if r["level"] == "sequence"]
    assert {r["condition"] for r in clean} == {"dynamic"} and len(clean) == 3
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", HAZE3, "--dyn_thresh", "0.4"])
    rows = [r for r in read_csv(res / HAZE3 / "masks_sintel_vggt4d__t0.4.csv") if r["level"] == "sequence"]
    assert {r["condition"] for r in rows} == {HAZE3} and len(rows) == 3
    assert {r["unseen_type"] for r in rows} == {"True"}
    assert os.path.exists(res / HAZE3 / "pooled_masks_sintel_vggt4d__t0.4.csv")
    assert not os.path.exists(res / "masks_sintel_vggt4d__t0.4.csv")
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--condition", "dynamic__jpeg_3",
                        "--score_key", "vggt4d_unnorm", "--dyn_thresh", "0"])
    assert os.path.exists(res / "dynamic__jpeg_3" / "masks_sintel_vggt4d__vggt4d_unnorm__t0.csv")


def test_easi3r_global_scale_is_clean_only(tmp_path):
    from eval import mask_scores, run_mask_eval
    paths, cfg = tune_setup(tmp_path)
    with pytest.raises(SystemExit, match="clean evaluation first"):           # never fitted on degraded caches
        run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--condition", HAZE3,
                            "--score_key", "easi3r_global", "--dyn_thresh", "0.1"])
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global", "--dyn_thresh", "0.1"])
    seqs = mask_scores.read_scales(cfg["cache_root"])["easi3r"]["easi3r_global"]["sequences"]
    assert sorted(seqs) == ["alley_2", "bamboo_1"]                           # train, clean
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--condition", HAZE3,
                        "--score_key", "easi3r_global", "--dyn_thresh", "0.1"])
    assert mask_scores.read_scales(cfg["cache_root"])["easi3r"]["easi3r_global"]["sequences"] == seqs


def test_tune_mask_threshold_condition_uses_clean_thresholds(tmp_path):
    from scripts import tune_mask_threshold as tm
    paths, cfg = tune_setup(tmp_path)
    res = tmp_path / "cache" / "results"
    with pytest.raises(RuntimeError, match="clean thresholds"):
        tm.main(["--paths", paths, "--model", "easi3r", "--condition", HAZE3])
    tm.main(["--paths", paths, "--model", "easi3r", "--rule", "max_iou", "--static_datasets", "none"])
    tuning = json.load(open(res / "threshold_tuning.json"))
    thr = json.load(open(res / "thresholds.json"))["easi3r"]["dynamic_score"]
    assert 0.2 <= thr < 0.6 and tuning["easi3r"]["dynamic_score"]["tuning_sequences"] == ["alley_2", "bamboo_1"]
    clean_rows = read_csv(res / "masks_sintel_easi3r__dynamic_score__tuned.csv")
    assert {r["condition"] for r in clean_rows} == {"dynamic"}                 # degraded caches never read
    before = {f: open(res / f).read() for f in ("thresholds.json", "threshold_tuning.json", "threshold_summary.csv")}

    rows = tm.main(["--paths", paths, "--model", "easi3r", "--condition", HAZE3])
    assert {f: open(res / f).read() for f in before} == before                 # nothing clean rewritten
    tuned = read_csv(res / HAZE3 / "masks_sintel_easi3r__dynamic_score__tuned.csv")
    assert {float(r["dyn_thresh"]) for r in tuned} == {thr}                     # the clean threshold
    assert {r["condition"] for r in tuned} == {HAZE3} and {r["threshold_rule"] for r in tuned} == {"max_iou"}
    summ = read_csv(res / HAZE3 / "threshold_summary.csv")
    assert {r["condition"] for r in summ} == {HAZE3} and {r["threshold_source"] for r in summ} == {"clean"}
    sel = [r for r in summ if r["rule"] == "max_iou"]
    assert sel and all(float(r["threshold"]) == thr for r in sel) and all(r["unseen_type"] == "True" for r in sel)
    seq = [r for r in tuned if r["level"] == "sequence"]
    clean_seq = {r["scene"]: r for r in clean_rows if r["level"] == "sequence"}
    assert all(float(clean_seq[r["scene"]]["fpr"]) == 0 for r in seq)          # clean: perfect at thr
    if thr < 0.45:                                    # haze lifts the static score to 0.45: all flagged now
        assert all(float(r["fpr"]) == 1 for r in seq)
    assert len(rows) == len(summ)
    with pytest.raises(RuntimeError, match="no fpr_constrained threshold"):
        tm.main(["--paths", paths, "--model", "easi3r", "--condition", HAZE3, "--rule", "fpr_constrained"])


def test_sintel_masks_cli_reads_clean_caches_only(tmp_path):
    from data import sintel_masks
    paths, cfg = tune_setup(tmp_path, model="vggt4d")
    sintel_masks.main(["--paths", paths, "--model", "vggt4d"])
    rows = read_csv(tmp_path / "cache" / "results" / "motion_stats_sintel.csv")
    assert sorted(r["scene"] for r in rows) == ["alley_2", "bamboo_1", "cave_2"]
    assert sorted(os.listdir(tmp_path / "cache" / "gt_masks" / "sintel")) == ["alley_2.npz", "bamboo_1.npz", "cave_2.npz"]
