"""
Week 2 degradation study on static scenes: data/static_synth.py, scripts/make_degraded_static.py,
run/cache_static_synth.py (fake model), eval/run_realx3d_eval.py --dataset realx3d_synth and
scripts/degradation_study.py. Fake data only (no GPU).

Usage:
    python -m pytest tests/test_static_synth.py -q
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

from data import static_synth as ss
from data.degraded import MASK_FILE, PARAMS_FILE, condition_dir

N_FRAMES, W, H = 12, 64, 48           # native size; VGGT grid: 518 x round(48 * 518/64 / 14) * 14 = 518 x 392
VH, VW = 392, 518


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def make_capture(root, condition, scene, split, n=N_FRAMES, depth=False, seed=0):
    """A RealX3D capture with real images (data/realx3d.py layout)."""
    rng = np.random.default_rng(seed)
    d = os.path.join(root, "data_4", condition, scene)
    os.makedirs(os.path.join(d, split), exist_ok=True)
    frames = [{"file_path": f"{split}/{i:04d}.JPG"} for i in range(1, n + 1)]
    with open(os.path.join(d, f"transforms_{split}.json"), "w") as fh:
        json.dump({"fl_x": 50, "fl_y": 50, "cx": W / 2, "cy": H / 2, "w": W, "h": H, "frames": frames}, fh)
    for i in range(1, n + 1):
        Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(
            os.path.join(d, split, f"{i:04d}.JPG"), quality=95)
    os.makedirs(os.path.join(d, "sparse", "0"), exist_ok=True)
    with open(os.path.join(d, "sparse", "0", "images.txt"), "w") as fh:
        for i in range(1, n + 1):
            fh.write(f"{i} 1 0 0 0 {0.1 * i} 0 0 1 {i:04d}.JPG\n\n")
    pc = os.path.join(root, "pointclouds", scene)
    os.makedirs(os.path.join(pc, "depth"), exist_ok=True)
    np.save(os.path.join(pc, "colmap2world.npy"), np.eye(4))
    if depth:
        for i in range(1, n + 1):
            Image.fromarray((np.full((H * 2, W * 2), 1000 + 10 * i)).astype(np.uint16)).save(
                os.path.join(pc, "depth", f"{i:04d}.png"))


@pytest.fixture
def world(tmp_path):
    root, cache = str(tmp_path / "realx3d"), str(tmp_path / "cache")
    for cond in ("lowlight", "smoke"):
        for split in ("train", "val"):
            make_capture(root, cond, "Akikaze", split, depth=True)
    make_capture(root, "dynamic", "Bike", "val")          # only under "dynamic": not a static scene
    cfg = tmp_path / "paths.yaml"
    cfg.write_text(yaml.safe_dump({"realx3d_root": root, "cache_root": cache}))
    return {"root": root, "cache": cache, "cfg": str(cfg)}


def fake_cache(path, S=N_FRAMES, flag=None, score=None, condition="lowlight", scene="Akikaze", split="val",
               extra=None, rng=None):
    rng = rng or np.random.default_rng(0)
    score = rng.random((S, VH, VW)).astype(np.float16) * 0.3 if score is None else score
    flag = np.zeros((S, VH, VW), np.uint8) if flag is None else flag.astype(np.uint8)
    c2w = np.tile(np.eye(4), (S, 1, 1))
    c2w[:, 0, 3] = 0.1 * np.arange(1, S + 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, dynamic_score=score, dyn_mask_stage1=flag, dyn_mask_refined=flag, dyn_threshold=0.5,
                        extrinsic=np.linalg.inv(c2w)[:, :3, :4].astype(np.float32), gt_c2w=c2w,
                        depth=np.ones((S, VH, VW), np.float32), condition=condition, scene=scene, split=split,
                        frame_names=np.array([f"{i:04d}" for i in range(1, S + 1)]), runtime_s=1.0,
                        **(extra or {}))


# ----------------------------------------------------------------------------- names
def test_study_conditions_and_names():
    sw, te, pa = (ss.study_conditions(s) for s in ("sweep", "temporal", "patch"))
    assert len(sw) == 30 and len(te) == 12 and len(pa) == 12
    assert sw[0]["condition"] == "static__motion_blur_1"
    assert te[0]["condition"] == "static__motion_blur_3__frame10" and te[0]["frame"] == 10
    assert pa[-1]["condition"] == "static__jpeg_5__patch" and pa[-1]["frame"] is None
    for c in sw + te + pa:
        assert ss.parse_static_condition(c["condition"]) == {k: c[k] for k in
                                                             ("condition", "type", "severity", "mode", "frame")}
    assert not ss.is_static_synth("dynamic__haze_3") and not ss.is_static_synth("lowlight")
    assert ss.sequence_name("Akikaze", "static__haze_3") == "Akikaze__static__haze_3"
    assert ss.split_sequence_name("Akikaze__static__haze_3__patch") == ("Akikaze", "static__haze_3__patch")
    assert ss.clean_ref_name("lowlight", "Akikaze") == "lowlight__Akikaze__val"
    # the held-out split sees the op: synthetic haze is an unseen type
    from eval.run_mask_eval import split_columns
    assert split_columns("realx3d", "Akikaze", "static__haze_3__patch")["unseen_type"] is True
    assert split_columns("realx3d", "Akikaze", "static__jpeg_3")["unseen_type"] is False


def test_list_conditions_cli(capsys):
    from scripts import make_degraded_static as mds
    conds = mds.main(["--list_conditions", "--studies", "sweep", "temporal", "patch"])
    assert len(conds) == 54 and len({c["condition"] for c in conds}) == 54
    assert len(capsys.readouterr().out.split()) == 54


def test_source_condition_and_scenes(world):
    assert ss.static_scenes(world["root"]) == ["Akikaze"]
    assert ss.pick_source_condition(world["root"], "Akikaze") == "lowlight"
    assert ss.pick_source_condition(world["root"], "Akikaze", priority=("smoke",)) == "smoke"
    # with a cache root, a source needs its clean reference cache
    assert ss.pick_source_condition(world["root"], "Akikaze", cache_root=world["cache"]) is None
    fake_cache(ss.clean_ref_path(world["cache"], "vggt4d", "smoke", "Akikaze"), condition="smoke")
    assert ss.pick_source_condition(world["root"], "Akikaze", cache_root=world["cache"]) == "smoke"


# ----------------------------------------------------------------------------- degraded frames
def test_make_degraded_static_writes_folders(world):
    from scripts import make_degraded_static as mds
    fake_cache(ss.clean_ref_path(world["cache"], "vggt4d", "lowlight", "Akikaze"))
    mds.main(["--paths", world["cfg"], "--conditions", "static__jpeg_5", "static__haze_3",
              "static__defocus_blur_5__patch", "static__gaussian_noise_5__frame10"])
    d = condition_dir(world["cache"], ss.DATASET, "Akikaze", "static__defocus_blur_5__patch")
    with open(os.path.join(d, PARAMS_FILE)) as fh:
        p = json.load(fh)
    assert p["source_condition"] == "lowlight" and p["source_split"] == "val" and p["base"] == "static"
    assert p["dataset"] == ss.DATASET and len(p["frame_names"]) == N_FRAMES and p["mode"] == "patch"
    with np.load(os.path.join(d, MASK_FILE)) as z:
        m, mv = z["mask"], z["mask_vggt"]
    assert m.shape == (N_FRAMES, H, W) and mv.shape == (N_FRAMES, VH, VW)
    assert 0.03 < m.mean() < 0.1 and m.all(0).sum() == m[0].sum()        # same patch on every frame
    clean = np.asarray(Image.open(os.path.join(world["root"], "data_4", "lowlight", "Akikaze", "val", "0001.JPG")))
    deg = np.asarray(Image.open(os.path.join(d, "0001.png")))
    assert np.array_equal(deg[~m[0]], clean[~m[0]]) and not np.array_equal(deg[m[0]], clean[m[0]])
    # haze used the laser GT depth; frame mode only touched frame 10
    hz = condition_dir(world["cache"], ss.DATASET, "Akikaze", "static__haze_3")
    with open(os.path.join(hz, PARAMS_FILE)) as fh:
        assert json.load(fh)["haze_depth"] == "laser_gt"
    fr = condition_dir(world["cache"], ss.DATASET, "Akikaze", "static__gaussian_noise_5__frame10")
    with np.load(os.path.join(fr, MASK_FILE)) as z:
        assert z["mask"].reshape(N_FRAMES, -1).all(1).tolist() == [i == 10 for i in range(N_FRAMES)]
    # second run: nothing to do
    mds.main(["--paths", world["cfg"], "--conditions", "static__jpeg_5"])


def test_make_degraded_static_reference_mismatch(world, capsys):
    from scripts import make_degraded_static as mds
    fake_cache(ss.clean_ref_path(world["cache"], "vggt4d", "lowlight", "Akikaze"), S=5)
    with pytest.raises(SystemExit):
        mds.main(["--paths", world["cfg"], "--conditions", "static__jpeg_5"])
    assert "differ" in capsys.readouterr().out


# ----------------------------------------------------------------------------- caching (fake model)
def test_cache_static_synth_with_fake_model(world, monkeypatch):
    from run import cache_static_synth as css
    from scripts import make_degraded_static as mds
    fake_cache(ss.clean_ref_path(world["cache"], "vggt4d", "lowlight", "Akikaze"))
    mds.main(["--paths", world["cfg"], "--conditions", "static__jpeg_5"])
    seen = {}

    def fake_run(self, seq, gt):
        seen["paths"] = list(seq.image_paths)
        return {"dynamic_score": np.zeros((len(seq), VH, VW), np.float16),
                "dyn_mask_stage1": np.zeros((len(seq), VH, VW), np.uint8)}
    monkeypatch.setattr(css.Runner, "run", fake_run)
    monkeypatch.setattr(css.Runner, "cache_version", lambda self: 2)
    monkeypatch.setattr(css.Runner, "is_current", lambda self, p: os.path.exists(p))
    css.main(["--paths", world["cfg"], "--model", "vggt4d", "--conditions", "static__jpeg_5"])
    assert all(p.endswith(".png") and "static__jpeg_5" in p for p in seen["paths"])
    out = ss.synth_cache_path(world["cache"], "vggt4d", "Akikaze", "static__jpeg_5")
    with np.load(out) as z:
        assert str(z["condition"]) == "static__jpeg_5" and str(z["source_condition"]) == "lowlight"
        assert str(z["dataset"]) == ss.DATASET and str(z["split"]) == "val"
        assert json.loads(str(z["degrade_params"]))["type"] == "jpeg"
        assert z["gt_c2w"].shape == (N_FRAMES, 4, 4)
    assert ss.synth_cache_files(world["cache"], "vggt4d", "static__jpeg_5") == [out]
    # missing degraded folder -> PROBLEM + non-zero exit, after the other jobs
    with pytest.raises(SystemExit):
        css.main(["--paths", world["cfg"], "--model", "vggt4d", "--conditions", "static__haze_3"])


def test_realx3d_eval_synth_columns(world):
    from eval import run_realx3d_eval as ev
    p = ss.synth_cache_path(world["cache"], "vggt4d", "Akikaze", "static__jpeg_5__patch")
    fake_cache(p, condition="static__jpeg_5__patch", extra={"source_condition": "lowlight",
                                                           "world_points": np.zeros((N_FRAMES, VH, VW, 3)),
                                                           "world_points_conf": np.ones((N_FRAMES, VH, VW))})
    args = types.SimpleNamespace(no_geometry=True, dyn_thresh=0.5)
    row = ev.evaluate_one(p, world["root"], args, {})
    assert row["synth_type"] == "jpeg" and row["synth_severity"] == 5 and row["synth_mode"] == "patch"
    assert row["source_condition"] == "lowlight" and row["ATE"] < 1e-6 and "depth_AbsRel" in row


# ----------------------------------------------------------------------------- analysis
def write_eval_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def test_degradation_study_end_to_end(world, tmp_path):
    from scripts import degradation_study as dstudy
    cache = world["cache"]
    rng = np.random.default_rng(1)
    S = N_FRAMES
    # clean references (VGGT4D) + real degraded capture: degraded flags 30 % of pixels, clean nothing
    ref = ss.clean_ref_path(cache, "vggt4d", "lowlight", "Akikaze")
    fake_cache(ref, rng=rng)
    flag30 = rng.random((S, VH, VW)) < 0.3
    fake_cache(ref.replace("__val", "__train"), flag=flag30, split="train",
               score=(rng.random((S, VH, VW)) * 0.3 + 0.5).astype(np.float16), rng=rng)
    # sweep: severity s flags s * 10 %
    for s in (1, 3, 5):
        fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", f"static__jpeg_{s}"),
                   flag=rng.random((S, VH, VW)) < 0.1 * s, condition=f"static__jpeg_{s}",
                   extra={"source_condition": "lowlight"}, rng=rng)
    # temporal: only frame 10 flagged everywhere
    ft = np.zeros((S, VH, VW), bool)
    ft[10] = True
    fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", "static__jpeg_3__frame10"), flag=ft,
               condition="static__jpeg_3__frame10", extra={"source_condition": "lowlight"}, rng=rng)
    # patch: flags exactly the patch; score high inside it
    region = np.zeros((S, VH, VW), bool)
    region[:, 150:250, 200:320] = True
    d = condition_dir(cache, ss.DATASET, "Akikaze", "static__jpeg_5__patch")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, MASK_FILE), mask_vggt=region)
    score = (rng.random((S, VH, VW)) * 0.3 + 0.6 * region).astype(np.float16)
    fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", "static__jpeg_5__patch"), flag=region, score=score,
               condition="static__jpeg_5__patch", extra={"source_condition": "lowlight"}, rng=rng)
    # eval CSVs for the geometry sections
    res = os.path.join(cache, "results")
    write_eval_csv(os.path.join(res, "realx3d_vggt4d.csv"), [
        {"condition": "lowlight", "scene": "Akikaze", "split": "val", "ATE": 0.01, "AUC@30": 0.9, "depth_AbsRel": 0.05},
        {"condition": "lowlight", "scene": "Akikaze", "split": "train", "ATE": 0.03, "AUC@30": 0.7, "depth_AbsRel": 0.10}])
    write_eval_csv(os.path.join(res, "realx3d_synth_vggt4d.csv"), [
        {"condition": f"static__jpeg_{s}", "scene": "Akikaze", "split": "val", "source_condition": "lowlight",
         "synth_type": "jpeg", "synth_severity": s, "synth_mode": "all", "ATE": 0.01 * (1 + s),
         "depth_AbsRel": 0.05 + 0.01 * s} for s in (1, 3, 5)])
    out = str(tmp_path / "study")
    from data import splits
    part = splits.partition("realx3d", "Akikaze")
    extra = [] if part == "train" else ["--include_heldout"]
    dstudy.main(["--paths", world["cfg"], "--specs", "vggt4d:dyn_mask_stage1", "vggt4d:dynamic_score@0.45",
                 "--geom_models", "vggt4d", "--out_dir", out, "--rank_pixels", "20000"] + extra)

    g = {r["metric"]: r for r in read_csv(os.path.join(out, "real_geometry.csv"))}
    assert float(g["ATE"]["delta"]) == pytest.approx(0.02) and g["ATE"]["worse"] == "True"
    assert g["AUC@30"]["worse"] == "True"                     # higher is better: 0.9 -> 0.7 is worse

    rm = {r["score_key"]: r for r in read_csv(os.path.join(out, "real_masks.csv"))}
    assert float(rm["dyn_mask_stage1"]["fpr_clean"]) == 0
    assert float(rm["dyn_mask_stage1"]["fpr_deg"]) == pytest.approx(0.3, abs=0.01)
    assert float(rm["dynamic_score"]["shift_auroc"]) > 0.99     # every degraded score above every clean one
    assert rm["dyn_mask_stage1"]["shift_auroc"] == "nan"         # binary: no ranking

    sw = [r for r in read_csv(os.path.join(out, "sweep_masks_summary.csv")) if r["score_key"] == "dyn_mask_stage1"]
    fprs = {int(r["severity"]): float(r["fpr_mean"]) for r in sw}
    assert fprs[0] == 0 and fprs[1] == pytest.approx(0.1, abs=0.01) and fprs[5] == pytest.approx(0.5, abs=0.01)
    assert os.path.exists(os.path.join(out, "figures", "sweep_fpr.png"))
    geo = [r for r in read_csv(os.path.join(out, "sweep_geometry_summary.csv")) if r["metric"] == "ATE"]
    assert {int(r["severity"]): float(r["value_median"]) for r in geo} == pytest.approx(
        {0: 0.01, 1: 0.02, 3: 0.04, 5: 0.06})

    t = [r for r in read_csv(os.path.join(out, "temporal_masks.csv")) if r["score_key"] == "dyn_mask_stage1"][0]
    assert float(t["fpr_frame"]) == 1 and float(t["fpr_others"]) == 0 and float(t["spill_fpr_others"]) == 0
    assert float(t["all_fpr_frame"]) == pytest.approx(0.3, abs=0.02)          # static__jpeg_3, every frame
    assert os.path.exists(os.path.join(out, "temporal_pose.csv"))

    p = {r["score_key"]: r for r in read_csv(os.path.join(out, "patch.csv"))}
    assert float(p["dyn_mask_stage1"]["iou_fp_patch"]) == 1 and float(p["dyn_mask_stage1"]["fpr_out"]) == 0
    assert float(p["dyn_mask_stage1"]["frac_fp_in_patch"]) == 1
    assert float(p["dyn_mask_stage1"]["iou_fp_patch_ref"]) == 0
    assert float(p["dynamic_score"]["patch_auroc"]) > 0.99
    assert float(p["dynamic_score"]["patch_auroc_ref"]) == pytest.approx(0.5, abs=0.05)
    assert float(p["dynamic_score"]["iou_fp_patch"]) > 0.9                     # 0.45 threshold ~ the patch


def test_degradation_study_without_inputs(world, tmp_path, capsys):
    from scripts import degradation_study as dstudy
    dstudy.main(["--paths", world["cfg"], "--out_dir", str(tmp_path / "o"), "--specs", "vggt4d:dyn_mask_stage1"])
    out = capsys.readouterr().out
    assert "no clean/degraded RealX3D cache pairs" in out and "no patch caches" in out
    with pytest.raises(ValueError):
        dstudy.Spec("vggt4d", {"cache_root": world["cache"]}, {})


@pytest.mark.parametrize("key", ["vggt4d_global", "easi3r_global"])
def test_spec_loads_the_fitted_scale_of_every_scaled_key(world, monkeypatch, key):
    """Every key eval.mask_scores.needs_scale names gets its scale (not only easi3r_global)."""
    from eval import mask_scores
    from scripts import degradation_study as dstudy
    model = key.split("_")[0]
    cfg = {"cache_root": world["cache"]}
    monkeypatch.setattr(mask_scores, "prepare_score", lambda *a, **k: None)          # no fitted scale
    s = dstudy.Spec(f"{model}:{key}", cfg, {})
    assert s.prepared is None and s.skip and key in s.skip
    monkeypatch.setattr(mask_scores, "prepare_score", lambda *a, **k: {"scale": 1})  # fitted
    s = dstudy.Spec(f"{model}:{key}", cfg, {})
    assert s.prepared == {"scale": 1} and s.skip is None
