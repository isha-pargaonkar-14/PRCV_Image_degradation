"""
Tests for eval/run_dynamic_eval.py on tiny synthetic Sintel / TUM trees and caches (no GPU, no data).

Usage:
    python -m pytest tests/test_run_dynamic_eval.py -q
"""
import csv
import math
import os

import numpy as np
import pytest
import yaml

from data import sintel, tum
from data.sintel_masks import gt_dynamic_masks
from eval import run_dynamic_eval
from eval.run_realx3d_eval import vggt_like_resize
from tests.fixtures import make_sintel, make_tum, rand_rot
from tests.sintel_motion_fixture import COLS, ROWS, make_sintel_motion

SINTEL_HW = (224, 518)      # 64x28 fixture frames after VGGT's resize
TUM_HW = (392, 518)         # 64x48


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
           "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def read_rows(path):
    with open(path) as fh:
        return {r["scene"]: r for r in csv.DictReader(fh)}


def sim3_w2c(c2w_gt, seed=0):
    """GT c2w (S,4,4) -> (S,3,4) w2c of the same trajectory in another Sim(3) frame (exact poses)."""
    rng = np.random.default_rng(seed)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = 0.3 * rand_rot(rng), rng.normal(size=3)       # world_pred = M @ world_gt
    c2w = M @ c2w_gt
    c2w[:, :3, :3] /= 0.3                                                # rotations stay orthonormal
    return np.linalg.inv(c2w)[:, :3, :4]


def gt_stack(load, paths, hw):
    return np.stack([vggt_like_resize(load(p), hw) for p in paths])     # (S, H, W)


def write_cache(cfg, model, dataset, name, **fields):
    d = f"{cfg['cache_root']}/{model}/{dataset}"
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(f"{d}/{name}.npz", **fields)


# ----------------------------------------------------------------------------- pose + depth
def test_sintel_exact_poses_and_scaled_depth(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_sintel(cfg["sintel_root"], n=12)                                # random poses + depth in [1, 10)
    seq = sintel.load_sequence(cfg["sintel_root"], "alley_2", max_frames=6)
    gt = gt_stack(sintel.load_gt_depth, seq.depth_paths, SINTEL_HW)
    assert (gt == 0).any() and (gt > 5).any()                            # invalid pixels + far pixels exist
    pred = 3.7 * gt + (gt == 0) * 50.0                                   # scaled; junk where GT invalid
    pred_far_wrong = np.where(gt >= 5, 0.1 * pred, pred)                 # wrong only beyond a 5-unit cap
    base = dict(extrinsic=sim3_w2c(seq.c2w), gt_c2w=seq.c2w, frame_names=np.array(seq.frame_names),
                scene="alley_2", condition="dynamic", split="training", runtime_s=1.0)
    write_cache(cfg, "vggt", "sintel", "alley_2", depth=pred.astype(np.float32), **base)
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")["alley_2"]
    assert float(r["ATE"]) < 1e-6 and float(r["RPE_rot_deg"]) < 1e-3
    assert float(r["RRA@15"]) == 1.0 and float(r["RTA@15"]) == 1.0 and float(r["AUC@30"]) == 1.0
    assert float(r["sim3_scale"]) == pytest.approx(1 / 0.3)
    assert float(r["depth_AbsRel"]) < 1e-6 and float(r["depth_delta<1.25"]) == 1.0
    assert float(r["max_depth"]) == run_dynamic_eval.DEFAULT_MAX_DEPTH["sintel"]
    assert r["status"].startswith("motion:")                             # no flow/ in this fixture: reported

    write_cache(cfg, "vggt", "sintel", "alley_2", depth=pred_far_wrong.astype(np.float32), **base)
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel", "--max_depth", "5"])
    assert float(read_rows(tmp_path / "cache/results/dynamic_sintel_vggt.csv")["alley_2"]["depth_AbsRel"]) < 1e-6
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel", "--max_depth", "0"])   # no cap
    r = read_rows(tmp_path / "cache/results/dynamic_sintel_vggt.csv")["alley_2"]
    assert float(r["depth_AbsRel"]) > 0.05 and math.isnan(float(r["max_depth"]))


def test_tum_exact_poses_and_scaled_depth(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_tum(cfg["tum_root"], n_rgb=120)
    seq = tum.load_sequence(cfg["tum_root"], "fr3_walking_xyz", num_frames=20, stride=3, start=7)
    gt = gt_stack(tum.load_gt_depth, seq.depth_paths, TUM_HW)          # window not at 0: lookup by name
    write_cache(cfg, "vggt", "tum", "fr3_walking_xyz", extrinsic=sim3_w2c(seq.c2w), gt_c2w=seq.c2w,
                depth=(0.25 * gt).astype(np.float32), frame_names=np.array(seq.frame_names),
                scene="fr3_walking_xyz", condition="dynamic", max_dt=0.02, stride=3, runtime_s=1.0)
    run_dynamic_eval.main(["--paths", paths, "--datasets", "tum"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_tum_vggt.csv")["fr3_walking_xyz"]
    assert r["status"] == "ok" and float(r["max_depth"]) == run_dynamic_eval.DEFAULT_MAX_DEPTH["tum"]
    assert float(r["ATE"]) < 1e-6 and float(r["AUC@30"]) == 1.0
    assert float(r["depth_AbsRel"]) < 1e-6 and float(r["depth_valid_frac"]) == 1.0
    assert "dyn_frac" not in r and "depth_static_AbsRel" not in r       # motion breakdown is Sintel-only


# ----------------------------------------------------------------------------- motion breakdown
def motion_cache(cfg, model="vggt", **extra):
    """Sintel scene with a moving square; pred depth exact on static pixels, 2x on GT-dynamic ones."""
    names = make_sintel_motion(cfg["sintel_root"], n=5, static_frames=(2,))
    dyn, valid = gt_dynamic_masks(cfg["sintel_root"], "alley_2", names, SINTEL_HW)
    seq = sintel.load_sequence(cfg["sintel_root"], "alley_2", max_frames=None)
    gt = gt_stack(sintel.load_gt_depth, seq.depth_paths, SINTEL_HW)
    pred = np.where(dyn, 2.0 * gt, gt).astype(np.float32)
    write_cache(cfg, model, "sintel", "alley_2", extrinsic=np.linalg.inv(seq.c2w)[:, :3, :4], gt_c2w=seq.c2w,
                depth=pred, frame_names=np.array(names), scene="alley_2", condition="dynamic", **extra)
    return names, dyn, valid, gt


def test_static_dynamic_split_uses_gt_dynamic_pixels(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names, dyn, valid, _ = motion_cache(cfg)
    assert dyn.any() and (valid & ~dyn).any() and not valid[-1].any()   # last frame: no GT label
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")["alley_2"]
    assert r["status"] == "ok" and r["gt_mask_source"] == "computed"
    assert float(r["depth_static_AbsRel"]) < 1e-6                        # median scale = 1 (mostly static)
    assert float(r["depth_dynamic_AbsRel"]) == pytest.approx(1.0)        # 2x everywhere it's dynamic
    assert float(r["depth_dynamic_delta<1.25"]) == 0.0
    assert int(r["depth_dynamic_n"]) == dyn.sum() and int(r["depth_static_n"]) == (valid & ~dyn).sum()
    assert float(r["dyn_frac"]) == pytest.approx(dyn.sum() / valid.sum())
    # the square covers ROWS x COLS of the native 64x28 frame on the 3 moving frames (0, 1, 3)
    native_frac = 3 * (ROWS.stop - ROWS.start) * (COLS.stop - COLS.start) / (4 * 64 * 28)
    assert float(r["dyn_frac"]) == pytest.approx(native_frac, rel=0.1)


def test_precomputed_gt_masks_are_used_when_they_match(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names, dyn, valid, _ = motion_cache(cfg)
    other = np.zeros_like(dyn)
    other[:, :100] = True                                                # a different "dynamic" region
    d = os.path.join(cfg["cache_root"], "gt_masks", "sintel")
    os.makedirs(d)
    np.savez_compressed(f"{d}/alley_2.npz", dynamic=other, valid=np.ones_like(dyn), frame_names=np.array(names))
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")["alley_2"]
    assert r["gt_mask_source"] == "gt_masks_npz"
    assert float(r["dyn_frac"]) == pytest.approx(other.mean())
    assert int(r["depth_dynamic_n"]) == other.sum()

    np.savez_compressed(f"{d}/alley_2.npz", dynamic=other[:2], valid=np.ones_like(dyn[:2]),
                        frame_names=np.array(names[:2]))                 # stale file: other frames
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")["alley_2"]
    assert r["gt_mask_source"] == "computed" and float(r["dyn_frac"]) == pytest.approx(dyn.sum() / valid.sum())


def test_split_helper_counts_pixels():
    gt = np.full((1, 2, 3), 2.0)
    pred = gt.copy()
    pred[0, 0, 0] = 3.0                                                  # the one dynamic pixel is off by 50%
    dyn = np.zeros((1, 2, 3), bool)
    dyn[0, 0, 0] = True
    valid = np.ones_like(dyn)
    valid[0, 1, 2] = False                                               # unlabelled: in neither split
    out = run_dynamic_eval.split_depth_metrics(pred, gt, dyn, valid, max_depth=None)
    assert out["depth_static_n"] == 4 and out["depth_dynamic_n"] == 1
    assert out["depth_static_AbsRel"] == 0.0 and out["depth_dynamic_AbsRel"] == pytest.approx(0.5)
    out = run_dynamic_eval.split_depth_metrics(pred, gt, np.zeros_like(dyn), valid, max_depth=None)
    assert out["depth_dynamic_n"] == 0 and math.isnan(out["depth_dynamic_AbsRel"])


# ----------------------------------------------------------------------------- VGGT4D + missing fields
def test_vggt4d_stage1_pose_metrics(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_sintel_motion(cfg["sintel_root"], n=5)
    seq = sintel.load_sequence(cfg["sintel_root"], "alley_2", max_frames=None)
    stage1 = np.linalg.inv(seq.c2w)
    stage1[:, 0, 3] += np.arange(5) ** 2 * 0.3                           # worse poses before masking
    motion_cache(cfg, model="vggt4d", extrinsic_stage1=stage1[:, :3, :4])
    run_dynamic_eval.main(["--paths", paths, "--model", "vggt4d", "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt4d.csv")["alley_2"]
    assert r["status"] == "ok" and float(r["ATE"]) < 1e-6 and float(r["stage1_ATE"]) > 1e-3


def test_missing_fields_are_reported_not_fatal(tmp_path, capsys):
    paths, cfg = write_paths(tmp_path)
    names, *_ = motion_cache(cfg, model="vggt4d")                        # full cache, but no extrinsic_stage1
    write_cache(cfg, "vggt4d", "sintel", "no_pose", depth=np.ones((2, *SINTEL_HW), np.float32),
                frame_names=np.array(names[:2]), scene="no_such_scene", condition="dynamic")
    write_cache(cfg, "vggt4d", "sintel", "bare", scene="bare")
    (tmp_path / "cache" / "vggt4d" / "sintel" / "broken.npz").write_bytes(b"not a zip")
    run_dynamic_eval.main(["--paths", paths, "--model", "vggt4d", "--datasets", "sintel", "tum"])

    rows = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt4d.csv")
    assert set(rows) == {"alley_2", "no_such_scene", "bare", "broken"}
    ok = rows["alley_2"]
    assert ok["status"].startswith("stage1: ") and "extrinsic_stage1" in ok["status"]
    assert float(ok["depth_static_AbsRel"]) < 1e-6                       # other blocks still ran
    assert "pose: " in rows["no_such_scene"]["status"] and "depth: " in rows["no_such_scene"]["status"]
    bare = rows["bare"]["status"]
    assert all(f"{b}: " in bare for b in ("pose", "stage1", "depth", "motion"))
    assert rows["broken"]["status"].startswith("FAILED")
    out = capsys.readouterr().out
    assert "tum: 0 cached sequences" in out                              # empty dataset: still a (header-less) csv
    assert (tmp_path / "cache" / "results" / "dynamic_tum_vggt4d.csv").exists()
