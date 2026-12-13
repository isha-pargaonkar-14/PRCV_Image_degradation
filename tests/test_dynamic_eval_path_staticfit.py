"""
Tests for eval/run_dynamic_eval.py's degenerate-pose columns (gt_path_length, gt_rot_total_deg, ate_rel,
pose_degenerate) and the static-pixel-scale depth variant (depth_staticfit_*), on synthetic data.

Usage:
    python -m pytest tests/test_dynamic_eval_path_staticfit.py -q
"""
import csv
import math

import numpy as np
import pytest

from eval import run_dynamic_eval as rde
from tests.sintel_motion_fixture import make_sintel_motion
from tests.test_run_dynamic_eval import SINTEL_HW, motion_cache, read_rows, write_cache, write_paths


def rot_z(deg):
    a = np.deg2rad(deg)
    R = np.eye(3)
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R


def trajectory(steps, deg_per_step):
    c2w = np.tile(np.eye(4), (len(steps) + 1, 1, 1))
    for i in range(1, len(c2w)):
        c2w[i, :3, :3] = c2w[i - 1, :3, :3] @ rot_z(deg_per_step)
        c2w[i, :3, 3] = c2w[i - 1, :3, 3] + steps[i - 1]
    return c2w


def test_gt_path_stats():
    c2w = trajectory([[0.3, 0, 0], [0, 0.4, 0], [0, 0, 0.5]], 10.0)
    st = rde.gt_path_stats(c2w)
    assert st["gt_path_length"] == pytest.approx(1.2)
    assert st["gt_rot_total_deg"] == pytest.approx(30.0)
    st = rde.gt_path_stats(np.tile(np.eye(4), (5, 1, 1)))
    assert st == {"gt_path_length": 0.0, "gt_rot_total_deg": 0.0}


def test_is_pose_degenerate_either_threshold():
    assert rde.is_pose_degenerate(0.05, 30.0, 0.1, 0.0)          # short path
    assert not rde.is_pose_degenerate(2.0, 0.0, 0.1, 0.0)        # pure translation: fine by default
    assert rde.is_pose_degenerate(2.0, 0.5, 0.1, 1.0)            # rotation test switched on
    assert not rde.is_pose_degenerate(2.0, 5.0, 0.1, 1.0)


def test_staticfit_scale_ignores_a_large_moving_object():
    rng = np.random.default_rng(0)
    gt = rng.uniform(2, 10, size=(2, 20, 30))
    dyn = np.zeros(gt.shape, bool)
    dyn[:, :, :18] = True                                        # 60% of every frame is a moving object
    valid = np.ones(gt.shape, bool)
    pred = np.where(dyn, 3.0 * gt, gt) * 0.5                     # global scale 0.5; object depth 3x off
    out = rde.staticfit_depth_metrics(pred, gt, dyn, valid, max_depth=None)
    assert out["depth_scale_staticfit"] == pytest.approx(2.0)
    assert out["depth_staticfit_static_AbsRel"] == pytest.approx(0.0, abs=1e-12)
    assert out["depth_staticfit_dynamic_AbsRel"] == pytest.approx(2.0)
    assert out["depth_staticfit_static_delta<1.25"] == 1.0 and out["depth_staticfit_dynamic_delta<1.25"] == 0.0
    # the all-pixel median lands on the object, so the old split makes the static pixels look bad
    old = rde.split_depth_metrics(pred, gt, dyn, valid, None)
    assert old["depth_static_AbsRel"] > 0.4
    assert out["depth_scale_all"] < out["depth_scale_staticfit"] and out["depth_scale_ratio"] > 1.5
    # unlabelled pixels never enter the fit
    v2 = valid.copy()
    v2[:, :, 18:24] = False
    out2 = rde.staticfit_depth_metrics(np.where(v2, pred, 100.0), gt, dyn, v2, None)
    assert out2["depth_scale_staticfit"] == pytest.approx(2.0)


def test_staticfit_without_static_pixels_is_nan():
    gt = np.full((1, 4, 4), 5.0)
    out = rde.staticfit_depth_metrics(gt.copy(), gt, np.ones(gt.shape, bool), np.ones(gt.shape, bool), None)
    assert math.isnan(out["depth_scale_staticfit"]) and math.isnan(out["depth_staticfit_AbsRel"])
    assert out["depth_scale_all"] == pytest.approx(1.0)


def header(path):
    with open(path) as fh:
        return next(csv.reader(fh))


OLD_SINTEL_ORDER = ["dataset", "model", "scene", "condition", "n_frames", "runtime_s", "max_depth", "ATE",
                    "RPE_trans", "RPE_rot_deg", "RRA@15", "RTA@15", "AUC@30", "sim3_scale", "depth_AbsRel",
                    "depth_delta<1.25", "depth_RMSE", "depth_valid_frac", "gt_mask_source", "dyn_frac",
                    "gt_mask_valid_frac", "depth_static_n", "depth_static_AbsRel", "depth_static_delta<1.25",
                    "depth_dynamic_n", "depth_dynamic_AbsRel", "depth_dynamic_delta<1.25", "status"]


def test_sintel_columns_appended_and_values(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names, dyn, valid, gt = motion_cache(cfg)                   # camera dollies 0.5 / frame, no rotation
    rde.main(["--paths", paths, "--datasets", "sintel"])
    out = tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv"
    cols = header(out)
    n_old = len(OLD_SINTEL_ORDER)
    assert cols[:n_old] == OLD_SINTEL_ORDER                      # existing columns unchanged, in order
    assert cols[-2:] == ["partition", "unseen_type"]
    new = cols[n_old:-2]
    assert new[:6] == ["gt_path_length", "gt_rot_total_deg", "ate_rel", "pose_degenerate",
                       "min_path_length", "min_rot_deg"]
    assert "depth_staticfit_static_AbsRel" in new and "depth_scale_ratio" in new
    r = read_rows(out)["alley_2"]
    assert r["status"] == "ok"
    assert float(r["gt_path_length"]) == pytest.approx(2.0) and float(r["gt_rot_total_deg"]) == pytest.approx(0)
    assert r["pose_degenerate"] == "False"                       # pure translation is not degenerate
    assert float(r["ate_rel"]) == pytest.approx(float(r["ATE"]) / 2.0)
    # pred = GT on static pixels, 2x on dynamic: the static-pixel fit gets scale 1 exactly
    assert float(r["depth_scale_staticfit"]) == pytest.approx(1.0)
    assert float(r["depth_staticfit_static_AbsRel"]) < 1e-6
    assert float(r["depth_staticfit_dynamic_AbsRel"]) == pytest.approx(1.0)

    rde.main(["--paths", paths, "--datasets", "sintel", "--min_rot_deg", "1"])
    assert read_rows(out)["alley_2"]["pose_degenerate"] == "True"
    rde.main(["--paths", paths, "--datasets", "sintel", "--min_path_length", "3"])
    r = read_rows(out)["alley_2"]
    assert r["pose_degenerate"] == "True" and float(r["min_path_length"]) == 3.0


def test_still_camera_is_degenerate_and_vggt4d_stage1(tmp_path):
    from data import sintel
    paths, cfg = write_paths(tmp_path)
    names = make_sintel_motion(cfg["sintel_root"], scene="ambush_2", n=5, tx=0.0)    # camera never moves
    seq = sintel.load_sequence(cfg["sintel_root"], "ambush_2", max_frames=None)
    pred = np.ones((5, *SINTEL_HW), np.float32)
    w2c = np.linalg.inv(seq.c2w)[:, :3, :4]
    write_cache(cfg, "vggt4d", "sintel", "ambush_2", extrinsic=w2c, extrinsic_stage1=w2c, gt_c2w=seq.c2w,
                depth=pred, frame_names=np.array(names), scene="ambush_2", condition="dynamic")
    rde.main(["--paths", paths, "--model", "vggt4d", "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt4d.csv")["ambush_2"]
    assert float(r["gt_path_length"]) == 0.0 and r["pose_degenerate"] == "True"
    assert r["ate_rel"] == "nan" and r["stage1_ate_rel"] == "nan"


def test_missing_gt_pose_reports_pose_path(tmp_path):
    paths, cfg = write_paths(tmp_path)
    write_cache(cfg, "vggt", "sintel", "nopose", scene="nopose", condition="dynamic",
                depth=np.ones((2, *SINTEL_HW), np.float32), frame_names=np.array(["a", "b"]))
    rde.main(["--paths", paths, "--datasets", "sintel"])
    r = read_rows(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")["nopose"]
    assert "pose_path:" in r["status"] and "gt_c2w" in r["status"] and r.get("pose_degenerate", "") == ""
