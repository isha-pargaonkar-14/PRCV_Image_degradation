"""
Tests for the co-moving GT mask and per-scene motion stats in data/sintel_masks.py (synthetic Sintel trees).

Usage:
    python -m pytest tests/test_sintel_comoving.py -q
"""
import csv
import math
import os

import numpy as np
import pytest
import yaml

from data import sintel_masks as sm
from eval.run_realx3d_eval import vggt_like_resize
from tests.sintel_motion_fixture import COLS, DEPTH, F, H, ROWS, TX, W, make_sintel_motion

OUT_HW = (224, 518)
RIGID_DU = -F * TX / DEPTH          # -3 px: the camera-only flow of every pixel in the fixture


def square():
    m = np.zeros((H, W), bool)
    m[ROWS, COLS] = True
    return m


def test_object_moving_with_camera_is_comoving(tmp_path):
    # the square's extra flow cancels the camera's: GT flow 0 there, rigid flow 3 px
    names = make_sintel_motion(str(tmp_path), n=3, obj_du=-RIGID_DU)
    dyn, valid, como = sm.frame_motion_masks(str(tmp_path), "alley_2", names[0], names[1])
    assert valid.all()
    np.testing.assert_array_equal(dyn, square())
    np.testing.assert_array_equal(como, square())


@pytest.mark.parametrize("obj_du, tx", [(4.0, TX),      # GT flow +1 px: not "< 1 px"
                                        (-4.0, TX),     # moves against the camera: large flow
                                        (4.0, 0.0)])    # static camera: rigid flow 0
def test_other_motion_is_dynamic_but_not_comoving(tmp_path, obj_du, tx):
    names = make_sintel_motion(str(tmp_path), n=3, obj_du=obj_du, tx=tx)
    dyn, _, como = sm.frame_motion_masks(str(tmp_path), "alley_2", names[0], names[1])
    np.testing.assert_array_equal(dyn, square())
    assert not como.any()


def test_comoving_thresholds_are_configurable(tmp_path):
    names = make_sintel_motion(str(tmp_path), n=3, obj_du=4.0)     # square: flow 1 px, rigid 3 px
    _, _, como = sm.frame_motion_masks(str(tmp_path), "alley_2", names[0], names[1], comoving_flow_thresh=1.5)
    np.testing.assert_array_equal(como, square())
    _, _, como = sm.frame_motion_masks(str(tmp_path), "alley_2", names[0], names[1],
                                       comoving_flow_thresh=1.5, comoving_rigid_thresh=3.5)
    assert not como.any()


def test_native_comoving_mask_is_subset_of_dynamic():
    flow = np.zeros((2, 3, 2))
    rflow = np.full((2, 3, 2), 5.0)
    dyn = np.array([[True, False, True], [False, False, False]])
    np.testing.assert_array_equal(sm.native_comoving_mask(flow, rflow, dyn), dyn)


def test_gt_motion_masks_at_vggt_res(tmp_path):
    names = make_sintel_motion(str(tmp_path), n=5, obj_du=-RIGID_DU, static_frames=(1,))
    m = sm.gt_motion_masks(str(tmp_path), "alley_2", names, OUT_HW)
    assert set(m) == {"dynamic", "valid", "comoving"}
    assert all(v.shape == (5, *OUT_HW) and v.dtype == bool for v in m.values())
    exp = vggt_like_resize(square().astype(np.uint8), OUT_HW) > 0
    np.testing.assert_array_equal(m["comoving"][0], exp)
    assert not m["comoving"][1].any() and not m["dynamic"][1].any()     # static_frames: square still
    assert not m["comoving"][-1].any() and not m["valid"][-1].any()     # last frame: no flow
    assert not (m["comoving"] & ~m["dynamic"]).any()
    dyn, valid = sm.gt_dynamic_masks(str(tmp_path), "alley_2", names, OUT_HW)
    np.testing.assert_array_equal(dyn, m["dynamic"])
    np.testing.assert_array_equal(valid, m["valid"])


def test_motion_stats_fractions_and_largest_component():
    S, Hh, Ww = 3, 10, 10
    valid = np.ones((S, Hh, Ww), bool)
    valid[2] = False                                    # e.g. the last frame: no GT label
    dyn = np.zeros_like(valid)
    dyn[0, :4, :5] = True                               # 20 px component ...
    dyn[0, 8:, 8:] = True                               # ... and a 4 px one
    dyn[1, 5, 5] = True                                 # 1 px
    dyn[1, 6, 6] = True                                 # diagonal neighbour: 8-connected -> one 2 px blob
    dyn[2] = True                                       # invalid frame: ignored
    como = np.zeros_like(valid)
    como[0, :2, :5] = True                              # 10 px
    scene, per = sm.motion_stats(dyn, valid, como)
    np.testing.assert_allclose(per["dyn_frac"][:2], [0.24, 0.02])
    np.testing.assert_allclose(per["largest_comp_frac"][:2], [0.20, 0.02])
    np.testing.assert_allclose(per["comoving_frac"][:2], [0.10, 0.0])
    assert all(math.isnan(per[k][2]) for k in per)
    assert scene["dyn_frac"] == pytest.approx(26 / 200)
    assert scene["comoving_frac"] == pytest.approx(10 / 200)
    assert scene["comoving_of_dyn"] == pytest.approx(10 / 26)
    assert scene["largest_comp_frac"] == pytest.approx(0.11)
    assert scene["largest_comp_frac_max"] == pytest.approx(0.20)
    assert scene["n_frames"] == 3 and scene["n_frames_valid"] == 2


def test_motion_stats_no_motion_and_no_valid():
    z = np.zeros((2, 4, 4), bool)
    scene, _ = sm.motion_stats(z, ~z, z)
    assert scene["dyn_frac"] == 0 and scene["largest_comp_frac"] == 0 and math.isnan(scene["comoving_of_dyn"])
    scene, _ = sm.motion_stats(z, z, z)
    assert math.isnan(scene["dyn_frac"]) and math.isnan(scene["largest_comp_frac"])


def write_cache(cache_root, model, scene, names):
    d = os.path.join(cache_root, model, "sintel")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, scene + ".npz"), scene=scene, condition="dynamic",
                        frame_names=np.array(names), depth=np.ones((len(names), *OUT_HW), np.float32))


@pytest.mark.parametrize("model", ["vggt", "vggt4d"])
def test_cli_writes_comoving_masks_and_stats_csv(tmp_path, model):
    root, cache = str(tmp_path / "sintel"), str(tmp_path / "cache")
    names = make_sintel_motion(root, scene="alley_2", n=4, obj_du=-RIGID_DU)
    write_cache(cache, model, "alley_2", names)
    names_c = make_sintel_motion(root, scene="cave_2", n=4, obj_du=4.0)
    write_cache(cache, model, "cave_2", names_c)
    paths = tmp_path / "paths_test.yaml"
    paths.write_text(yaml.safe_dump({"sintel_root": root, "cache_root": cache}))

    sm.main(["--paths", str(paths), "--model", model])
    z = np.load(os.path.join(cache, "gt_masks", "sintel", "alley_2.npz"))
    assert z["comoving"].shape == z["dynamic"].shape == (4, *OUT_HW)
    assert z["comoving"][:3].any() and float(z["comoving_flow_thresh"]) == sm.DEFAULT_COMOVING_FLOW_THRESH
    assert z["largest_comp_frac_per_frame"].shape == (4,) and math.isnan(z["dyn_frac_per_frame"][-1])

    out_csv = os.path.join(cache, "results", "motion_stats_sintel.csv")
    with open(out_csv) as fh:
        rows = {r["scene"]: r for r in csv.DictReader(fh)}
    assert set(rows) == {"alley_2", "cave_2"}
    a, c = rows["alley_2"], rows["cave_2"]
    assert float(a["dyn_frac"]) > 0 and float(a["comoving_frac"]) == pytest.approx(float(a["dyn_frac"]))
    assert float(c["comoving_frac"]) == 0 and float(c["dyn_frac"]) > 0
    area = (ROWS.stop - ROWS.start) * (COLS.stop - COLS.start) / (H * W)
    assert float(a["largest_comp_frac"]) == pytest.approx(area, rel=0.1)
    assert a["partition"] == "train" and c["partition"] == "heldout"
    assert a["mask_model"] == model

    # --scenes recomputes one scene and keeps the other rows
    sm.main(["--paths", str(paths), "--model", model, "--scenes", "alley_2", "--comoving_flow_thresh", "0.5"])
    with open(out_csv) as fh:
        rows = {r["scene"]: r for r in csv.DictReader(fh)}
    assert set(rows) == {"alley_2", "cave_2"}
    assert float(rows["alley_2"]["comoving_flow_thresh"]) == 0.5
    assert float(rows["cave_2"]["comoving_flow_thresh"]) == sm.DEFAULT_COMOVING_FLOW_THRESH
