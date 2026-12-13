import numpy as np
import pytest

from data import sintel_masks as sm
from eval.run_realx3d_eval import vggt_like_resize
from tests.sintel_motion_fixture import COLS, DEPTH, F, H, ROWS, TX, W, make_sintel_motion, write_flo

OUT_HW = (224, 518)   # 64x28 -> width 518, height round(28 * 518/64 / 14) * 14 = 224


def test_flo_roundtrip_and_bad_magic(tmp_path):
    f = np.random.default_rng(0).normal(size=(3, 5, 2)).astype(np.float32)
    write_flo(str(tmp_path / "a.flo"), f)
    np.testing.assert_array_equal(sm.read_flo(str(tmp_path / "a.flo")), f)
    (tmp_path / "b.flo").write_bytes(np.zeros(8, np.float32).tobytes())
    with pytest.raises(ValueError):
        sm.read_flo(str(tmp_path / "b.flo"))


def test_rigid_flow_matches_analytic_translation():
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    c2w0, w2c1 = np.eye(4), np.eye(4)
    w2c1[0, 3] = -TX
    depth = np.full((H, W), DEPTH)
    depth[0, 0] = 0
    flow, ok = sm.rigid_flow(depth, K, c2w0, K, w2c1)
    assert not ok[0, 0] and ok.sum() == H * W - 1
    np.testing.assert_allclose(flow[ok][:, 0], -F * TX / DEPTH)
    np.testing.assert_allclose(flow[ok][:, 1], 0, atol=1e-12)


def test_rigid_flow_rotation_about_optical_axis():
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    a = np.deg2rad(10)
    w2c1 = np.eye(4)
    w2c1[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    flow, ok = sm.rigid_flow(np.full((H, W), 3.0), K, np.eye(4), K, w2c1)
    # the principal point is fixed under a roll; flow is independent of depth
    assert np.abs(flow[H // 2, W // 2]).max() < 1e-9
    flow2, _ = sm.rigid_flow(np.full((H, W), 9.0), K, np.eye(4), K, w2c1)
    np.testing.assert_allclose(flow, flow2, atol=1e-9)


def test_native_mask_known_square(tmp_path):
    names = make_sintel_motion(str(tmp_path), n=3)
    dyn, valid = sm.frame_dynamic_mask(str(tmp_path), "alley_2", names[0], names[1])
    expected = np.zeros((H, W), bool)
    expected[ROWS, COLS] = True
    assert valid.all()
    np.testing.assert_array_equal(dyn, expected)
    # threshold above the object's extra motion -> nothing is dynamic
    dyn, _ = sm.frame_dynamic_mask(str(tmp_path), "alley_2", names[0], names[1], epe_thresh=5.0)
    assert not dyn.any()


def test_gt_masks_at_vggt_res_with_subsampled_frames_and_occlusion(tmp_path):
    occ = (slice(0, 4), slice(0, W))
    names = make_sintel_motion(str(tmp_path), n=5, occlude=occ, static_frames=(2,))
    keep = [names[0], names[2], names[4]]       # subsampled: flow still goes to the *next* full frame
    dyn, valid = sm.gt_dynamic_masks(str(tmp_path), "alley_2", keep, OUT_HW)
    assert dyn.shape == valid.shape == (3, *OUT_HW) and dyn.dtype == bool
    expected = np.zeros((H, W), bool)
    expected[ROWS, COLS] = True
    np.testing.assert_array_equal(dyn[0], vggt_like_resize(expected.astype(np.uint8), OUT_HW) > 0)
    assert dyn[0, 14 * 8, 24 * 518 // 64] and not dyn[0, 2 * 8 + 100, 2]   # square centre / far corner
    assert not dyn[1].any() and valid[1, 40:].all()                       # static_frames -> no motion
    assert not valid[:2, :4 * 8].any()                                     # occluded rows excluded
    assert not valid[2].any() and not dyn[2].any()                         # last frame: no flow -> invalid
    _, v_all = sm.gt_dynamic_masks(str(tmp_path), "alley_2", keep[:1], OUT_HW, use_occlusions=False)
    assert v_all.all()


def test_to_vggt_res_crops_tall_images():
    m = np.zeros((28, 16), bool)                 # tall: width 518 -> height 910 > 518 -> centre crop
    m[:3] = True                                 # top band, removed by the crop
    m[13:15] = True                              # centre band, kept
    r = sm.to_vggt_res(m, (518, 518))
    assert r.shape == (518, 518) and r.dtype == bool
    assert not r[:50].any() and r[259].all()
