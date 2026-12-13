import numpy as np
import pytest

from eval.mask import binarize, mask_metrics


def frames(*masks):
    return np.stack([np.asarray(m, bool) for m in masks])


def test_known_counts_and_metrics():
    # 1 frame, 2x5: GT dynamic = first 2 columns (4 px), pred dynamic = columns 1..2 (4 px)
    gt = np.zeros((1, 2, 5), bool)
    gt[:, :, :2] = True
    pred = np.zeros((1, 2, 5), np.float32)
    pred[:, :, 1:3] = 0.9
    pf, ps = mask_metrics(pred, gt)
    # TP = col 1 (2), FP = col 2 (2), FN = col 0 (2), TN = cols 3-4 (4)
    assert (pf["tp"][0], pf["fp"][0], pf["fn"][0], pf["tn"][0]) == (2, 2, 2, 4)
    assert pf["iou"][0] == pytest.approx(2 / 6)
    assert pf["fpr"][0] == pytest.approx(2 / 6)          # 2 of 6 GT-static px flagged
    assert pf["miss_rate"][0] == pytest.approx(2 / 4)    # 2 of 4 GT-dynamic px missed
    assert ps["iou"] == pytest.approx(2 / 6) and ps["n_frames"] == 1


def test_perfect_and_inverted():
    rng = np.random.default_rng(0)
    gt = rng.random((3, 8, 8)) > 0.7
    _, ps = mask_metrics(gt, gt)
    assert (ps["iou"], ps["fpr"], ps["miss_rate"]) == (1.0, 0.0, 0.0)
    _, ps = mask_metrics(~gt, gt)
    assert (ps["iou"], ps["fpr"], ps["miss_rate"]) == (0.0, 1.0, 1.0)


def test_threshold_is_strict_and_bool_passthrough():
    score = np.array([[[0.2, 0.5, 0.51, 0.9]]])
    np.testing.assert_array_equal(binarize(score), [[[False, False, True, True]]])   # > 0.5, as --dyn_thresh
    np.testing.assert_array_equal(binarize(score, 0.1), [[[True, True, True, True]]])
    b = np.array([[[True, False]]])
    assert binarize(b, thresh=10.0) is b                                              # bool: thresh ignored


def test_no_gt_dynamic_frame_is_nan_not_zero():
    gt = frames(np.zeros((4, 4)), np.eye(4))                 # frame 0: no GT motion
    pred = frames(np.zeros((4, 4)), np.eye(4))
    pf, ps = mask_metrics(pred, gt)
    assert np.isnan(pf["miss_rate"][0]) and pf["miss_rate"][1] == 0.0
    assert np.isnan(pf["iou"][0])                            # empty GT and empty pred: undefined
    assert pf["fpr"][0] == 0.0
    assert ps["n_frames_miss_rate"] == 1 and ps["miss_rate_frame_mean"] == 0.0
    # a false alarm on a frame with no GT motion: IoU 0, FPR > 0, miss rate still undefined
    pred[0, 0, 0] = True
    pf, _ = mask_metrics(pred, gt)
    assert pf["iou"][0] == 0.0 and pf["fpr"][0] == pytest.approx(1 / 16) and np.isnan(pf["miss_rate"][0])


def test_all_static_sequence():
    gt = np.zeros((2, 4, 4), bool)
    pred = np.zeros((2, 4, 4), bool)
    pred[1, :2] = True                                        # 8 of 32 static px flagged
    pf, ps = mask_metrics(pred, gt)
    assert np.isnan(ps["miss_rate"]) and ps["n_frames_miss_rate"] == 0 and np.isnan(ps["miss_rate_frame_mean"])
    assert ps["fpr"] == pytest.approx(8 / 32) and ps["fpr_frame_mean"] == pytest.approx((0 + 0.5) / 2)
    assert ps["iou"] == 0.0 and ps["n_frames_iou"] == 1      # frame 0 IoU undefined, frame 1 is 0


def test_pooled_vs_frame_mean():
    # frame 0: 1 GT-dyn px, missed. frame 1: 3 GT-dyn px, all hit.
    gt = np.zeros((2, 2, 2), bool)
    gt[0, 0, 0] = True
    gt[1].flat[:3] = True
    pred = gt.copy()
    pred[0, 0, 0] = False
    _, ps = mask_metrics(pred, gt)
    assert ps["miss_rate"] == pytest.approx(1 / 4)            # pooled
    assert ps["miss_rate_frame_mean"] == pytest.approx(0.5)  # mean of (1, 0)


def test_valid_mask_excludes_pixels():
    gt = np.zeros((1, 2, 2), bool)
    gt[0, 0, 0] = True
    pred = np.ones((1, 2, 2), bool)
    valid = np.zeros((1, 2, 2), bool)
    valid[0, 0] = True                                        # only the top row counts
    pf, _ = mask_metrics(pred, gt, valid=valid)
    assert pf["n_valid"][0] == 2 and (pf["tp"][0], pf["fp"][0]) == (1, 1)
    pf, ps = mask_metrics(pred, gt, valid=np.zeros_like(valid))
    assert all(np.isnan(ps[m]) for m in ("iou", "fpr", "miss_rate"))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mask_metrics(np.zeros((2, 4, 4)), np.zeros((2, 4, 5), bool))
