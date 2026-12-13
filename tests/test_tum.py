import numpy as np
import pytest

from data import tum
from tests.fixtures import make_tum


def associate_reference(first, second, max_dt):
    """Straight port of TUM's associate.py (O(A*B)) to check our vectorised version."""
    a_keys, b_keys = list(first), list(second)
    cands = sorted((abs(a - b), a, b) for a in a_keys for b in b_keys if abs(a - b) < max_dt)
    out = []
    for _, a, b in cands:
        if a in a_keys and b in b_keys:
            a_keys.remove(a)
            b_keys.remove(b)
            out.append((a, b))
    return sorted(out)


@pytest.mark.parametrize("seed", range(5))
def test_associate_matches_reference(seed):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.uniform(0, 3, 90))
    b = rng.uniform(0, 3, 120)                                  # unsorted on purpose
    ours = sorted((a[i], b[j]) for i, j in tum.associate(a, b, 0.02))
    assert ours == associate_reference(a, b, 0.02)


def test_quat_to_rotmat():
    np.testing.assert_allclose(tum.quat_to_rotmat([0, 0, 0, 1]), np.eye(3))
    s = np.sqrt(0.5)                                            # +90 deg about z: x -> y
    np.testing.assert_allclose(tum.quat_to_rotmat([0, 0, s, s]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    R = tum.quat_to_rotmat(np.random.default_rng(0).normal(size=(10, 4)))   # unnormalised input
    np.testing.assert_allclose(R @ R.transpose(0, 2, 1), np.tile(np.eye(3), (10, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0)
    T = tum.pose_to_c2w([[1, 2, 3, 0, 0, 0, 1]])
    np.testing.assert_allclose(T[0], [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])


def test_load_sequence_window_and_association(tmp_path):
    rgb_t, dep_t, gt = make_tum(str(tmp_path), n_rgb=300)     # default window (30 at stride 10) needs 291
    assert tum.list_scenes(str(tmp_path)) == ["fr3_walking_xyz"]
    seq = tum.load_sequence(str(tmp_path), "fr3_walking_xyz", num_frames=30, stride=3, start=5)
    assert len(seq) == 30 and seq.frame_indices.tolist() == list(range(5, 95, 3))
    np.testing.assert_allclose(seq.timestamps, rgb_t[5:95:3])
    assert seq.frame_names[0] == f"{rgb_t[5]:.6f}"
    np.testing.assert_allclose(seq.K, tum.FR3_K)
    assert (seq.width, seq.height) == (64, 48)
    for i, t in enumerate(seq.timestamps):                      # depth and gt within max_dt
        dt = float(seq.depth_paths[i].rsplit("/", 1)[1][:-4])
        assert abs(dt - t) < 0.02
        g = gt[min(gt, key=lambda k: abs(k - t))]
        np.testing.assert_allclose(seq.c2w[i], tum.pose_to_c2w(g)[0], atol=1e-5)
    d = tum.load_gt_depth(seq.depth_paths[0])
    assert d.dtype == np.float32 and np.allclose(d, 2.0)         # 10000 / 5000
    # full-name alias works too
    assert len(tum.load_sequence(str(tmp_path), "rgbd_dataset_freiburg3_walking_xyz")) == 30


def test_gt_gap_drops_frames_and_short_warns(tmp_path):
    rgb_t, _, _ = make_tum(str(tmp_path), n_rgb=60, gt_gap=(1341846313.0 + 0.5, 1341846313.0 + 1.5))
    with pytest.warns(UserWarning, match=r"only \d+ frames"):
        seq = tum.load_sequence(str(tmp_path), "fr3_walking_xyz", num_frames=30, stride=3)
    # no gt within max_dt of these frames, so none of them may be kept
    in_gap = (seq.timestamps > 1341846313.0 + 0.5 + 0.02) & (seq.timestamps < 1341846313.0 + 1.5 - 0.02)
    assert not in_gap.any()
    with pytest.raises(ValueError, match="no rgb frame"):
        tum.load_sequence(str(tmp_path), "fr3_walking_xyz", max_dt=1e-9)
