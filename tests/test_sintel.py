import numpy as np
import pytest

from data import sintel
from tests.fixtures import make_sintel


def test_load_sequence_poses_intrinsics_depth(tmp_path):
    written = make_sintel(str(tmp_path), n=50)
    seq = sintel.load_sequence(str(tmp_path), "alley_2", max_frames=30)
    assert len(seq) == 30 and seq.frame_names[0] == "frame_0001" and seq.frame_names[-1] == "frame_0050"
    assert seq.c2w.shape == (30, 4, 4) and seq.Ks.shape == (30, 3, 3) and seq.K.shape == (3, 3)
    assert (seq.width, seq.height) == (64, 28)
    for i, n in enumerate(seq.frame_names):
        K, w2c, _ = written[n]
        np.testing.assert_allclose(seq.Ks[i], K)
        # c2w is the inverse of Sintel's world-to-camera: maps camera points back to world points
        X = np.array([0.3, -1.2, 2.0])
        Xc = w2c[:, :3] @ X + w2c[:, 3]
        np.testing.assert_allclose(seq.c2w[i, :3, :3] @ Xc + seq.c2w[i, :3, 3], X, atol=1e-9)
        np.testing.assert_allclose(seq.c2w[i, 3], [0, 0, 0, 1])
    d = sintel.load_gt_depth(seq.depth_paths[0])
    assert d.dtype == np.float32 and d.shape == (28, 64)
    assert d[0, 0] == 0 and d[0, 1] == 0                      # 0 and inf -> invalid
    np.testing.assert_allclose(d[1:], written["frame_0001"][2][1:])
    assert sintel.load_gt_depth(seq.depth_paths[0], out_hw=(14, 32)).shape == (14, 32)


def test_short_and_varying_K_warn(tmp_path):
    make_sintel(str(tmp_path), n=12, vary_K=True)
    with pytest.warns(UserWarning) as rec:
        seq = sintel.load_sequence(str(tmp_path), "alley_2")
    msgs = " ".join(str(r.message) for r in rec)
    assert len(seq) == 12 and "only 12 frames" in msgs and "intrinsics vary" in msgs


def test_list_scenes_and_bad_magic(tmp_path):
    make_sintel(str(tmp_path), scene="b_scene", n=2)
    make_sintel(str(tmp_path), scene="a_scene", n=2)
    assert sintel.list_scenes(str(tmp_path)) == ["a_scene", "b_scene"]
    bad = tmp_path / "bad.cam"
    bad.write_bytes(np.zeros(22, np.float32).tobytes())
    with pytest.raises(ValueError):
        sintel.read_cam(str(bad))
