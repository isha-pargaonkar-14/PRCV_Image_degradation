import warnings

import numpy as np
import pytest

from data import realx3d
from data.subsample import contiguous_window, evenly_spaced_indices, warn_if_short
from tests.fixtures import make_realx3d


@pytest.mark.parametrize("n,k", [(50, 30), (31, 30), (30, 30), (12, 30), (300, 30), (47, 20), (100, None)])
def test_evenly_spaced_matches_realx3d_loader(tmp_path, n, k):
    make_realx3d(str(tmp_path), n=n)
    seq = realx3d.load_sequence(str(tmp_path), "lowlight", "Akikaze", max_frames=k)
    ours = [f"{i + 1:04d}" for i in evenly_spaced_indices(n, k)]
    assert seq.frame_names == ours


def test_evenly_spaced_endpoints():
    idx = evenly_spaced_indices(50, 30)
    assert len(idx) == 30 and idx[0] == 0 and idx[-1] == 49 and np.all(np.diff(idx) > 0)


def test_contiguous_window():
    assert contiguous_window(800, 30, 3).tolist() == list(range(0, 90, 3))
    assert contiguous_window(800, 30, 3, start=100)[0] == 100
    assert len(contiguous_window(40, 30, 3)) == 14          # runs out of frames
    assert len(contiguous_window(40, None, 1)) == 40
    with pytest.raises(ValueError):
        contiguous_window(40, 30, 0)
    with pytest.raises(ValueError):
        contiguous_window(40, 30, 1, start=40)


def test_warn_if_short():
    with pytest.warns(UserWarning, match="only 19 frames"):
        assert warn_if_short(19, "x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not warn_if_short(20, "x")
