"""TUM default window = 30 frames at stride 10, the same in every caching entry point.

Caches made before the default changed were made with an explicit --tum_stride 10; caches made with the
new default (including run/cache_vggt4d.py, which only passes --paths / --max_frames to
cache_vggt_dynamic.build_parser) must have exactly the same frames.
"""
import sys
import types

import numpy as np
import pytest
import yaml

from data import tum
from run import cache_easi3r as ce
from run import cache_vggt_dynamic as cvd
from tests.fixtures import make_tum

SCENES = ("walking_static", "walking_xyz", "walking_halfsphere", "walking_rpy", "sitting_static", "sitting_xyz")


def test_defaults_agree_everywhere():
    assert (tum.DEFAULT_STRIDE, tum.DEFAULT_NUM_FRAMES) == (10, 30)
    parsed = [
        cvd.build_parser().parse_args(["--paths", "x.yaml"]),                         # VGGT
        cvd.build_parser().parse_args(["--paths", "x.yaml", "--max_frames", "30"]),   # as run/cache_vggt4d.py
        ce.build_parser().parse_args(["--paths", "x.yaml", "--dataset", "tum"]),      # Easi3R
    ]
    for args in parsed:
        assert (args.tum_stride, args.tum_num_frames, args.tum_start, args.tum_max_dt) == (10, 30, 0, 0.02)
    # the flag still overrides
    assert cvd.build_parser().parse_args(["--paths", "x.yaml", "--tum_stride", "3"]).tum_stride == 3
    assert ce.build_parser().parse_args(["--paths", "x.yaml", "--dataset", "tum",
                                         "--tum_stride", "3"]).tum_stride == 3


@pytest.mark.parametrize("scene", SCENES)
def test_default_window_equals_explicit_stride_10(tmp_path, scene):
    """Loader level, for every fr3 sequence we use (fixture length ~ a short real sequence)."""
    make_tum(str(tmp_path), folder=tum.SCENES[f"fr3_{scene}"], n_rgb=700)
    args_default = cvd.build_parser().parse_args(["--paths", "x.yaml"])
    args_explicit = cvd.build_parser().parse_args(["--paths", "x.yaml", "--tum_stride", "10"])
    a = cvd.load_dataset_sequence("tum", str(tmp_path), f"fr3_{scene}", args_default)
    b = cvd.load_dataset_sequence("tum", str(tmp_path), f"fr3_{scene}", args_explicit)
    assert len(a) == 30 and a.frame_indices.tolist() == list(range(0, 300, 10))
    assert a.frame_names == b.frame_names and a.image_paths == b.image_paths
    np.testing.assert_array_equal(a.frame_indices, b.frame_indices)
    np.testing.assert_array_equal(a.timestamps, b.timestamps)
    np.testing.assert_array_equal(a.c2w, b.c2w)
    assert a.stride == b.stride == 10


def _fake_vggt(monkeypatch):
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16",
        cuda=types.SimpleNamespace(get_device_capability=lambda: (8, 0), empty_cache=lambda: None))
    fake = types.ModuleType("run.cache_vggt")
    fake.CACHE_VERSION = 1
    fake.get_model = lambda device: "model"
    fake.run_vggt = lambda model, paths, device, dtype: {"depth": np.ones((len(paths), 4, 6), np.float32)}
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "run.cache_vggt", fake)


FRAME_KEYS = ("frame_names", "frame_indices", "timestamps", "stride", "gt_c2w")


def test_cache_default_matches_explicit_stride_10(tmp_path, monkeypatch):
    """End to end: a VGGT cache written with the default equals one written with --tum_stride 10 in
    every frame field, and Easi3R (default flags) accepts the explicit-stride cache as its reference."""
    make_tum(str(tmp_path / "tum"), n_rgb=400)
    _fake_vggt(monkeypatch)
    caches = {}
    for name, extra in (("explicit", ["--tum_stride", "10"]), ("default", [])):
        cfg = tmp_path / f"paths_{name}.yaml"
        cfg.write_text(yaml.safe_dump({"tum_root": str(tmp_path / "tum"), "cache_root": str(tmp_path / name)}))
        cvd.main(["--paths", str(cfg), "--datasets", "tum", *extra])
        caches[name] = np.load(tmp_path / name / "vggt" / "tum" / "fr3_walking_xyz.npz", allow_pickle=False)
    for k in FRAME_KEYS:
        np.testing.assert_array_equal(caches["default"][k], caches["explicit"][k], err_msg=k)
    assert len(caches["default"]["frame_names"]) == 30 and int(caches["default"]["stride"]) == 10

    # an existing explicit-stride-10 cache passes cache_easi3r's frame check with default flags
    eargs = ce.build_parser().parse_args(["--paths", "x.yaml", "--dataset", "tum"])
    seq = ce.load_seq("tum", {"tum_root": str(tmp_path / "tum")}, "fr3_walking_xyz", eargs)
    path = str(tmp_path / "explicit" / "vggt" / "tum" / "fr3_walking_xyz.npz")
    ce.check_frames(seq, ce.read_reference(path), path)
