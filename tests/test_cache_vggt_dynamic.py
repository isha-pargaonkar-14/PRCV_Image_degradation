import ast
import os
import sys
import types

import numpy as np
import pytest
import yaml

from run import cache_vggt_dynamic as cvd
from tests.fixtures import make_sintel, make_tum

ISHA_CACHE = os.path.join(os.path.dirname(__file__), "..", "run", "cache_vggt.py")


def isha_fields():
    """(keys run_vggt returns, keyword keys run/cache_vggt.py passes to its .npz writer), via AST."""
    tree = ast.parse(open(ISHA_CACHE).read())
    pred, saved = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_vggt":
            for r in ast.walk(node):
                if isinstance(r, ast.Return) and isinstance(r.value, ast.Dict):
                    pred |= {k.value for k in r.value.keys if k is not None}
        if isinstance(node, ast.Call) and (getattr(node.func, "attr", "") == "savez_compressed"
                                           or getattr(node.func, "id", "") == "savez_atomic"):
            saved |= {kw.arg for kw in node.keywords if kw.arg}
    assert pred and saved
    return pred, saved


def isha_is_static(cond):
    """Evaluate the `is_static_scene` expression from eval/run_realx3d_eval.py (via AST, so the test
    follows her code and doesn't need scipy/open3d) for a given condition string."""
    path = os.path.join(os.path.dirname(__file__), "..", "eval", "run_realx3d_eval.py")
    for node in ast.walk(ast.parse(open(path).read())):
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript)
                and getattr(node.targets[0].slice, "value", None) == "is_static_scene"):
            return eval(compile(ast.Expression(node.value), path, "eval"), {"cond": cond})
    raise AssertionError("is_static_scene not found in eval/run_realx3d_eval.py")


def test_condition_is_dynamic_for_both_loaders(tmp_path):
    from data import sintel, tum
    make_sintel(str(tmp_path / "s"), n=25)
    make_tum(str(tmp_path / "t"), n_rgb=120)
    for seq in (sintel.load_sequence(str(tmp_path / "s"), "alley_2"),
                tum.load_sequence(str(tmp_path / "t"), "fr3_walking_xyz")):
        assert seq.condition == "dynamic"
    assert isha_is_static("dynamic") is False and isha_is_static("lowlight") is True


def fake_pred(S, H=16, W=32):
    """Stand-in for run_vggt's output with the documented shapes / dtypes."""
    pred_keys, _ = isha_fields()
    p = {"extrinsic": np.zeros((S, 3, 4), np.float32), "intrinsic": np.zeros((S, 3, 3), np.float32),
         "depth": np.ones((S, H, W), np.float32), "depth_conf": np.ones((S, H, W), np.float32),
         "world_points": np.zeros((S, H, W, 3), np.float16),
         "world_points_conf": np.ones((S, H, W), np.float32),
         "images": np.zeros((S, 3, H, W), np.uint8)}
    assert set(p) == pred_keys
    return p


@pytest.fixture
def cfg_path(tmp_path):
    make_sintel(str(tmp_path / "sintel"), scene="alley_2", n=50)
    make_sintel(str(tmp_path / "sintel"), scene="ambush_6", n=19)
    make_tum(str(tmp_path / "tum"), n_rgb=300)                  # >= 291: a full 30-frame window at stride 10
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump({"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
                                 "cache_root": str(tmp_path / "cache")}))
    return p


def test_dry_run_needs_no_torch(cfg_path, capsys, monkeypatch):
    monkeypatch.delitem(sys.modules, "run.cache_vggt", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with pytest.warns(UserWarning, match="ambush_6: only 19 frames"):
        cvd.main(["--paths", str(cfg_path), "--dry_run"])
    out = capsys.readouterr().out
    assert "3 sequences" in out and "alley_2" in out and "fr3_walking_xyz" in out
    assert "run.cache_vggt" not in sys.modules and "torch" not in sys.modules   # lazy imports
    assert not (cfg_path.parent / "cache").exists()


def test_missing_root_key(tmp_path):
    p = tmp_path / "paths_x.yaml"
    p.write_text(yaml.safe_dump({"cache_root": str(tmp_path)}))
    with pytest.raises(KeyError, match="tum_root"):
        cvd.main(["--paths", str(p), "--datasets", "tum", "--dry_run"])


def test_full_run_with_fake_vggt(cfg_path, monkeypatch):
    """Exercise the real (non-dry) path with torch and Isha's module stubbed out - no GPU needed."""
    calls = []
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16",
        cuda=types.SimpleNamespace(get_device_capability=lambda: (8, 0), empty_cache=lambda: None))
    fake_isha = types.ModuleType("run.cache_vggt")
    fake_isha.CACHE_VERSION = 1
    fake_isha.get_model = lambda device: "model"
    fake_isha.run_vggt = lambda model, paths, device, dtype: (calls.append((device, dtype)) or fake_pred(len(paths)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "run.cache_vggt", fake_isha)

    with pytest.warns(UserWarning):
        cvd.main(["--paths", str(cfg_path)])
    cache = cfg_path.parent / "cache" / "vggt"
    assert sorted(os.listdir(cache / "sintel")) == ["alley_2.npz", "ambush_6.npz"]
    assert os.listdir(cache / "tum") == ["fr3_walking_xyz.npz"]
    assert calls[0] == ("cuda", "bf16") and len(calls) == 3

    pred_keys, saved_keys = isha_fields()
    for f, n in [(cache / "sintel" / "alley_2.npz", 30), (cache / "tum" / "fr3_walking_xyz.npz", 30)]:
        z = np.load(f, allow_pickle=False)
        assert pred_keys | saved_keys <= set(z.files)           # superset of the RealX3D cache
        assert z["gt_c2w"].shape == (n, 4, 4) and z["gt_K"].shape == (3, 3)
        assert len(z["frame_names"]) == n == len(z["frame_indices"]) == z["depth"].shape[0]
        assert str(z["condition"]) == "dynamic" and str(z["dataset"]) == f.parent.name
        assert isha_is_static(str(z["condition"])) is False
    z = np.load(cache / "tum" / "fr3_walking_xyz.npz", allow_pickle=False)
    assert z["timestamps"].dtype == np.float64 and int(z["stride"]) == 10
    assert np.load(cache / "sintel" / "alley_2.npz")["gt_K_per_frame"].shape == (30, 3, 3)

    calls.clear()                                                # cached files are skipped...
    cvd.main(["--paths", str(cfg_path), "--datasets", "tum"])
    assert calls == []
    cvd.main(["--paths", str(cfg_path), "--datasets", "tum", "--overwrite"])   # ...unless --overwrite
    assert len(calls) == 1
