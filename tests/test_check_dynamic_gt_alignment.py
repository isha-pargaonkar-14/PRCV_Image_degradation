import csv
import os

import numpy as np
import pytest
import yaml

from scripts import check_dynamic_gt_alignment as ga
from tests.gt_alignment_fixture import SINTEL_K, SINTEL_WH, c2w_at, make_sintel_scene, make_tum_scene, render

# keep the runs small: 2 anchors x 2 offsets, one depth scale each side
FAST = ["--num_anchors", "2", "--offsets", "1", "3", "--depth_scales", "0.2", "5"]

pytestmark = pytest.mark.filterwarnings("ignore:.*frames after subsampling:UserWarning")


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
           "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def run(paths, *extra):
    out = ga.main(["--paths", paths, *FAST, *extra])
    return out, {s["scene"]: s for s in out["sequences"]}


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------- unit tests
def test_warp_identity_and_exclusion():
    img, depth = render(SINTEL_K, c2w_at(0), SINTEL_WH)
    img = img / 255.0
    warped, valid = ga.warp_forward(img, depth, SINTEL_K, np.eye(4), SINTEL_K, np.eye(4), depth.shape)
    assert valid.all()
    np.testing.assert_allclose(warped, img)
    excl = np.zeros(depth.shape, bool)
    excl[:10] = True
    depth0 = depth.copy()
    depth0[-5:] = 0                                              # invalid depth -> holes
    _, valid = ga.warp_forward(img, depth0, SINTEL_K, np.eye(4), SINTEL_K, np.eye(4), depth.shape, excl)
    assert not valid[:10].any() and not valid[-5:].any() and valid[10:-5].all()


def test_warp_behind_camera_and_z_buffer():
    K = np.array([[10.0, 0, 4], [0, 10.0, 4], [0, 0, 1]])
    img = np.zeros((8, 8, 3))
    img[:, :4] = 1.0                                             # left half white (near), right black (far)
    depth = np.where(np.arange(8)[None] < 4, 1.0, 2.0) * np.ones((8, 8))
    back = np.eye(4)
    back[2, 3] = 5.0                                             # camera j 5 units ahead: all points behind it
    _, valid = ga.warp_forward(img, depth, K, np.eye(4), K, back, (8, 8))
    assert not valid.any()
    # project everything onto one pixel via a huge zoom-out: nearest (white, depth 1) must win
    K_tiny = np.array([[1e-3, 0, 0.0], [0, 1e-3, 0.0], [0, 0, 1]])
    warped, valid = ga.warp_forward(img, depth, K, np.eye(4), K_tiny, np.eye(4), (1, 1))
    assert valid[0, 0] and np.allclose(warped[0, 0], 1.0)


def test_error_stats_min_valid_and_metric():
    err = np.full((10, 10), np.nan)
    valid = np.zeros((10, 10), bool)
    valid[:2] = True
    err[:2] = np.r_[np.zeros(15), np.ones(5)].reshape(2, 10)
    s = ga.error_stats(err, valid, "median", 0.5, min_valid=0.1)
    assert s["valid_frac"] == 0.2 and s["median"] == 0 and s["mean"] == 0.25 and s["frac_below"] == 0.75
    assert s["score"] == s["median"]
    assert np.isnan(ga.error_stats(err, valid, "mean", 0.5, min_valid=0.3)["score"])


def test_ray_norm():
    K = np.array([[10.0, 0, 2], [0, 10.0, 1], [0, 0, 1]])
    n = ga.ray_norm(K, (3, 5))
    assert n.shape == (3, 5) and n[1, 2] == 1.0                    # principal point: ray = z axis
    np.testing.assert_allclose(n[0, 4], np.sqrt(1 + 0.2 ** 2 + 0.1 ** 2))


def test_anchor_pairs():
    assert ga.anchor_pairs(12, [1, 3, 5], 3, last_usable=10) == [(0, 1), (0, 3), (0, 5), (2, 3), (2, 5), (2, 7),
                                                                  (5, 6), (5, 8), (5, 10)]
    assert ga.anchor_pairs(4, [5], 3, last_usable=3) == []


# ------------------------------------------------------------------------------------- end to end
def test_correct_conventions_pass(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_sintel_scene(cfg["sintel_root"], "alley_2")
    make_tum_scene(cfg["tum_root"])
    out, by = run(paths, "--sintel_scenes", "alley_2", "--tum_scenes", "fr3_walking_xyz")
    assert out["ok"]
    for scene in ("alley_2", "fr3_walking_xyz"):
        s = by[scene]
        assert s["status"] == "PASS" and s["best"] == "current" and s["ratio"] > 5, s
        assert s["wins"]["current"] == s["n_pairs"] == 4
        assert s["scores"]["current"] < 0.03
    assert by["alley_2"]["dyn_frac"] < 0.01                     # static scene: GT masks flag ~nothing
    assert 0.002 < by["fr3_walking_xyz"]["max_gap"] < 0.005      # 100 Hz gt, 3 ms clock offset

    rows = read_rows(out["csv"])
    assert out["csv"] == os.path.join(cfg["cache_root"], "results", "gt_alignment.csv")
    pair = [r for r in rows if r["level"] == "pair"]
    seq = [r for r in rows if r["level"] == "sequence"]
    # 4 pairs x (4 conventions + 2 scales), plus the ray-depth variant for Sintel only
    assert len(pair) == 4 * 7 + 4 * 6 and len(seq) == 7 + 6
    assert {r["depth_kind"] for r in pair if r["dataset"] == "tum"} == {"z"}
    # z vs ray differs by <= 19% at this fixture's corners, so the margin is modest (~1.3x)
    assert by["alley_2"]["ray_depth_score"] > 1.2 * by["alley_2"]["scores"]["current"]
    assert by["fr3_walking_xyz"]["ray_depth_score"] is None
    tum_rows = [r for r in pair if r["dataset"] == "tum"]
    assert all(abs(float(r["dt_depth_i"]) - 0.001) < 1e-4 for r in tum_rows)
    assert {r["status"] for r in seq} == {"PASS"}

    fig_dir = os.path.join(cfg["cache_root"], "figures", "gt_alignment")
    assert os.path.exists(os.path.join(fig_dir, "sintel", "alley_2_frame_0001_frame_0002.png"))
    assert len(os.listdir(os.path.join(fig_dir, "tum"))) == 4


def test_sintel_cam_written_as_c2w_warns(tmp_path, capsys):
    paths, cfg = write_paths(tmp_path)
    make_sintel_scene(cfg["sintel_root"], "alley_2", wrong="inverted")
    common = ["--datasets", "sintel", "--sintel_scenes", "alley_2", "--no_figures"]
    out, by = run(paths, *common)
    # the GT dynamic masks are built from the (wrong) poses, so everything looks dynamic
    assert not out["ok"] and by["alley_2"]["status"] == "WARN" and by["alley_2"]["dyn_frac"] > 0.5
    assert "WARN sintel/alley_2" in capsys.readouterr().out
    out, by = run(paths, *common, "--no_dyn_mask")
    s = by["alley_2"]
    assert s["status"] == "WARN" and s["best"] == "inverted" and s["wins"]["inverted"] == 4
    assert any("'inverted' has lower error" in r for r in s["reasons"])


def test_sintel_ray_distance_depth_warns(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_sintel_scene(cfg["sintel_root"], "alley_2", depth_kind="ray")
    out, by = run(paths, "--datasets", "sintel", "--sintel_scenes", "alley_2", "--no_figures")
    s = by["alley_2"]
    assert not out["ok"] and s["status"] == "WARN"
    assert s["ray_depth_score"] * 1.2 < s["scores"]["current"]
    assert s["best"] == "current" and s["ratio"] > 5                 # poses are still fine
    assert any("'depth ray' beats z-depth" in r for r in s["reasons"])
    # the variant can be switched off: then nothing reports it
    _, by = run(paths, "--datasets", "sintel", "--sintel_scenes", "alley_2", "--no_figures", "--no_ray_depth")
    assert by["alley_2"]["ray_depth_score"] is None
    assert not any("depth ray" in r for r in by["alley_2"]["reasons"])


def test_tum_opengl_poses_warn(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_tum_scene(cfg["tum_root"], wrong="opengl")
    out, by = run(paths, "--datasets", "tum", "--tum_scenes", "fr3_walking_xyz", "--no_figures")
    s = by["fr3_walking_xyz"]
    assert not out["ok"] and s["status"] == "WARN" and s["best"] == "opengl"


def test_tum_wrong_depth_units_warn(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_tum_scene(cfg["tum_root"], depth_scale=1000.0)          # mm-style PNG read as / 5000 -> 5x too small
    out, by = run(paths, "--datasets", "tum", "--tum_scenes", "fr3_walking_xyz", "--no_figures")
    s = by["fr3_walking_xyz"]
    assert s["status"] == "WARN" and s["best_depth_scale"] == "depth x5"
    assert any("depth units look wrong" in r for r in s["reasons"])


def test_margin_ratio_and_missing_scene(tmp_path):
    paths, cfg = write_paths(tmp_path)
    make_sintel_scene(cfg["sintel_root"], "alley_2", n=8)
    # an impossible margin turns a correct sequence into a WARN; a missing scene is a WARN, not a crash
    out, by = run(paths, "--datasets", "sintel", "--sintel_scenes", "alley_2", "nope_1", "--ratio", "1000",
                  "--no_figures")
    assert by["alley_2"]["best"] == "current" and by["alley_2"]["status"] == "WARN"
    assert any("wins by only" in r for r in by["alley_2"]["reasons"])
    assert by["nope_1"]["status"] == "WARN" and not out["ok"]
