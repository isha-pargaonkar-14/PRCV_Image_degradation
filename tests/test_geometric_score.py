"""
Geometric motion score (eval/geometric_score.py, derived key "geometric" in eval/mask_scores.py): cross-frame
reprojection consistency of the predicted depth + poses. Synthetic scenes with known camera motion and one
moving object; occlusion and out-of-view handling; the train-only sigma fit; and the --score_key geometric
readers (run_mask_eval, tune_mask_threshold, mask_figures, lite degraded caches) on fake vggt caches and fake
VGGT4D caches in Isha's v2 format.

Usage:
    python -m pytest tests/test_geometric_score.py -q
"""
import csv
import json

import numpy as np
import pytest

from data.degraded import sequence_name
from eval import geometric_score as gs
from eval import mask_scores as ms
from eval import run_mask_eval
from eval.mask import auroc
from run.lite_cache import is_lite, lite_fields
from scripts import mask_figures as mf
from scripts import tune_mask_threshold as tm
from tests.mask_cache_fixture import HW, meta, sintel_scene, to_tokens, vggt4d_cache, write_paths
from tests.sintel_motion_fixture import COLS, DEPTH, F, ROWS, TX

JPEG3 = "dynamic__jpeg_3"


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- analytic ray-cast scene
def K_of(f, W, H):
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)


def yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def render(c2w, K, H, W, planes):
    """Depth (camera z) of the nearest hit among fronto-parallel world rectangles
    planes = [(Z, (x0, x1), (y0, y1)), ...] (None bounds = infinite) -> depth (H,W), index of the hit."""
    v, u = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")
    rays_cam = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T        # z = 1 in camera
    R, C = c2w[:3, :3], c2w[:3, 3]
    d = rays_cam @ R.T                                                           # world directions
    depth = np.full((H, W), np.inf)
    hit = np.full((H, W), -1)
    for n, (Z, xb, yb) in enumerate(planes):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (Z - C[2]) / d[..., 2]                                           # camera z = t (rays_cam z = 1)
        P = C + t[..., None] * d
        ok = np.isfinite(t) & (t > 0)
        if xb is not None:
            ok &= (P[..., 0] >= xb[0]) & (P[..., 0] <= xb[1])
        if yb is not None:
            ok &= (P[..., 1] >= yb[0]) & (P[..., 1] <= yb[1])
        closer = ok & (t < depth)
        depth[closer], hit[closer] = t[closer], n
    return depth, hit


def analytic_scene(S=8, H=32, W=48, f=40.0, cam_step=0.25, obj_step=0.6, noise=0.005, rot=0.01, seed=0,
                   occluder=False, obj=True):
    """Camera translating along x (and yawing slightly) in front of a background plane at Z=10; a square at
    Z=5 moving +obj_step per frame in x (obj=True); optionally a STATIC square at Z=4 (occluder).
    -> cache dict (depth, extrinsic w2c, intrinsic, frame_indices), gt moving-object mask (S,H,W)."""
    K = K_of(f, W, H)
    rng = np.random.default_rng(seed)
    depth, w2c, gt = [], [], []
    for i in range(S):
        c2w = np.eye(4)
        c2w[:3, :3] = yaw(rot * i)
        c2w[:3, 3] = [cam_step * i, 0, 0]
        planes = [(10.0, None, None)]
        if obj:
            planes.append((5.0, (-0.8 + obj_step * i, 0.8 + obj_step * i), (-0.8, 0.8)))
        if occluder:
            planes.append((4.0, (0.6, 1.6), (-3, 3)))
        d, hit = render(c2w, K, H, W, planes)
        depth.append(d * (1 + noise * rng.standard_normal(d.shape)))
        w2c.append(np.linalg.inv(c2w)[:3, :4])
        gt.append(hit == 1 if obj else np.zeros((H, W), bool))
    z = {"depth": np.asarray(depth, np.float32), "extrinsic": np.asarray(w2c, np.float32),
         "intrinsic": np.tile(K, (S, 1, 1)).astype(np.float32), "frame_indices": np.arange(S)}
    return z, np.asarray(gt)


def test_neighbours_are_the_k_nearest_frames():
    assert gs.neighbours(np.arange(6), 4)[0] == [1, 2, 3, 4]
    assert gs.neighbours(np.arange(6), 4)[3] == [2, 4, 1, 5]
    assert gs.neighbours(np.arange(3), 4)[1] == [0, 2]                        # fewer frames than k
    assert gs.neighbours([0, 10, 11, 30], 1) == [[1], [2], [1], [2]]           # by frame_indices


def test_static_scene_reprojects_exactly():
    z, _ = analytic_scene(obj=False, noise=0.0)
    err = gs.geometric_errors(z, k=4)
    ok = np.isfinite(err["depth"])
    assert ok.mean() > 0.8 and np.nanmax(err["depth"]) < 5e-3               # nearest-pixel rounding only


def test_moving_object_high_static_background_low():
    z, gt = analytic_scene()
    err = gs.geometric_errors(z, k=4)
    static = ~gt & np.isfinite(err["depth"])
    sigma = float(np.percentile(err["depth"][static], 95))
    score = gs.score_from_errors(err, sigma)
    assert score.dtype == np.float32 and 0 <= score.min() and score.max() <= 1
    assert gt.sum() > 50
    assert np.median(score[gt]) > 0.9                                          # the moving square
    assert np.median(score[~gt]) < 0.4                                         # static background
    assert np.mean(score[static] > 1 - np.exp(-1)) == pytest.approx(0.05, abs=0.01)   # sigma = static p95
    assert auroc(score[gt | static], gt[gt | static]) > 0.95


def test_occluded_points_are_ignored_not_motion():
    # fully static scene with a static occluder: background next to it is hidden in the other frame
    z, _ = analytic_scene(S=2, obj=False, occluder=True, noise=0.0, cam_step=0.6, rot=0.0)
    r = gs.reproject(z["depth"][0], z["depth"][1], z["extrinsic"][0], z["extrinsic"][1],
                     z["intrinsic"][0], z["intrinsic"][1])
    assert r["occluded"].sum() > 10                                            # background behind the occluder
    assert not (r["valid"] & r["occluded"]).any()
    assert np.nanmax(r["rel"][r["occluded"]]) > 0.5                            # projected depth >> j's depth
    err = gs.geometric_errors(z, k=1)
    score = gs.score_from_errors(err, sigma=0.01)
    assert score[0][r["occluded"]].max() == 0                                  # no evidence, not motion
    big = err["depth"] > 0.05                      # only a 1-px seam where the occluder's discrete edge lands
    assert big.sum() <= 2 * z["depth"].shape[1] and big.mean() < 0.02
    # without the occlusion test the same static pixels would look like motion
    err_off = gs.geometric_errors(z, k=1, occlusion_tol=np.inf)
    assert np.nanmax(err_off["depth"][0][r["occluded"]]) > 0.5


def test_out_of_view_has_no_evidence():
    z, _ = analytic_scene(S=2, obj=False, noise=0.0, cam_step=3.0, rot=0.0)  # big step: half leaves the view
    r = gs.reproject(z["depth"][0], z["depth"][1], z["extrinsic"][0], z["extrinsic"][1],
                     z["intrinsic"][0], z["intrinsic"][1])
    out = np.isnan(r["rel"])
    assert 0.2 < out.mean() < 0.9 and not r["valid"][out].any()
    err = gs.geometric_errors(z, k=1)
    assert (err["n_valid"][0][out] == 0).all() and np.isnan(err["depth"][0][out]).all()
    score = gs.score_from_errors(err, sigma=0.01)
    assert np.isfinite(score).all() and (score[0][out] == 0).all()
    # behind the camera: no evidence either
    w2c = z["extrinsic"].copy()
    w2c[1] = np.hstack([np.diag([-1, 1, -1]), [[0], [0], [0]]])                 # frame 1 looks backwards
    r2 = gs.reproject(z["depth"][0], z["depth"][1], w2c[0], w2c[1], z["intrinsic"][0], z["intrinsic"][1])
    assert not r2["valid"].any()


def test_photometric_term_and_its_skip_on_lite_caches():
    z, gt = analytic_scene(S=4, noise=0.0)
    S, H, W = z["depth"].shape
    rng = np.random.default_rng(0)
    z["images"] = (rng.random((S, 3, H, W)) * 255).astype(np.uint8)            # images that do not agree
    on = gs.geometric_errors(z, k=2, photometric=True)
    off = gs.geometric_errors(z, k=2, photometric=False)
    assert off["photo"] is None and on["photo"].shape == (S, H, W) and np.nanmean(on["photo"]) > 0.1
    np.testing.assert_array_equal(on["depth"], off["depth"])
    s_on = gs.score_from_errors(on, 0.05, 0.05)
    s_off = gs.score_from_errors(off, 0.05, 0.05)
    assert (s_on >= s_off).all() and (s_on > s_off).any()
    lite = {**z, "lite": np.bool_(True)}
    assert gs.geometric_errors(lite, k=2, photometric=True)["photo"] is None     # lite: images not used


def test_missing_fields_error():
    with pytest.raises(KeyError, match="depth"):
        gs.geometric_errors({"extrinsic": np.zeros((2, 3, 4)), "intrinsic": np.zeros((2, 3, 3))})
    assert not ms.has_score({"dynamic_score": 0}, "geometric")


# ----------------------------------------------------------------------------- fake caches on the Sintel fixture
def geo_fields(gt, depth_noise=0.005, seed=0):
    """depth / extrinsic / intrinsic consistent with tests/sintel_motion_fixture.py's camera (centre tx*i on x,
    constant depth DEPTH): static background reprojects; the GT moving square gets a depth that changes per
    frame (2 + 0.4 i), so it does not."""
    S, H, W = gt.shape
    rng = np.random.default_rng(seed)
    depth = np.full((S, H, W), DEPTH, np.float64)
    for i in range(S):
        depth[i][ROWS, COLS] = 2.0 + 0.4 * i
    depth *= 1 + depth_noise * rng.standard_normal(depth.shape)
    w2c = np.stack([np.hstack([np.eye(3), [[-TX * i], [0], [0]]]) for i in range(S)])
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    return {"depth": depth.astype(np.float32), "extrinsic": w2c.astype(np.float32),
            "intrinsic": np.tile(K, (S, 1, 1)).astype(np.float32)}


def vggt_cache(path, names, scene, gt, depth_noise=0.005, seed=0, condition="dynamic"):
    """Fields as run/cache_vggt_dynamic.py writes them (clean: full, with images / world points)."""
    S, H, W = gt.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **geo_fields(gt, depth_noise, seed), depth_conf=np.ones((S, H, W), np.float32),
                        world_points=np.zeros((S, H, W, 3), np.float16),
                        world_points_conf=np.ones((S, H, W), np.float32),
                        images=np.full((S, 3, H, W), 128, np.uint8), gt_c2w=np.tile(np.eye(4), (S, 1, 1)),
                        gt_K=np.eye(3), gt_wh=np.array([W, H]), runtime_s=1.0, cache_version=1,
                        **meta(names, scene, condition))


def vggt4d_geo_cache(path, names, scene, gt, depth_noise=0.005, seed=0):
    """Isha's v2 VGGT4D format (tests/mask_cache_fixture.vggt4d_cache) with consistent depth / poses."""
    vggt4d_cache(path, names, scene, to_tokens(gt))
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    g = geo_fields(gt, depth_noise, seed)
    d.update(g, extrinsic_stage1=g["extrinsic"])
    np.savez_compressed(path, **d)


def lite_copy(src, dst, model, condition, depth_noise=None, gt=None):
    """Lite degraded copy as run/cache_vggt_dynamic.py / run/cache_vggt4d_degraded.py write them."""
    meta_keys = ("frame_names", "frame_indices", "scene", "dataset", "split", "gt_c2w", "gt_K", "gt_wh",
                 "runtime_s", "cache_version")
    with np.load(src) as z:
        full = {k: z[k] for k in z.files}
    m = {k: full.pop(k) for k in meta_keys}
    full.pop("condition")
    if depth_noise is not None:
        full["depth"] = geo_fields(gt, depth_noise, seed=7)["depth"]
    np.savez_compressed(dst, **lite_fields(model, full), **m, condition=condition)


SCENES = ("alley_2", "bamboo_1", "cave_2")          # configs/splits.yaml: alley_2 / bamboo_1 train, cave_2 heldout


def build(tmp_path, model="vggt", noise=None):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / model / "sintel"
    gts = {}
    for i, scene in enumerate(SCENES):
        names, gt, _ = sintel_scene(cfg, scene, n=6)
        gts[scene] = gt
        n = (noise or {}).get(scene, 0.005)
        (vggt_cache if model == "vggt" else vggt4d_geo_cache)(out / f"{scene}.npz", names, scene, gt, n, seed=i)
    return paths, cfg, out, gts


def test_sigma_fit_is_train_only_and_static_only(tmp_path):
    paths, cfg, out, gts = build(tmp_path, noise={"cave_2": 0.3})                # heldout: very noisy
    lite_copy(out / "alley_2.npz", out / f"{sequence_name('alley_2', JPEG3)}.npz", "vggt", JPEG3,
              depth_noise=0.3, gt=gts["alley_2"])                              # degraded: never used for sigma
    entry = ms.prepare_score(cfg, "vggt", "geometric")
    saved = ms.read_scales(cfg["cache_root"])["vggt"]["geometric"]
    assert saved == entry and sorted(entry["sequences"]) == ["alley_2", "bamboo_1"]
    assert entry["k"] == 4 and entry["photometric"] is False and entry["sigma_percentile"] == 95
    train = [str(out / "alley_2.npz"), str(out / "bamboo_1.npz")]
    direct = gs.fit_sigma(train, "sintel", cfg)
    assert entry["sigma"] == pytest.approx(direct["sigma"])
    assert 0.001 < entry["sigma"] < 0.05                                        # ~ the 0.5% depth noise
    with_heldout = gs.fit_sigma(train + [str(out / "cave_2.npz")], "sintel", cfg)
    assert with_heldout["sigma"] > 3 * entry["sigma"]
    all_pixels = gs.fit_sigma(train, "sintel", cfg, static_fn=lambda z, shape: np.ones(shape, bool))
    assert all_pixels["sigma"] > 3 * entry["sigma"]                             # moving pixels excluded
    # reused, not refitted; other settings are refused unless --recompute_scale
    assert ms.prepare_score(cfg, "vggt", "geometric") == entry
    with pytest.raises(ValueError, match="other settings"):
        gs.main(["--paths", paths, "--model", "vggt", "--k", "2"])
    gs.main(["--paths", paths, "--model", "vggt", "--k", "2", "--recompute_scale"])
    assert ms.read_scales(cfg["cache_root"])["vggt"]["geometric"]["k"] == 2
    ms.main(["--paths", paths, "--score_key", "geometric"])                      # default model vggt


def test_photometric_fit_on_clean_images(tmp_path):
    paths, cfg, _, _ = build(tmp_path)
    gs.main(["--paths", paths, "--model", "vggt", "--photometric"])
    entry = ms.read_scales(cfg["cache_root"])["vggt"]["geometric"]
    assert entry["photometric"] is True and entry["sigma_photo"] == pytest.approx(gs.MIN_SIGMA)  # flat images


@pytest.mark.parametrize("model", ["vggt", "vggt4d"])
def test_run_mask_eval_tune_and_lite_degraded(tmp_path, model):
    paths, cfg, out, gts = build(tmp_path, model)
    res = tmp_path / "cache" / "results"
    for scene in SCENES:
        lite_copy(out / f"{scene}.npz", out / f"{sequence_name(scene, JPEG3)}.npz", model, JPEG3)
    with np.load(out / f"alley_2__{JPEG3}.npz") as z:
        assert is_lite(z) and z["depth"].dtype == np.float16
        assert ("images" in z.files) == (model == "vggt4d")                     # VGGT lite drops images

    with pytest.raises(SystemExit, match="clean evaluation first"):             # sigma never fitted on degraded
        run_mask_eval.main(["--paths", paths, "--model", model, "--condition", JPEG3,
                            "--score_key", "geometric", "--dyn_thresh", "0.5"])

    run_mask_eval.main(["--paths", paths, "--model", model, "--score_key", "geometric", "--dyn_thresh", "0.5"])
    rows = [r for r in read_rows(res / f"masks_sintel_{model}__geometric.csv") if r["level"] == "sequence"]
    assert len(rows) == 3 and all(float(r["auroc"]) > 0.9 for r in rows)
    assert {r["partition"] for r in rows} == {"train", "heldout"}
    assert sorted(ms.read_scales(cfg["cache_root"])[model]["geometric"]["sequences"]) == ["alley_2", "bamboo_1"]

    tm.main(["--paths", paths, "--model", model, "--score_key", "geometric", "--static_datasets", "none",
             "--rule", "max_iou"])
    thr = json.load(open(res / "thresholds.json"))[model]["geometric"]
    assert 0 < thr < 1

    run_mask_eval.main(["--paths", paths, "--model", model, "--condition", JPEG3, "--score_key", "geometric"])
    deg = [r for r in read_rows(res / JPEG3 / f"masks_sintel_{model}__geometric__t{thr:g}.csv")
           if r["level"] == "sequence"]
    assert len(deg) == 3 and {r["condition"] for r in deg} == {JPEG3}
    assert {r["threshold_source"] for r in deg} == {"thresholds.json"}
    assert all(float(r["auroc"]) > 0.9 for r in deg)
    tm.main(["--paths", paths, "--model", model, "--score_key", "geometric", "--condition", JPEG3])
    assert {float(r["dyn_thresh"]) for r in read_rows(res / JPEG3 / f"masks_sintel_{model}__geometric__tuned.csv")} \
        == {thr}

    # the lite copy (float16 depth, no images) scores the same as its clean source up to float16 rounding
    entry = ms.read_scales(cfg["cache_root"])[model]["geometric"]
    with np.load(out / "cave_2.npz") as zc, np.load(out / f"cave_2__{JPEG3}.npz") as zl:
        a, b = ms.load_score(zc, "geometric", entry), ms.load_score(zl, "geometric", entry)
    assert a.shape == b.shape == (6, *HW) and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.95


def test_mask_figures_geometric(tmp_path, monkeypatch):
    paths, cfg, _, _ = build(tmp_path)
    calls = []
    monkeypatch.setattr(mf, "draw_scene", lambda *a: calls.append(a))
    args = ["--paths", paths, "--scenes", "cave_2", "--models", "vggt", "--score_key", "vggt=geometric"]
    mf.main(args)
    assert not calls                                                             # no sigma yet: skipped
    ms.prepare_score(cfg, "vggt", "geometric")
    tm.write_json_merged(str(tmp_path / "cache" / "results" / "thresholds.json"), "vggt", "geometric", 0.6)
    mf.main(args)
    (e,) = calls[0][5]
    assert e["key"] == "geometric" and e["thresh"] == 0.6 and not e["binary"]
    assert 0 <= e["score"].min() and e["score"].max() <= 1
