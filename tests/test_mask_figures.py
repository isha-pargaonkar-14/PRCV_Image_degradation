"""
scripts/mask_figures.py on synthetic Sintel data with fake Easi3R / VGGT4D (v2 format) / VGGT caches.

Usage:
    python -m pytest tests/test_mask_figures.py -q
"""
import json

import numpy as np
import pytest
import yaml
from PIL import Image

from data.sintel_masks import gt_dynamic_masks
from scripts import mask_figures as mf
from tests.sintel_motion_fixture import make_sintel_motion

OUT_HW = (224, 518)
SCENE = "alley_1"


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def common(names):
    return dict(frame_names=np.array(names), frame_indices=np.arange(len(names)), scene=SCENE,
                condition="dynamic", dataset="sintel", split="training")


def easi3r_cache(path, gt, names):
    """Fields as run/cache_easi3r.py writes them (no images)."""
    rng = np.random.default_rng(0)
    score = np.where(gt, 0.8, 0.2).astype(np.float32)
    unnorm = (score * 0.1).astype(np.float32)            # per-sequence scale: tuned threshold ~0.05
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dynamic_score=score, dynamic_score_raw=score, dynamic_score_unnorm=unnorm,
                        easi3r_term_cross_att_k_i_mean=rng.random(gt.shape).astype(np.float16),
                        dynamic_mask_easi3r=gt.copy(), easi3r_threshold=np.float32(0.5),
                        sam2_refine=False, ref_model="vggt", cache_version=3, **common(names))


def vggt4d_cache(path, gt, names):
    """Fields as run/cache_vggt4d.py (CACHE_VERSION 2) writes them, with an inverted dynamic score."""
    S, H, W = gt.shape
    rng = np.random.default_rng(0)
    score = np.where(gt, 0.1, 0.9).astype(np.float32)    # inverted: high on static pixels
    h_tok, w_tok = H // 14, W // 14
    images = np.zeros((S, 3, H, W), np.uint8)
    images[:, 0] = 200                                    # red frames: tells us where the image came from
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, dynamic_score=score, dyn_score_token=rng.random((S, h_tok, w_tok)).astype(np.float32),
        dyn_threshold=np.float32(0.5), dyn_mask_stage1=(score > 0.5).astype(np.uint8),
        dyn_mask_refined=gt.astype(np.uint8),
        layer_qq_mean=rng.random((S, 2, h_tok, w_tok)).astype(np.float16),
        term_mean1=rng.random((S, h_tok, w_tok)).astype(np.float32),
        extrinsic=np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
        extrinsic_stage1=np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
        cam2world=np.tile(np.eye(4), (S, 1, 1)).astype(np.float32),
        intrinsic=np.tile(np.eye(3), (S, 1, 1)).astype(np.float32),
        depth=np.ones((S, H, W), np.float32), depth_conf=np.ones((S, H, W), np.float32),
        world_points=np.zeros((S, H, W, 3), np.float16), world_points_conf=np.ones((S, H, W), np.float32),
        images=images, gt_c2w=np.tile(np.eye(4), (S, 1, 1)), gt_K=np.eye(3), gt_wh=np.array([64, 28]),
        runtime_s=1.0, cache_version=2, **common(names))


@pytest.fixture
def scene(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names = make_sintel_motion(cfg["sintel_root"], scene=SCENE, n=8, static_frames=(2,))
    gt, valid = gt_dynamic_masks(cfg["sintel_root"], SCENE, names, OUT_HW)
    return paths, cfg, names, gt, valid


def capture(monkeypatch):
    """Replace drawing with a recorder (the real drawing is exercised in test_png_written)."""
    calls = []
    monkeypatch.setattr(mf, "draw_scene", lambda *a: calls.append(a))
    return calls


def test_png_written_both_models(scene, tmp_path):
    paths, cfg, names, gt, _ = scene
    easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{SCENE}.npz", gt, names)
    vggt4d_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{SCENE}.npz", gt, names)
    written = mf.main(["--paths", paths, "--scenes", SCENE])
    out = tmp_path / "cache" / "figures" / "masks" / f"{SCENE}.png"
    assert written == [str(out)] and out.exists()
    w, h = Image.open(out).size
    assert h > w / 2                                       # 6 rows (image, GT, 2 x 2 per model) of 4 frames


def test_easi3r_only_frames_threshold_and_skips(scene, tmp_path, monkeypatch, capsys):
    paths, cfg, names, gt, _ = scene
    easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{SCENE}.npz", gt, names)
    (tmp_path / "cache" / "results").mkdir(parents=True)
    (tmp_path / "cache" / "results" / "thresholds.json").write_text(
        json.dumps({"easi3r": {"dynamic_score_unnorm": 0.05}, "vggt4d": 0.3}))
    calls = capture(monkeypatch)
    mf.main(["--paths", paths, "--scenes", SCENE, "mountain_1", "--models", "vggt", "vggt4d", "easi3r",
             "--score_key", "easi3r=dynamic_score_unnorm"])
    out = capsys.readouterr().out
    assert "skip vggt4d: no cache" in out and "skip vggt: no cache" in out
    assert "mountain_1: no model caches, skipped" in out
    assert len(calls) == 1
    _, frames, images, g, valid, entries, title, out_path, image_source = calls[0]
    assert [e["model"] for e in entries] == ["easi3r"]
    e = entries[0]
    assert e["key"] == "dynamic_score_unnorm" and e["thresh"] == 0.05 and e["source"] == "thresholds.json"
    # 4 evenly spaced among the 7 frames with GT: the last Sintel frame (no flow) is never picked
    assert frames == [names[i] for i in (0, 2, 4, 6)] and names[-1] not in frames
    assert valid.reshape(4, -1).any(1).all()
    assert e["score"].shape == (4, *OUT_HW)
    pred = mf.binarize(e["score"], e["thresh"])
    assert (pred == g).all()                               # tuned threshold separates the synthetic score
    assert images.shape == (4, *OUT_HW, 3) and image_source == "sintel/final"   # no image cache -> PNGs
    assert "partition=train" in title and out_path.endswith(f"figures/masks/{SCENE}.png")


def test_vggt4d_v2_cache_and_plain_vggt(scene, tmp_path, monkeypatch, capsys):
    """VGGT4D: images taken from its cache, --thresh used when thresholds.json is absent; plain VGGT
    caches have no dynamic_score and are skipped."""
    paths, cfg, names, gt, _ = scene
    vggt4d_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{SCENE}.npz", gt, names)
    p = tmp_path / "cache" / "vggt" / "sintel" / f"{SCENE}.npz"
    p.parent.mkdir(parents=True)
    np.savez_compressed(p, depth=np.ones((len(names), *OUT_HW), np.float32), **common(names))
    calls = capture(monkeypatch)
    mf.main(["--paths", paths, "--scenes", SCENE, "--models", "vggt", "vggt4d", "--thresh", "0.4"])
    assert "skip vggt: no dynamic_score" in capsys.readouterr().out
    _, frames, images, g, valid, entries, *_, image_source = calls[0]
    (e,) = entries
    assert e["model"] == "vggt4d" and e["thresh"] == 0.4 and e["source"] == "--thresh"
    assert image_source == "vggt4d cache" and (images[..., 0] == 200).all()
    pred = mf.binarize(e["score"], e["thresh"])
    assert (pred == ~g).all()                              # the inverted score shows as FP + missed

    calls.clear()                                          # a uint8 0/1 mask field is used as is
    mf.main(["--paths", paths, "--scenes", SCENE, "--models", "vggt4d", "--score_key", "dyn_mask_refined"])
    (e,) = calls[0][5]
    assert e["binary"] and e["score"].dtype == bool and e["source"] == "mask" and (e["score"] == calls[0][3]).all()


def test_frame_mismatch_skips_model(scene, tmp_path, monkeypatch, capsys):
    paths, cfg, names, gt, _ = scene
    easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{SCENE}.npz", gt, names)
    vggt4d_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{SCENE}.npz", gt[:5], names[:5])
    calls = capture(monkeypatch)
    mf.main(["--paths", paths, "--scenes", SCENE, "--models", "easi3r", "vggt4d"])
    assert "skip vggt4d: frames / resolution differ from easi3r" in capsys.readouterr().out
    assert [e["model"] for e in calls[0][5]] == ["easi3r"]


def test_pick_threshold_and_score_keys():
    th = {"easi3r": {"dynamic_score_unnorm": 0.05}, "vggt4d": 0.3}
    assert mf.pick_threshold(th, "easi3r", "dynamic_score_unnorm", 0.5) == (0.05, "thresholds.json")
    assert mf.pick_threshold(th, "easi3r", "dynamic_score", 0.5) == (0.5, "--thresh")
    assert mf.pick_threshold(th, "vggt4d", "dynamic_score", 0.5) == (0.3, "thresholds.json")
    assert mf.pick_threshold(th, "vggt4d", "dynamic_score_raw", 0.5) == (0.5, "--thresh")
    assert mf.pick_threshold({}, "vggt4d", "dynamic_score", 0.7) == (0.7, "--thresh")
    assert mf.parse_score_keys(None) == ("dynamic_score", {})
    assert mf.parse_score_keys(["k", "easi3r=k2"]) == ("k", {"easi3r": "k2"})


def test_confusion_overlay_colours():
    gt = np.array([[1, 1, 0, 0, 0]], bool)
    pred = np.array([[1, 0, 1, 0, 1]], bool)
    valid = np.array([[1, 1, 1, 1, 0]], bool)
    img = np.full((1, 5, 3), 255, np.uint8)
    o = mf.confusion_overlay(img, pred, gt, valid)
    assert tuple(o[0, 0]) == mf.COLORS["tp"] and tuple(o[0, 1]) == mf.COLORS["fn"]
    assert tuple(o[0, 2]) == mf.COLORS["fp"] and tuple(o[0, 4]) == mf.COLORS["invalid"]
    assert o[0, 3, 0] == o[0, 3, 1] == o[0, 3, 2] < 255    # true negative: dimmed grey image


def test_choose_frames():
    valid = np.ones((30, 2, 2), bool)
    valid[-1] = False
    idx = mf.choose_frames(valid, 4)
    assert list(idx) == [0, 9, 19, 28]
    assert list(mf.choose_frames(np.zeros((3, 2, 2), bool), 4)) == [0, 1, 2]


# ----------------------------------------------------------------------------- heatmap colour range
def synthetic_derived(shape, thresh, top, seed=0):
    """Derived-score-like values: most pixels well below the tuned threshold, a dynamic blob up to `top`."""
    rng = np.random.default_rng(seed)
    s = (rng.random(shape) * 0.6 * thresh).astype(np.float32)
    s[..., : shape[-1] // 8] = rng.uniform(0.5 * top, top, s[..., : shape[-1] // 8].shape)
    return s


@pytest.mark.parametrize("key, thresh, top", [("vggt4d_global", 0.045, 0.12), ("easi3r_global", 0.060, 0.15)])
def test_heatmap_range_derived_scores_use_p99(key, thresh, top):
    s = synthetic_derived((4, 28, 64), thresh, top)
    vmin, vmax, label = mf.heatmap_range(s, key, thresh=thresh)
    assert vmin == 0.0 and vmax == pytest.approx(np.percentile(s, 99))
    assert thresh < vmax < top and vmax < 0.2                      # not the fixed 0-1 scale
    assert label == f"0–{vmax:.2g} (p99)"
    v95 = mf.heatmap_range(s, key, thresh=thresh, pct=95)
    assert v95[1] == pytest.approx(np.percentile(s, 95)) and v95[2].endswith("(p95)")
    assert mf.heatmap_range(s, key, thresh=thresh, mode="fixed") == (0.0, 1.0, "0–1 (fixed)")


def test_heatmap_range_cache_fields_binary_and_edge_cases():
    rng = np.random.default_rng(0)
    norm = rng.random((4, 28, 64)).astype(np.float32)               # per-frame normalised dynamic_score
    norm[:, 0, 0], norm[:, 0, 1] = 0, 1
    assert mf.heatmap_range(norm * 0.1, "dynamic_score", thresh=0.5) == (0.0, 1.0, "0–1")   # even if dim
    assert mf.heatmap_range(norm > 0.5, "dyn_mask_refined", binary=True)[:2] == (0.0, 1.0)
    unnorm = norm * 3 - 1                                             # outside [0,1]: old 1-99 percentile
    lo, hi, label = mf.heatmap_range(unnorm, "dynamic_score_unnorm", thresh=0.1)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(unnorm, [1, 99]))) and label.endswith("(p1–p99)")
    low = np.full((2, 4, 4), 0.01, np.float32)                        # p99 below the threshold: raised to it
    assert mf.heatmap_range(low, "vggt4d_global", thresh=0.045) == (0.0, 0.045, "0–0.045 (t > p99)")
    zero = np.zeros((2, 4, 4), np.float32)                            # static scene: non-degenerate range
    vmin, vmax, _ = mf.heatmap_range(zero, "easi3r_global")
    assert vmin == 0 and vmax > 0
    neg = np.linspace(-1, 1, 100, dtype=np.float32)                   # deprecated vggt4d_unnorm can go negative
    assert mf.heatmap_range(neg, "vggt4d_unnorm")[0] == pytest.approx(np.percentile(neg, 1))
    with pytest.raises(ValueError):
        mf.heatmap_range(low, "vggt4d_global", pct=0)
    with pytest.raises(ValueError):
        mf.heatmap_range(low, "vggt4d_global", mode="log")


def derived_scene(tmp_path, monkeypatch):
    """Easi3R v3 + VGGT4D v2 caches with fitted scales and tuned thresholds; the derived scores are replaced
    by synthetic real-data-like values (mostly below the threshold, up to 0.12 / 0.15), and 0.9 on the last frame, which is never
    plotted (no Sintel flow), so a range over all frames would be wrong."""
    from eval import mask_scores as ms
    from scripts import tune_mask_threshold as tm
    from tests.mask_cache_fixture import easi3r_cache as e_cache, sintel_scene, to_tokens, vggt4d_cache as v_cache
    from tests.mask_cache_fixture import write_paths as wp
    paths, cfg = wp(tmp_path)
    names, gt, _ = sintel_scene(cfg, SCENE, n=6)
    e_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{SCENE}.npz", names, SCENE, gt.astype(np.float32))
    v_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{SCENE}.npz", names, SCENE, to_tokens(gt))
    ms.prepare_score(cfg, "easi3r", "easi3r_global")
    ms.prepare_score(cfg, "vggt4d", "vggt4d_global")
    th = str(tmp_path / "cache" / "results" / "thresholds.json")
    tm.write_json_merged(th, "vggt4d", "vggt4d_global", 0.045)
    tm.write_json_merged(th, "easi3r", "easi3r_global", 0.060)
    real_load = mf.load_score

    def fake_load(z, key, prepared=None):
        s = real_load(z, key, prepared)
        if key not in ms.DERIVED_KEYS:
            return s
        thresh, top = {"vggt4d_global": (0.045, 0.12), "easi3r_global": (0.060, 0.15)}[key]
        out = synthetic_derived(s.shape, thresh, top)
        out[-1] = 0.9
        return out
    monkeypatch.setattr(mf, "load_score", fake_load)
    return paths, names


def test_derived_heatmap_range_over_plotted_frames_per_model(tmp_path, monkeypatch):
    paths, names = derived_scene(tmp_path, monkeypatch)
    calls = capture(monkeypatch)
    args = ["--paths", paths, "--scenes", SCENE, "--models", "vggt4d", "easi3r",
            "--score_key", "easi3r=easi3r_global", "vggt4d=vggt4d_global"]
    mf.main(args)
    _, frames, *_ = calls[0]
    entries = calls[0][5]
    assert names[-1] not in frames and len(frames) == 4
    for e in entries:                                      # one range per model, from its plotted frames
        vmin, vmax, label = e["vrange"]
        assert vmin == 0 and vmax == pytest.approx(np.percentile(e["score"], 99))
        assert e["thresh"] < vmax < 0.2 and label == f"0–{vmax:.2g} (p99)"
    assert entries[0]["vrange"] != entries[1]["vrange"]

    calls.clear()
    mf.main(args + ["--heatmap_range", "fixed"])
    assert all(e["vrange"] == (0.0, 1.0, "0–1 (fixed)") for e in calls[0][5])
    calls.clear()
    mf.main(args + ["--heatmap_pct", "90"])
    assert all(e["vrange"][1] == pytest.approx(np.percentile(e["score"], 90)) for e in calls[0][5])
    calls.clear()                                          # cache field dynamic_score keeps 0-1
    mf.main(["--paths", paths, "--scenes", SCENE, "--models", "vggt4d", "easi3r"])
    assert all(e["vrange"][:2] == (0.0, 1.0) for e in calls[0][5])
    with pytest.raises(SystemExit):
        mf.main(args + ["--heatmap_pct", "0"])


def test_derived_heatmap_png_and_threshold_marked_at_bottom(tmp_path, monkeypatch):
    paths, _ = derived_scene(tmp_path, monkeypatch)
    written = mf.main(["--paths", paths, "--scenes", SCENE, "--models", "vggt4d", "easi3r",
                       "--score_key", "easi3r=easi3r_global", "vggt4d=vggt4d_global"])
    assert len(written) == 1 and Image.open(written[0]).size[0] > 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    im = ax.imshow(np.zeros((2, 2)), vmin=0, vmax=0.12)
    cb = fig.colorbar(im)
    assert mf.mark_threshold(cb, 0.002, 0, 0.12)           # right at the bottom: still drawn and ticked
    line = cb.ax.lines[0]
    assert line.get_ydata()[0] == 0.002 and not line.get_clip_on()
    assert [t.get_text() for t in cb.ax.get_yticklabels()][-1] == "t"
    assert not mf.mark_threshold(cb, 0.5, 0, 0.12)        # outside the range: nothing to mark
    plt.close(fig)
