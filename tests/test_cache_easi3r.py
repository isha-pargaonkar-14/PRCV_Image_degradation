"""Tests for run/cache_easi3r.py with a fake Easi3R (no GPU, torch or Easi3R checkout needed)."""
import csv
import math
import os
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

from eval import run_mask_eval
from eval.run_realx3d_eval import vggt_like_resize
from run import cache_easi3r as ce
from run import easi3r_model as e3
from tests.fixtures import make_realx3d, make_sintel, make_tum
from tests.sintel_motion_fixture import COLS, ROWS, make_sintel_motion


# ---------------------------------------------------------------- helpers
def easi3r_view(native, nearest=True):
    """What Easi3R's load_images(size=512, crop=True) does to an (H,W) array, written out independently
    of ce.easi3r_geometry: long side -> 512, centre crop to multiples of 16 (4:3 if square)."""
    H1, W1 = native.shape
    S = max(W1, H1)
    W, H = int(round(W1 * 512 / S)), int(round(H1 * 512 / S))
    im = Image.fromarray(native).resize((W, H), Image.NEAREST if nearest else Image.BILINEAR)
    cx, cy = W // 2, H // 2
    halfw, halfh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
    if W == H:
        halfh = 3 * halfw / 4
    return np.asarray(im.crop((cx - halfw, cy - halfh, cx + halfw, cy + halfh)))


def per_frame_minmax(x):
    """Easi3R's per-frame normalisation (base_opt.py): each frame of (S,H,W) min-max scaled to [0,1]."""
    lo, hi = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
    return (x - lo) / (hi - lo + 1e-6)


def fake_runner(native_masks=None, calls=None):
    """Stand-in for e3.run_easi3r with its documented keys, shapes and ranges, built the way Easi3R builds
    its maps: four unscaled attention terms (attention-sized values, ~1e-3) -> e3.combine_terms (per-sequence
    min-max of each term, then the product) = score_unnorm -> per-frame min-max = score / score_raw.
    Only k_i_var varies: a weak background texture plus a bump on the native masks (or a ramp); the other
    three are constant except one pixel, so their scaled versions are ~0 / ~1 and drop out of the product."""
    def run(model, image_paths, repo, device="cuda", sam2_refine=False, **kw):
        if calls is not None:
            calls.append({"paths": list(image_paths), "sam2_refine": sam2_refine, "device": device})
        W, H = Image.open(image_paths[0]).size
        ramp = np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))
        if native_masks is None:
            nat = [0.4 * ramp for _ in image_paths]
        else:
            nat = [0.02 + 0.01 * ramp + 0.3 * m for m in native_masks]
        k_i_var = 1e-2 * (np.stack([easi3r_view(m.astype(np.float32)) for m in nat]) + 0.01)
        const = lambda v, corner: np.where(np.arange(k_i_var.size).reshape(k_i_var.shape) == 0, corner, v)
        terms = {"cross_att_k_i_mean": const(2e-3, 3e-3), "cross_att_k_i_var": k_i_var,
                 "cross_att_k_j_mean": const(2e-3, 1e-3), "cross_att_k_j_var": const(5e-4, 8e-4)}
        terms = {k: v.astype(np.float32) for k, v in terms.items()}
        unnorm = e3.combine_terms(terms).astype(np.float32)
        score = per_frame_minmax(unnorm).astype(np.float32)
        return {"score": score, "score_raw": score ** 2, "score_unnorm": unnorm, "terms": terms,
                "mask": score > 0.5, "threshold": 0.5, "image_hw": score.shape[1:],
                "scene_graph": e3.scene_graph_for(len(image_paths)),
                "n_pairs": e3.count_pairs(len(image_paths)), "instances": list(image_paths)}
    return run


@pytest.fixture
def fake_e3(monkeypatch):
    calls = []
    monkeypatch.setattr(e3, "load_model", lambda repo, weights, device="cuda": "model")
    monkeypatch.setattr(e3, "repo_commit", lambda repo: "abc123")
    monkeypatch.setattr(e3, "run_easi3r", fake_runner(calls=calls))
    return calls


def write_cfg(tmp_path, **roots):
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump({**{k: str(v) for k, v in roots.items()}, "cache_root": str(tmp_path / "cache")}))
    return str(p)


def fake_vggt_cache(cache_root, dataset, seq, hw, **override):
    """What run/cache_vggt(_dynamic).py writes, reduced to the fields cache_easi3r reads."""
    d = os.path.join(cache_root, "vggt", dataset)
    os.makedirs(d, exist_ok=True)
    f = dict(frame_names=np.array(seq.frame_names), condition=seq.condition, scene=seq.scene,
             depth=np.ones((len(seq), *hw), np.float32))
    if hasattr(seq, "frame_indices"):
        f["frame_indices"] = np.asarray(seq.frame_indices, np.int64)
    f.update(override)
    np.savez_compressed(os.path.join(d, seq.name + ".npz"), **f)


def sintel_setup(tmp_path, n=50, wh=(64, 28)):
    from data.sintel import load_sequence
    make_sintel(str(tmp_path / "sintel"), n=n, wh=wh)
    cfg = write_cfg(tmp_path, sintel_root=tmp_path / "sintel")
    seq = load_sequence(str(tmp_path / "sintel"), "alley_2", max_frames=30)
    return cfg, seq


# ---------------------------------------------------------------- pairing / geometry
def test_pair_counts():
    assert e3.count_pairs(30) == 250                         # 2 * (29 + 27 + 25 + 23 + 21)
    for n in range(11, 61):
        assert e3.count_pairs(n) == 10 * n - 50              # linear in n for the default graph
    assert e3.scene_graph_for(5) == "swinstride-2-noncyclic" and e3.count_pairs(5) == 2 * (4 + 2)
    assert e3.count_pairs(30, "swin-5-noncyclic") == 2 * (29 + 28 + 27 + 26 + 25)


@pytest.mark.parametrize("wh,box,easi3r_hw", [
    ((1024, 436), (0, 5, 512, 213), (208, 512)),              # Sintel: 5 rows cropped top / bottom
    ((640, 480), (0, 0, 512, 384), (384, 512)),               # TUM: no crop
    ((512, 512), (0, 64, 512, 448), (384, 512)),              # square -> 4:3
    ((64, 28), (0, 0, 512, 224), (224, 512)),                 # test fixture (upsampled)
])
def test_easi3r_geometry(wh, box, easi3r_hw):
    _, b = ce.easi3r_geometry(wh)
    assert b == box
    assert easi3r_view(np.zeros(wh[::-1], np.uint8)).shape == easi3r_hw == (b[3] - b[1], b[2] - b[0])


@pytest.mark.parametrize("wh", [(1024, 436), (640, 480), (64, 28), (300, 500), (333, 222)])
def test_vggt_like_resize_float_matches_isha(wh):
    x = np.random.default_rng(0).integers(0, 255, wh[::-1], dtype=np.uint8)
    hw = ce.vggt_hw(wh)
    np.testing.assert_array_equal(ce.vggt_like_resize_float(x, hw, Image.NEAREST), vggt_like_resize(x, hw))
    with pytest.raises(ValueError, match="expected VGGT"):
        ce.vggt_like_resize_float(x, (hw[0] + 14, hw[1]))
    assert ce.vggt_hw((1024, 436)) == (224, 518) and ce.vggt_hw((640, 480)) == (392, 518)


@pytest.mark.parametrize("wh", [(1024, 436), (640, 480), (300, 500)])
def test_resampling_round_trip(wh):
    """A native-resolution box seen through Easi3R's crop and mapped back lands where vggt_like_resize
    puts the same box (score bilinear, mask nearest)."""
    W, H = wh
    native = np.zeros((H, W), np.uint8)
    native[H // 4:H // 2, W // 3:2 * W // 3] = 1
    hw = ce.vggt_hw(wh)
    expect = vggt_like_resize(native, hw) > 0
    e_mask = easi3r_view(native)[None] > 0
    e_score = easi3r_view(native.astype(np.float32), nearest=False)[None]
    score, mask = ce.to_vggt_res(e_score, e_mask, wh, hw)
    assert score.shape == mask.shape == (1, *hw) and score.dtype == np.float32 and mask.dtype == bool
    assert 0 <= score.min() and score.max() <= 1
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    assert iou(mask[0], expect) > 0.95 and iou(score[0] > 0.5, expect) > 0.95


def test_cropped_rows_are_edge_padded():
    wh = (1024, 436)                                          # Easi3R crops 5 resized rows top + bottom
    e = np.zeros((1, 208, 512), np.float32)
    e[0, 0], e[0, -1] = 0.7, 0.3
    score, _ = ce.to_vggt_res(e, e > 0.5, wh, ce.vggt_hw(wh))
    np.testing.assert_allclose(score[0, 0], 0.7, atol=1e-5)
    np.testing.assert_allclose(score[0, -1], 0.3, atol=1e-5)
    with pytest.raises(ValueError, match="expected"):
        ce.uncrop_to_native(np.zeros((200, 512), np.float32), wh, Image.BILINEAR)


def test_wrapper_guards(tmp_path):
    with pytest.raises(FileNotFoundError, match="not an Easi3R checkout"):
        with e3.in_repo(str(tmp_path)):
            pass
    with pytest.warns(UserWarning, match="could not read the git commit"):
        assert e3.repo_commit(str(tmp_path / "nowhere")) == "unknown"
    os.makedirs(tmp_path / "Easi3R" / "dust3r")
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        e3.load_model(str(tmp_path / "Easi3R"), e3.CHECKPOINTS["dust3r"])
    assert os.path.basename(e3.default_repo()) == "Easi3R"


# ---------------------------------------------------------------- frame matching
def test_dry_run_needs_no_torch(tmp_path, capsys, monkeypatch):
    cfg, seq = sintel_setup(tmp_path)
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    ce.main(["--paths", cfg, "--dataset", "sintel", "--dry_run"])
    out = capsys.readouterr().out
    assert "frames OK" in out and "250 pairs" in out and "64x28 -> easi3r 512x224 -> vggt 518x224" in out
    assert "torch" not in sys.modules
    assert not (tmp_path / "cache" / "easi3r").exists()


def test_dry_run_reports_problems(tmp_path, capsys):
    cfg, _ = sintel_setup(tmp_path)                           # no VGGT cache at all
    ce.main(["--paths", cfg, "--dataset", "sintel", "--dry_run"])
    out = capsys.readouterr().out
    assert "PROBLEM: no reference cache" in out and "1 sequence(s) would fail" in out


def test_missing_reference_cache_fails(tmp_path, fake_e3):
    cfg, _ = sintel_setup(tmp_path)
    with pytest.raises(FileNotFoundError, match="run VGGT on this sequence first"):
        ce.main(["--paths", cfg, "--dataset", "sintel"])
    assert fake_e3 == []


@pytest.mark.parametrize("override,match", [
    ("names", "frames differ"),
    ("short", "frames differ"),
    ("indices", "frame_indices differ"),
    ("condition", "condition 'dynamic'"),
    ("hw", "VGGT resolution"),
])
def test_mismatch_fails_loudly(tmp_path, fake_e3, override, match):
    cfg, seq = sintel_setup(tmp_path)
    names = list(seq.frame_names)
    kw = {"names": dict(frame_names=np.array(names[:5] + ["frame_9999"] + names[6:])),
          "short": dict(frame_names=np.array(names[:-1])),
          "indices": dict(frame_indices=np.asarray(seq.frame_indices) + 1),
          "condition": dict(condition="dynamic__haze_3"),
          "hw": dict(depth=np.ones((30, 210, 518), np.float32))}[override]
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518), **kw)
    with pytest.raises((ce.FrameMismatchError, ValueError), match=match):
        ce.main(["--paths", cfg, "--dataset", "sintel"])
    assert fake_e3 == [] and not (tmp_path / "cache" / "easi3r").exists()


def test_tum_stride_mismatch_hint(tmp_path, fake_e3):
    from data.tum import load_sequence
    make_tum(str(tmp_path / "tum"), n_rgb=200)
    cfg = write_cfg(tmp_path, tum_root=tmp_path / "tum")
    seq = load_sequence(str(tmp_path / "tum"), "fr3_walking_xyz", num_frames=30, stride=2)
    fake_vggt_cache(str(tmp_path / "cache"), "tum", seq, ce.vggt_hw((64, 48)))
    with pytest.raises(ce.FrameMismatchError, match="step 2"):
        ce.main(["--paths", cfg, "--dataset", "tum"])                 # default stride 10
    ce.main(["--paths", cfg, "--dataset", "tum", "--tum_stride", "2"])
    z = np.load(tmp_path / "cache" / "easi3r" / "tum" / "fr3_walking_xyz.npz", allow_pickle=False)
    assert list(z["frame_names"]) == list(seq.frame_names)
    np.testing.assert_array_equal(z["frame_indices"], seq.frame_indices)
    assert fake_e3[0]["paths"] == seq.image_paths


# ---------------------------------------------------------------- outputs
def test_sintel_outputs(tmp_path, fake_e3):
    cfg, seq = sintel_setup(tmp_path)
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518))
    ce.main(["--paths", cfg, "--dataset", "sintel"])
    out = tmp_path / "cache" / "easi3r" / "sintel"
    assert os.listdir(out) == ["alley_2.npz"]                         # same name as the VGGT cache
    z = np.load(out / "alley_2.npz", allow_pickle=False)
    for k in ("dynamic_score", "dynamic_score_raw", "dynamic_score_unnorm", "dynamic_mask_easi3r"):
        assert z[k].shape == (30, 224, 518)
    for k in ("dynamic_score", "dynamic_score_raw", "dynamic_score_unnorm"):
        assert z[k].dtype == np.float32 and 0 <= z[k].min() and z[k].max() <= 1
    terms = [f"easi3r_term_{t}" for t in e3.TERMS]
    assert dict(zip(z["score_fields"], z["score_normalization"])) == {
        "dynamic_score": "per_frame_minmax", "dynamic_score_raw": "per_frame_minmax",
        "dynamic_score_unnorm": "per_sequence_factors", **{t: "none" for t in terms}}
    assert set(z["score_fields"]) == {k for k in z.files if k.startswith(("dynamic_score", "easi3r_term_"))}
    for t in terms:                                                   # unscaled, float16, not clipped to [0,1]
        assert z[t].shape == (30, 224, 518) and z[t].dtype == np.float16 and z[t].max() < 0.05
    assert int(z["cache_version"]) == 3
    assert z["dynamic_score"].dtype == np.float32 and z["dynamic_mask_easi3r"].dtype == bool
    assert 0 <= z["dynamic_score"].min() and z["dynamic_score"].max() <= 1
    assert z["dynamic_score"][:, :, 0].mean() < 0.05 and z["dynamic_score"][:, :, -1].mean() > 0.95  # ramp kept
    assert bool(z["sam2_refine"]) is False and str(z["easi3r_commit"]) == "abc123"
    assert list(z["frame_names"]) == list(seq.frame_names) and len(z["frame_indices"]) == 30
    assert (str(z["condition"]), str(z["scene"]), str(z["dataset"])) == ("dynamic", "alley_2", "sintel")
    assert float(z["runtime_s"]) >= 0 and str(z["backbone"]) == "dust3r" and int(z["n_pairs"]) == 250
    assert list(z["native_wh"]) == [64, 28] and list(z["easi3r_hw"]) == [224, 512]
    assert fake_e3[0]["sam2_refine"] is False and fake_e3[0]["device"] == "cuda"

    fake_e3.clear()                                                   # cached -> skipped ...
    ce.main(["--paths", cfg, "--dataset", "sintel"])
    assert fake_e3 == []
    ce.main(["--paths", cfg, "--dataset", "sintel", "--overwrite", "--sam2_refine"])   # ... unless --overwrite
    assert fake_e3[0]["sam2_refine"] is True
    assert bool(np.load(out / "alley_2.npz")["sam2_refine"]) is True


def test_order_mismatch_from_easi3r_fails(tmp_path, fake_e3, monkeypatch):
    cfg, seq = sintel_setup(tmp_path)
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518))
    run = fake_runner()
    monkeypatch.setattr(e3, "run_easi3r", lambda *a, **k: {**run(*a, **k), "instances": list(reversed(a[1]))})
    with pytest.raises(ce.FrameMismatchError, match="different order"):
        ce.main(["--paths", cfg, "--dataset", "sintel"])


def test_exif_rotation_refused(tmp_path):
    p = str(tmp_path / "rot.jpg")
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (8, 6)).save(p, exif=exif)
    with pytest.raises(ValueError, match="EXIF orientation"):
        ce.native_size([p])


# ---------------------------------------------------------------- unscaled terms
def test_terms_reproduce_unnorm(tmp_path, fake_e3):
    """combine_terms on the stored float16 terms (at VGGT's resolution) gives dynamic_score_unnorm back."""
    cfg, seq = sintel_setup(tmp_path, wh=(1024, 436))                 # with Easi3R's 5-row crop
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518))
    ce.main(["--paths", cfg, "--dataset", "sintel"])
    z = np.load(tmp_path / "cache" / "easi3r" / "sintel" / "alley_2.npz", allow_pickle=False)
    terms = {t: z[f"easi3r_term_{t}"].astype(np.float32) for t in e3.TERMS}
    diff = np.abs(e3.combine_terms(terms) - z["dynamic_score_unnorm"])
    assert diff.mean() < 1e-3 and (diff > 0.02).mean() < 0.01
    # another normalisation, no GPU: a fixed scale per term instead of min-max
    fixed = e3.combine_terms(terms, normalize=lambda x: x / 4e-3)
    assert fixed.shape == (30, 224, 518) and not np.allclose(fixed, z["dynamic_score_unnorm"])


def test_combine_terms_matches_easi3r_formula():
    rng = np.random.default_rng(0)
    t = {k: rng.uniform(1e-4, 3e-3, (3, 4, 5)).astype(np.float32) for k in e3.TERMS}
    n = {k: (v - v.min()) / (v.max() - v.min()) for k, v in t.items()}
    ref = ((1 - n["cross_att_k_i_mean"]) * n["cross_att_k_i_var"] * n["cross_att_k_j_mean"]
           * (1 - n["cross_att_k_j_var"]))
    np.testing.assert_allclose(e3.combine_terms(t), ref, rtol=1e-5)
    # Easi3R min-maxes all 144 channels globally before averaging them: affine, so it commutes with the mean
    raw = rng.uniform(0, 1e-2, (3, 4, 5, 144))
    easi3r = ((raw - raw.min()) / (raw.max() - raw.min())).mean(-1)
    np.testing.assert_allclose(e3.minmax_sequence(easi3r), e3.minmax_sequence(raw.mean(-1)), atol=1e-5)
    assert not e3.minmax_sequence(np.full((2, 2), 3e-3)).any()                 # constant term -> 0, no NaN


def test_float16_check():
    with pytest.warns(UserWarning, match="below float16's smallest normal"):
        ce.check_fp16("t", np.full((2, 3), 1e-6, np.float32))
    with pytest.warns(UserWarning, match="overflow float16"):
        ce.check_fp16("t", np.full((2, 3), 1e5, np.float32))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ce.check_fp16("t", np.array([0.0, 1e-3, 2e-3], np.float32))   # zeros and attention-sized values are fine


# ---------------------------------------------------------------- run_mask_eval reads the output
def test_run_mask_eval_reads_sintel_output(tmp_path, monkeypatch):
    from data.sintel import load_sequence
    root = str(tmp_path / "sintel")
    names = make_sintel_motion(root, n=4, static_frames=(1,))
    cfg = write_cfg(tmp_path, sintel_root=root)
    with pytest.warns(UserWarning, match="only 4 frames"):
        seq = load_sequence(root, "alley_2", max_frames=30)
    fake_vggt_cache(str(tmp_path / "cache"), "sintel", seq, (224, 518))
    native = []
    for i in range(4):
        m = np.zeros((28, 64), bool)
        if i != 1:
            m[ROWS, COLS] = True                                      # Easi3R "finds" the moving square
        native.append(m)
    monkeypatch.setattr(e3, "load_model", lambda *a, **k: "model")
    monkeypatch.setattr(e3, "repo_commit", lambda repo: "abc123")
    monkeypatch.setattr(e3, "run_easi3r", fake_runner(native))

    with pytest.warns(UserWarning, match="only 4 frames"):
        ce.main(["--paths", cfg, "--dataset", "sintel"])
    results = tmp_path / "cache" / "results"

    def evaluate(*extra):
        run_mask_eval.main(["--paths", cfg, "--model", "easi3r", "--dataset", "sintel", *extra])

    def frames(name):
        with open(results / name) as fh:
            rows = list(csv.DictReader(fh))
        assert all(r["model"] == "easi3r" for r in rows)
        return [r for r in rows if r["level"] == "frame"]

    evaluate()                                                        # default: dynamic_score > 0.5
    f = frames("masks_sintel_easi3r.csv")
    assert [r["frame"] for r in f] == names and {r["score_key"] for r in f} == {"dynamic_score"}
    assert float(f[0]["iou"]) > 0.95 and float(f[0]["fpr"]) < 0.01
    # the static frame: per-frame min-max stretches its weak background to [0,1] -> false positives
    assert float(f[1]["fpr"]) > 0.3

    evaluate("--score_key", "dynamic_score_unnorm", "--dyn_thresh", "0.45")
    f = frames("masks_sintel_easi3r__dynamic_score_unnorm__t0.45.csv")
    assert float(f[0]["iou"]) > 0.95 and float(f[1]["fpr"]) == 0.0   # one threshold, static frame clean
    assert float(f[0]["dyn_thresh"]) == 0.45

    for t in ("0.1", "0.9"):                                          # binary mask: threshold ignored
        evaluate("--score_key", "dynamic_mask_easi3r", "--dyn_thresh", t)
        f = frames("masks_sintel_easi3r__dynamic_mask_easi3r.csv")
        assert all(math.isnan(float(r["dyn_thresh"])) for r in f)
        assert float(f[0]["iou"]) > 0.95 and float(f[1]["fpr"]) > 0.3
    per_scene = ["masks_sintel_easi3r.csv", "masks_sintel_easi3r__dynamic_mask_easi3r.csv",
                 "masks_sintel_easi3r__dynamic_score_unnorm__t0.45.csv"]
    assert sorted(os.listdir(results)) == sorted(per_scene + ["pooled_" + n for n in per_scene])  # nothing overwritten


def test_run_mask_eval_reads_realx3d_output(tmp_path, fake_e3):
    from data.realx3d import load_sequence
    root = str(tmp_path / "realx3d")
    make_realx3d(root, n=40)
    img_dir = os.path.join(root, "data_4", "lowlight", "Akikaze", "train")
    for i in range(1, 41):
        Image.new("RGB", (48, 32)).save(os.path.join(img_dir, f"{i:04d}.JPG"))
    cfg = write_cfg(tmp_path, realx3d_root=root)
    seq = load_sequence(root, "lowlight", "Akikaze", "train", max_frames=30)
    fake_vggt_cache(str(tmp_path / "cache"), "realx3d", seq, ce.vggt_hw((48, 32)))   # no frame_indices

    ce.main(["--paths", cfg, "--dataset", "realx3d"])
    f = tmp_path / "cache" / "easi3r" / "realx3d" / "lowlight__Akikaze__train.npz"
    z = np.load(f, allow_pickle=False)
    assert "frame_indices" not in z.files and str(z["condition"]) == "lowlight" and str(z["split"]) == "train"
    assert z["dynamic_score"].shape == (30, *ce.vggt_hw((48, 32)))

    run_mask_eval.main(["--paths", cfg, "--model", "easi3r", "--dataset", "realx3d"])
    with open(tmp_path / "cache" / "results" / "masks_realx3d_easi3r.csv") as fh:
        s = [r for r in csv.DictReader(fh) if r["level"] == "sequence"][0]
    assert abs(float(s["fpr"]) - (z["dynamic_score"] > 0.5).mean()) < 1e-9 and 0.3 < float(s["fpr"]) < 0.7


def test_vggt4d_cache_as_reference(tmp_path, fake_e3):
    """--ref_model vggt4d with the fields run/cache_vggt4d.py writes (float16 dynamic_score, uint8 masks,
    depth, gt_fields from run/cache_vggt_dynamic.py incl. frame_indices)."""
    from run.cache_vggt_dynamic import build_parser, gt_fields
    cfg, seq = sintel_setup(tmp_path)
    d = tmp_path / "cache" / "vggt4d" / "sintel"
    d.mkdir(parents=True)
    S, hw = len(seq), (224, 518)
    np.savez_compressed(d / "alley_2.npz", dynamic_score=np.zeros((S, *hw), np.float16),
                        dyn_mask_stage1=np.zeros((S, *hw), np.uint8), depth=np.ones((S, *hw), np.float32),
                        **gt_fields(seq, "sintel", build_parser().parse_args(["--paths", cfg])))
    ce.main(["--paths", cfg, "--dataset", "sintel", "--ref_model", "vggt4d"])
    z = np.load(tmp_path / "cache" / "easi3r" / "sintel" / "alley_2.npz", allow_pickle=False)
    assert str(z["ref_model"]) == "vggt4d" and z["dynamic_score"].shape == (S, *hw)
    np.testing.assert_array_equal(z["frame_indices"], seq.frame_indices)


def test_checkpoint_with_argparse_namespace_loads(tmp_path):
    """DUSt3R checkpoints pickle an argparse.Namespace; torch >= 2.6 (weights_only=True) needs it allowlisted."""
    import argparse
    import torch
    from run.easi3r_model import checkpoint_safe_globals
    p = tmp_path / "ckpt.pth"
    torch.save({"args": argparse.Namespace(model="AsymmetricCroCo3DStereo()"), "model": {"w": torch.ones(2)}}, p)
    with checkpoint_safe_globals():
        ck = torch.load(p, map_location="cpu")
    assert ck["args"].model == "AsymmetricCroCo3DStereo()" and ck["model"]["w"].tolist() == [1.0, 1.0]
