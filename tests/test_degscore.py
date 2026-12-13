"""
Week 4 degradation-aware masking: degscore/ (cues, scorer, labels, correction), run/cache_degscore.py,
scripts/fit_degscore.py, run/cache_vggt4d_corrected.py (fake VGGT4D), scripts/final_degradation_eval.py.
Fake data only (no GPU).

Usage:
    python -m pytest tests/test_degscore.py -q
"""
import csv
import os

import numpy as np
import pytest
import yaml
from scipy.ndimage import gaussian_filter

from degscore import cues as C
from degscore.scorer import DegradationScorer, fit_logreg, sigmoid, variant_names, variant_spec

S, H, W = 6, 98, 126                         # VGGT-like grid, kept small
PATCH = (slice(28, 70), slice(35, 91))


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def texture(rng, s=S):
    x = gaussian_filter(rng.random((s, H, W, 3)), sigma=(0, 1.2, 1.2, 0))
    x = (x - x.min()) / (x.max() - x.min())
    return (0.15 + 0.7 * x).astype(np.float32)


def blur(img, sigma=3.5):
    return gaussian_filter(img, sigma=(0, sigma, sigma, 0)).astype(np.float32)


# ----------------------------------------------------------------------------- cues
def test_cues_point_the_right_way():
    rng = np.random.default_rng(0)
    img = texture(rng, 2)
    conf = np.full((2, H, W), 5.0, np.float32)
    base = {k: float(np.median(v)) for k, v in C.compute_cues(img, conf).items()}
    assert set(base) == set(C.CUES)

    def cue(x, name, c=conf):
        return float(np.median(C.compute_cues(x, c, cues=(name,))[name]))
    assert cue(blur(img), "blur") > base["blur"] + 0.5
    assert cue(0.4 * img + 0.6, "dark_channel") > base["dark_channel"] + 0.3                   # haze -> airlight
    assert cue(0.1 * img, "darkness") > base["darkness"] + 0.3
    assert cue(np.clip(img * 3, 0, 1), "clipping") > base["clipping"] + 0.2
    assert cue(np.clip(img + rng.normal(0, 0.08, img.shape), 0, 1).astype(np.float32), "noise") > base["noise"]
    assert cue(img, "vggt_conf", conf / 4) > base["vggt_conf"]                                  # lower confidence
    u8 = (img * 255).astype(np.uint8).transpose(0, 3, 1, 2)                                     # (S,3,H,W) uint8
    assert np.allclose(C.compute_cues(u8, None, cues=("darkness",))["darkness"],
                       C.compute_cues(img, None, cues=("darkness",))["darkness"], atol=0.01)
    assert "vggt_conf" not in C.compute_cues(img, None)
    with pytest.raises(ValueError):
        C.compute_cues(img, None, cues=("sharpness",))


# ----------------------------------------------------------------------------- scorer
def test_logreg_and_rule():
    from eval.mask import auroc
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.random(n) < 0.3
    feats = {"blur": rng.normal(0, 1, n) + 2.5 * y, "noise": rng.normal(0, 1, n)}
    lr = DegradationScorer.fit(feats, y, "logreg", ["blur", "noise"])
    s = lr.score_features(np.stack([feats["blur"], feats["noise"]], 1))
    assert auroc(s, y) > 0.95 and abs(lr.params["w"][1]) < 0.3 * lr.params["w"][0]
    rule = DegradationScorer.fit(feats, y, "rule", ["blur", "noise"])
    r = rule.score_features(np.stack([feats["blur"], feats["noise"]], 1))
    assert 0 <= r.min() and r.max() <= 1 and auroc(r, y) > 0.8
    flat = {"blur": feats["blur"], "clip": np.where(y, 0.3, 0.0)}             # 0 on every clean pixel
    rc = DegradationScorer.fit(flat, y, "rule", ["blur", "clip"])
    assert auroc(rc.score_features(np.stack([flat["blur"], flat["clip"]], 1)), y) > 0.95   # ties are not extreme
    back = DegradationScorer.from_dict(lr.to_dict())
    grid = {"blur": rng.normal(0, 1, (2, 3, 4)), "noise": np.full((2, 3, 4), np.nan)}
    assert np.isnan(back.score(grid)).all()                                     # NaN cue -> NaN score
    w, b = fit_logreg(np.array([[-1.0], [1.0]] * 50), np.array([False, True] * 50), l2=1e-2)
    assert w[0] > 0 and sigmoid(w[0] + b) > 0.8
    assert variant_names(("a", "b")) == ["full", "rule", "-a", "-b", "only_a", "only_b"]
    assert variant_spec("-a", ("a", "b")) == ("logreg", ["b"])
    with pytest.raises(ValueError):
        variant_spec("nope")


def test_correct_mask():
    from degscore.data import correct_mask
    m = np.array([[True, True, False]])
    d = np.array([[0.9, np.nan, 0.9]], np.float32)
    assert correct_mask(m, d, 0.5).tolist() == [[False, True, False]]          # NaN degradation keeps the pixel


# ----------------------------------------------------------------------------- end to end
def scene_names():
    from data.splits import partition
    out = {}
    for i in range(200):
        s = f"Scene{i}"
        out.setdefault(partition("realx3d", s), s)
        if len(out) == 2:
            return out["train"], out["heldout"]
    raise RuntimeError("no train + held-out scene names")


def vggt4d_cache(path, images, flag, condition, scene, split, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c2w = np.tile(np.eye(4), (S, 1, 1))
    c2w[:, 0, 3] = 0.1 * np.arange(1, S + 1)
    np.savez_compressed(path, images=(images * 255).astype(np.uint8).transpose(0, 3, 1, 2),
                        depth_conf=np.full((S, H, W), 5.0, np.float32), depth=np.ones((S, H, W), np.float32),
                        dyn_mask_stage1=flag.astype(np.uint8), dyn_mask_refined=flag.astype(np.uint8),
                        dynamic_score=flag.astype(np.float16), dyn_threshold=0.5,
                        extrinsic=np.linalg.inv(c2w)[:, :3, :4].astype(np.float32),
                        extrinsic_stage1=np.linalg.inv(c2w)[:, :3, :4].astype(np.float32),
                        intrinsic=np.tile(np.eye(3), (S, 1, 1)).astype(np.float32), gt_c2w=c2w,
                        frame_names=np.array([f"{i:04d}" for i in range(S)]), condition=condition, scene=scene,
                        split=split, runtime_s=1.0, layer_qq_mean=np.zeros((S, 2, 7, 9), np.float16),
                        **(extra or {}))


@pytest.fixture
def world(tmp_path):
    """Two RealX3D scenes (train / held-out): clean capture, blurred capture (flags everything), and a synthetic
    blurred patch (flags the patch). VGGT4D flags exactly the blurred pixels: every flag is degradation."""
    from data import static_synth as ss
    from data.degraded import MASK_FILE, condition_dir
    cache = str(tmp_path / "cache")
    rng = np.random.default_rng(2)
    train, held = scene_names()
    region = np.zeros((S, H, W), bool)
    region[:, PATCH[0], PATCH[1]] = True
    for scene in (train, held):
        clean = texture(rng)
        vggt4d_cache(os.path.join(cache, "vggt4d", "realx3d", f"motion_mild__{scene}__val.npz"), clean,
                     np.zeros((S, H, W), bool), "motion_mild", scene, "val")
        vggt4d_cache(os.path.join(cache, "vggt4d", "realx3d", f"motion_mild__{scene}__train.npz"), blur(clean),
                     np.ones((S, H, W), bool), "motion_mild", scene, "train")
        cond = "static__defocus_blur_5__patch"
        img = clean.copy()
        img[region] = blur(clean)[region]
        vggt4d_cache(ss.synth_cache_path(cache, "vggt4d", scene, cond), img, region, cond, scene, "val",
                     extra={"source_condition": "motion_mild"})
        d = condition_dir(cache, ss.DATASET, scene, cond)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, MASK_FILE), mask_vggt=region)
    cfg = tmp_path / "paths.yaml"
    cfg.write_text(yaml.safe_dump({"cache_root": cache, "vggt4d_root": str(tmp_path), "vggt4d_ckpt": "x"}))
    return {"cache": cache, "cfg": str(cfg), "train": train, "held": held, "tmp": tmp_path, "region": region}


def test_pipeline_end_to_end(world, capsys):
    from degscore.data import labelled_sequences
    from run import cache_degscore
    from scripts import final_degradation_eval as fe
    from scripts import fit_degscore
    cache = world["cache"]
    assert cache_degscore.main(["--paths", world["cfg"], "--datasets", "realx3d", "realx3d_synth"])
    items = labelled_sequences(cache, ("realx3d", "realx3d_synth"), partitions=("train",))
    assert {(i["source"], i["label"]) for i in items} == {("realx3d", 0), ("realx3d", 1),
                                                         ("synthetic_static", "region")}
    assert all(i["scene"] == world["train"] for i in items)                       # held-out scene never used
    assert next(i for i in items if i["label"] == 1)["type"] == "motion_blur"

    doc = fit_degscore.main(["--paths", world["cfg"], "--datasets", "realx3d", "realx3d_synth",
                             "--specs", "vggt4d:dyn_mask_stage1", "--pixels_per_class", "3000"])
    out = capsys.readouterr().out
    assert "WARNING" in out                                                       # no Sintel: tau unconstrained
    assert set(doc["scorers"]) == set(variant_names(C.CUES))
    fit = {r["variant"]: r for r in read_csv(os.path.join(cache, "results", "degscore_fit.csv"))}
    assert float(fit["full"]["train_auroc"]) > 0.9 and float(fit["only_blur"]["train_auroc"]) > 0.9
    assert float(fit["rule"]["train_auroc"]) > 0.9
    assert float(fit["only_clipping"]["train_auroc"]) == pytest.approx(0.5)     # constant cue: no signal
    tau = doc["tau"]["full"]["vggt4d:dyn_mask_stage1"]
    assert tau < 1                                                                # correcting helps here
    assert os.path.exists(os.path.join(cache, "results", "degscore_tau.csv"))

    res = fe.main(["--paths", world["cfg"], "--sections", "score", "masks", "--datasets", "realx3d",
                   "realx3d_synth", "--specs", "vggt4d:dyn_mask_stage1", "--pixels_per_class", "3000",
                   "--out_dir", str(world["tmp"] / "final")])
    assert res is not None
    sc = {(r["variant"], r["source"], r["type"]): r for r in read_csv(str(world["tmp"] / "final" / "score_auroc.csv"))}
    assert float(sc[("full", "ALL", "all")]["auroc"]) > 0.9
    assert float(sc[("only_darkness", "ALL", "all")]["auroc"]) < float(sc[("full", "ALL", "all")]["auroc"])
    m = [r for r in read_csv(str(world["tmp"] / "final" / "masks.csv")) if r["variant"] == "full"]
    assert {r["scene"] for r in m} == {world["held"]}                             # held-out only
    deg = [r for r in m if r["degraded"] == "True"]
    assert deg and all(float(r["fpr_after"]) < float(r["fpr_before"]) for r in deg)
    useless = [r for r in read_csv(str(world["tmp"] / "final" / "masks.csv")) if r["variant"] == "only_clipping"]
    assert useless and all(float(r["fpr_after"]) == float(r["fpr_before"]) for r in useless)   # removes nothing
    assert os.path.exists(str(world["tmp"] / "final" / "figures" / "ablation_auroc.png"))


def test_cache_vggt4d_corrected_with_fake_model(world, monkeypatch, capsys):
    from run import cache_degscore, cache_vggt4d
    from run import cache_vggt4d_corrected as cc
    from scripts import fit_degscore
    cache_degscore.main(["--paths", world["cfg"], "--datasets", "realx3d", "realx3d_synth"])
    fit_degscore.main(["--paths", world["cfg"], "--datasets", "realx3d", "realx3d_synth", "--specs",
                       "vggt4d:dyn_mask_stage1", "--pixels_per_class", "2000"])
    capsys.readouterr()
    cc.main(["--paths", world["cfg"], "--datasets", "realx3d", "--dry_run", "--partitions", "heldout"])
    out = capsys.readouterr().out
    assert "2 VGGT4D caches" in out and "flagged 1.000 -> 0.0" in out          # blurred capture: all removed

    import re                                                                    # --shard: disjoint, complete
    both = ["--paths", world["cfg"], "--datasets", "realx3d", "realx3d_synth", "--dry_run"]
    cc.main(both)
    total = int(re.search(r"(\d+) VGGT4D caches", capsys.readouterr().out).group(1))
    counts = []
    for i in range(3):
        cc.main(both + ["--shard", str(i), "--n_shards", "3"])
        counts.append(int(re.search(r"(\d+) VGGT4D caches \(shard", capsys.readouterr().out).group(1)))
    assert total > 3 and sum(counts) == total and max(counts) - min(counts) <= 1
    with pytest.raises(SystemExit):
        cc.main(both + ["--shard", "3", "--n_shards", "3"])

    pytest.importorskip("torch")                                                 # main() makes a torch device
    seen = []
    monkeypatch.setattr(cache_vggt4d, "setup_vggt4d", lambda root: None)
    monkeypatch.setattr(cache_vggt4d, "load_model", lambda ckpt, device: "fake")

    def fake_stage2(model, images, mask, device, fallback):
        seen.append(mask.mean())
        e = np.tile(np.eye(4)[:3], (len(mask), 1, 1)).astype(np.float32)
        e[:, 0, 3] = -mask.mean()                                               # poses depend on the mask
        return {"extrinsic": e, "intrinsic": np.tile(np.eye(3), (len(mask), 1, 1)).astype(np.float32),
                "depth": fallback["depth"], "depth_conf": fallback["depth_conf"], "depth_from": "stage2",
                "world_points": np.zeros((*mask.shape, 3), np.float16), "world_points_conf": fallback["depth_conf"]}
    monkeypatch.setattr(cc, "run_stage2", fake_stage2)
    cc.main(["--paths", world["cfg"], "--datasets", "realx3d_synth", "--partitions", "heldout"])
    name = f"{world['held']}__static__defocus_blur_5__patch.npz"
    with np.load(os.path.join(world["cache"], "vggt4d_rerun", "realx3d_synth", name)) as zb, \
            np.load(os.path.join(world["cache"], "vggt4d_da", "realx3d_synth", name)) as zd:
        assert zb["mask_used"].mean() == pytest.approx(world["region"].mean())
        assert zd["mask_used"].mean() < 0.5 * zb["mask_used"].mean()
        assert str(zd["mask_source"]).startswith("degscore:full@") and str(zb["mask_source"]) == \
            "vggt4d:dyn_mask_stage1"
        assert str(zd["source_condition"]) == "motion_mild" and "gt_c2w" in zd.files
        assert "layer_qq_mean" not in zd.files and "images" not in zd.files      # predictions not copied
    n = len(seen)
    cc.main(["--paths", world["cfg"], "--datasets", "realx3d_synth", "--partitions", "heldout"])
    assert len(seen) == n                                                        # existing outputs skipped


def test_downstream_section(world):
    from scripts import final_degradation_eval as fe
    res = os.path.join(world["cache"], "results")
    os.makedirs(res, exist_ok=True)
    for model, ate in (("vggt4d_rerun", 0.05), ("vggt4d_da", 0.03)):
        with open(os.path.join(res, f"realx3d_{model}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, ["condition", "scene", "split", "ATE", "AUC@30"])
            w.writeheader()
            for scene in (world["train"], world["held"]):
                w.writerow({"condition": "motion_mild", "scene": scene, "split": "train", "ATE": ate,
                            "AUC@30": 0.8})
    fe.main(["--paths", world["cfg"], "--sections", "downstream", "--out_dir", str(world["tmp"] / "f")])
    rows = read_csv(str(world["tmp"] / "f" / "downstream.csv"))
    assert {r["scene"] for r in rows} == {world["held"]}
    ate = next(r for r in rows if r["metric"] == "ATE")
    assert float(ate["delta"]) == pytest.approx(-0.02) and ate["better"] == "True"
    auc = next(r for r in rows if r["metric"] == "AUC@30")
    assert auc["same"] == "True"


def test_dynamic_eval_accepts_corrected_models():
    import argparse
    from eval.run_dynamic_eval import model_name
    assert model_name("vggt4d_da") == "vggt4d_da" and model_name("vggt4d_da_noblur") == "vggt4d_da_noblur"
    with pytest.raises(argparse.ArgumentTypeError):
        model_name("dust3r")
