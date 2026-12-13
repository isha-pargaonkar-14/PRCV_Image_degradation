"""
Threshold-free mask metrics (eval/mask.py), derived scores (eval/mask_scores.py) and their use in
eval/run_mask_eval.py, on synthetic caches in the Easi3R (v3) and VGGT4D (Isha's v2) formats.

Usage:
    python -m pytest tests/test_mask_metrics.py -q
"""
import csv
import json
import math
import os
import tracemalloc

import numpy as np
import pytest

from eval import mask_scores as ms
from eval import run_mask_eval
from eval.mask import (RankPool, auroc, average_precision, confusion_counts, rank_inputs, ranking_metrics,
                       threshold_counts)
from run.easi3r_model import TERMS, combine_terms
from run.vggt4d_layers import minmax, vggt4d_dyn_map
from tests.mask_cache_fixture import (HW, easi3r_cache, easi3r_terms_for, sintel_scene, to_tokens,
                                      vggt4d_cache, write_paths)


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- AP / AUROC
def test_ap_auroc_known_cases():
    y = np.array([1, 0, 1, 0], bool)
    s = np.array([0.9, 0.8, 0.7, 0.6])
    assert average_precision(s, y) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)    # P@1 = 1, P@3 = 2/3
    assert auroc(s, y) == pytest.approx(3 / 4)                                  # 3 of 4 (pos, neg) pairs
    assert ranking_metrics(np.array([3., 2, 1, 0]), np.array([1, 1, 0, 0], bool)) == (1.0, 1.0)
    assert auroc(np.array([0., 1, 2, 3]), np.array([1, 1, 0, 0], bool)) == 0.0   # inverted score
    ap, au = ranking_metrics(np.full(8, 0.3), np.array([1, 0, 0, 0, 1, 0, 0, 0], bool))
    assert ap == pytest.approx(0.25) and au == pytest.approx(0.5)               # all tied: chance level
    # ties between classes count 1/2: pos {1, 0.5}, neg {0.5, 0} -> (1 + 1 + 0.5 + 1) / 4
    assert auroc(np.array([1, .5, .5, 0]), np.array([1, 1, 0, 0], bool)) == pytest.approx(3.5 / 4)


def test_ap_auroc_undefined_is_nan():
    assert math.isnan(average_precision(np.array([.1, .2]), np.array([0, 0], bool)))   # no positives
    assert math.isnan(auroc(np.array([.1, .2]), np.array([1, 1], bool)))              # one class
    assert all(math.isnan(v) for v in ranking_metrics(np.array([]), np.array([], bool)))


def test_ap_auroc_match_sklearn_with_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.2
    s = np.round(rng.random(5000) + 0.4 * y, 2)                                 # many ties
    assert average_precision(s, y) == pytest.approx(sk.average_precision_score(y, s), abs=1e-12)
    assert auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-12)


def test_rank_inputs_subsample_and_pool():
    rng = np.random.default_rng(1)
    score = rng.random((4, 50, 60)).astype(np.float32)
    gt = rng.random((4, 50, 60)) < 0.3
    valid = rng.random((4, 50, 60)) < 0.9
    score[0, 0, 0] = np.nan                                                     # non-finite: dropped
    s, y, n, sampled = rank_inputs(score, gt, valid)
    assert not sampled and n == len(s) == int((valid & np.isfinite(score)).sum())
    s2, y2, n2, sampled2 = rank_inputs(score, gt, valid, max_pixels=2000)
    assert sampled2 and n2 == n and 1600 < len(s2) < 2400
    pool = RankPool(frac=1.0)
    pool.add(s[: n // 2], y[: n // 2], group="a")
    pool.add(s[n // 2:], y[n // 2:], group="b")
    assert pool.metrics()[:2] == ranking_metrics(s, y)                          # frac 1 = exact pooled
    assert pool.metrics(lambda g: g == "a")[2] == n // 2
    small = RankPool(frac=0.1, seed=0)
    small.add(s, y)
    assert 0.07 * n < small.n < 0.13 * n and small.nbytes == small.n * 5        # float32 + bool
    again = RankPool(frac=0.1, seed=0)
    again.add(s, y)
    assert again.metrics() == small.metrics()                                    # seeded


def test_threshold_counts_match_confusion_counts():
    rng = np.random.default_rng(2)
    score = rng.random((3, 20, 30)).astype(np.float32)
    score[0, :2] = 0.5                                                           # exact ties with a threshold
    score[1, 0, 0] = np.nan
    gt, valid = rng.random((3, 20, 30)) < 0.3, rng.random((3, 20, 30)) < 0.8
    t = np.array([-1.0, 0.1, 0.5, 0.75, 2.0])
    many = threshold_counts(score, gt, valid, t)
    for k, tk in enumerate(t):
        one = confusion_counts(score, gt, valid, tk)
        for name, v in one.items():
            np.testing.assert_array_equal(many[name][:, k], v, err_msg=f"{name} at {tk}")


# ----------------------------------------------------------------------------- run_mask_eval
def test_run_mask_eval_ap_auroc_sequence_and_pooled(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    for scene, flip in (("alley_2", False), ("cave_2", True)):                  # train / heldout
        names, gt, _ = sintel_scene(cfg, scene)
        score = np.where(gt, 0.9, 0.1).astype(np.float32)
        if flip:
            score = 1 - score                                                    # perfectly inverted
        easi3r_cache(out / f"{scene}.npz", names, scene, score)
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--pool_frac", "1"])
    res = tmp_path / "cache" / "results"
    seq = {r["scene"]: r for r in read_rows(res / "masks_sintel_easi3r.csv") if r["level"] == "sequence"}
    assert float(seq["alley_2"]["ap"]) == 1.0 and float(seq["alley_2"]["auroc"]) == 1.0
    assert float(seq["cave_2"]["auroc"]) == 0.0
    assert seq["alley_2"]["rank_sampled"] == "False" and int(seq["alley_2"]["n_rank_pixels"]) > 0
    frames = [r for r in read_rows(res / "masks_sintel_easi3r.csv") if r["level"] == "frame"]
    assert all(math.isnan(float(r["ap"])) for r in frames)
    pooled = {(r["partition"], r["unseen_type"]): r for r in read_rows(res / "pooled_masks_sintel_easi3r.csv")}
    assert set(pooled) == {("all", ""), ("train", "False"), ("heldout", "False")}
    assert float(pooled[("train", "False")]["auroc"]) == 1.0 and float(pooled[("heldout", "False")]["auroc"]) == 0.0
    assert 0 < float(pooled[("all", "")]["auroc"]) < 1                            # neither perfect nor inverted
    assert int(pooled[("all", "")]["tp"]) == int(seq["alley_2"]["tp"]) + int(seq["cave_2"]["tp"])


def test_run_mask_eval_skips_rank_for_binary_masks(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names, gt, _ = sintel_scene(cfg, "alley_2")
    easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / "alley_2.npz", names, "alley_2",
                 np.where(gt, 0.9, 0.1))
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "dynamic_mask_easi3r"])
    s = [r for r in read_rows(tmp_path / "cache" / "results" / "masks_sintel_easi3r__dynamic_mask_easi3r.csv")
         if r["level"] == "sequence"][0]
    assert math.isnan(float(s["ap"])) and math.isnan(float(s["auroc"])) and float(s["iou"]) == 1.0


# ----------------------------------------------------------------------------- easi3r_global
def test_easi3r_global_scale_uses_train_scenes_only(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    for scene, mult, cond in (("alley_2", 1.0, "dynamic"),                      # train
                              ("bamboo_1", 2.0, "dynamic"),                     # train
                              ("cave_2", 50.0, "dynamic"),                      # heldout: huge terms
                              ("alley_1", 80.0, "dynamic__haze_3")):            # train, unseen type
        names, gt, _ = sintel_scene(cfg, scene)
        terms = {t: v * mult for t, v in easi3r_terms_for(np.where(gt, 1.0, 0.0)).items()}
        easi3r_cache(out / f"{scene}.npz", names, scene, gt.astype(np.float32), condition=cond, terms=terms)
    scale = ms.prepare_score(cfg, "easi3r", "easi3r_global")
    saved = json.load(open(tmp_path / "cache" / "results" / "score_scales.json"))["easi3r"]["easi3r_global"]
    assert sorted(saved["sequences"]) == ["alley_2", "bamboo_1"] and saved["dataset"] == "sintel"
    # cross_att_k_i_var = 1e-3 * (1 + gt) * mult over the train scenes: min 1e-3, max 2 * 2e-3
    lo, hi = scale["cross_att_k_i_var"]
    assert lo == pytest.approx(1e-3, rel=1e-3) and hi == pytest.approx(4e-3, rel=1e-3)

    # reused, not refitted: changing a train cache does not move the scale ...
    names, gt, _ = sintel_scene(cfg, "alley_2")
    easi3r_cache(out / "alley_2.npz", names, "alley_2", gt.astype(np.float32),
                 terms={t: v * 0.01 for t, v in easi3r_terms_for(gt).items()})
    assert ms.prepare_score(cfg, "easi3r", "easi3r_global") == scale
    # ... unless asked
    assert ms.prepare_score(cfg, "easi3r", "easi3r_global", recompute=True)["cross_att_k_i_var"][0] < lo


def test_easi3r_global_formula_and_eval(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    for scene in ("alley_2", "cave_2"):
        names, gt, _ = sintel_scene(cfg, scene)
        easi3r_cache(out / f"{scene}.npz", names, scene, np.where(gt, 1.0, 0.0))
    scale = ms.prepare_score(cfg, "easi3r", "easi3r_global")
    with np.load(out / "cave_2.npz") as z:
        got = ms.load_score(z, "easi3r_global", scale)
        terms = {t: z[f"easi3r_term_{t}"].astype(np.float32) for t in TERMS}
    assert scale["cross_att_k_i_mean"][0] == scale["cross_att_k_i_mean"][1]     # constant term -> 0
    want = combine_terms({t: np.clip((v - scale[t][0]) / (scale[t][1] - scale[t][0]), 0, 1)
                          if scale[t][1] > scale[t][0] else np.zeros_like(v)
                          for t, v in terms.items()}, normalize=lambda x: x)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert got.dtype == np.float32 and got.shape == (5, *HW)
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global",
                        "--dyn_thresh", "0.05"])
    rows = read_rows(tmp_path / "cache" / "results" / "masks_sintel_easi3r__easi3r_global__t0.05.csv")
    seq = [r for r in rows if r["level"] == "sequence"]
    assert len(seq) == 2 and all(float(r["auroc"]) == 1.0 and float(r["iou"]) == 1.0 for r in seq)


def test_easi3r_global_missing_terms_is_reported(tmp_path, capsys):
    paths, cfg = write_paths(tmp_path)
    names, gt, _ = sintel_scene(cfg, "alley_2")
    p = tmp_path / "cache" / "easi3r" / "sintel"
    easi3r_cache(p / "alley_2.npz", names, "alley_2", gt.astype(np.float32))
    np.savez_compressed(p / "bamboo_1.npz", dynamic_score=gt.astype(np.float32), frame_names=np.array(names),
                        scene="bamboo_1", condition="dynamic")                  # cache v2: no terms
    sintel_scene(cfg, "bamboo_1")
    with pytest.raises(KeyError):                                               # bamboo_1 is a train scene
        run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global"])
    os.remove(p / "bamboo_1.npz")
    ms.prepare_score(cfg, "easi3r", "easi3r_global")                            # fit on alley_2 only
    np.savez_compressed(p / "bamboo_1.npz", dynamic_score=gt.astype(np.float32), frame_names=np.array(names),
                        scene="bamboo_1", condition="dynamic")
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global"])
    assert "FAILED bamboo_1.npz" in capsys.readouterr().out


# ----------------------------------------------------------------------------- vggt4d_unnorm
def test_vggt4d_unnorm_is_vggt4d_combination_without_minmax():
    rng = np.random.default_rng(3)
    terms = {n: rng.normal(size=(4, 3, 5)).astype(np.float32) for n in ms.VGGT4D_TERM_NAMES}
    raw = ms.vggt4d_product(terms)
    want = (1 - terms["mean1"]) * (1 - terms["var1"]) * terms["mean2"] * (1 - terms["mean3"]) * terms["var3"]
    np.testing.assert_allclose(raw, want)
    # same structure as Isha's reproduction of VGGT4D (run/vggt4d_layers.vggt4d_dyn_map): it is our
    # product of the per-frame min-maxed terms, min-maxed again
    mm = ms.vggt4d_product({n: minmax(v) for n, v in terms.items()})
    np.testing.assert_allclose(minmax(mm), vggt4d_dyn_map({f"term_{n}": v for n, v in terms.items()}),
                               rtol=1e-5, atol=1e-6)


def test_upsample_bilinear_matches_torch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(4).random((3, 5, 7)).astype(np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x)[:, None], size=(37, 50), mode="bilinear",
                                           align_corners=False)[:, 0].numpy()
    np.testing.assert_allclose(ms.upsample_bilinear(x, (37, 50)), want, rtol=1e-5, atol=1e-6)


def test_vggt4d_unnorm_eval_on_v2_cache(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "sintel"
    names, gt, valid = sintel_scene(cfg, "alley_2")
    vggt4d_cache(out / "alley_2.npz", names, "alley_2", to_tokens(gt))
    with np.load(out / "alley_2.npz") as z:
        got = ms.load_score(z, "vggt4d_unnorm")
        assert got.shape == z["dynamic_score"].shape == (5, *HW)
        tok = ms.vggt4d_product({n: z[f"term_{n}"] for n in ms.VGGT4D_TERM_NAMES})
    np.testing.assert_allclose(got, ms.upsample_bilinear(tok, HW), rtol=1e-6)
    assert got.max() > 1                                                        # raw scale, not [0,1]
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_unnorm",
                        "--dyn_thresh", "1.5"])
    s = [r for r in read_rows(tmp_path / "cache" / "results" / "masks_sintel_vggt4d__vggt4d_unnorm__t1.5.csv")
         if r["level"] == "sequence"][0]
    assert float(s["auroc"]) > 0.95 and float(s["ap"]) > 0.9                    # blurred only at token edges
    ap, au = ranking_metrics(got[valid], gt[valid])
    assert float(s["ap"]) == pytest.approx(ap) and float(s["auroc"]) == pytest.approx(au)


def test_vggt4d_unnorm_needs_v2_terms(tmp_path, capsys):
    paths, cfg = write_paths(tmp_path)
    names, gt, _ = sintel_scene(cfg, "alley_2")
    p = tmp_path / "cache" / "vggt4d" / "sintel"
    p.mkdir(parents=True)
    np.savez_compressed(p / "alley_2.npz", dynamic_score=gt.astype(np.float16), frame_names=np.array(names),
                        scene="alley_2", condition="dynamic", cache_version=1)
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_unnorm"])
    assert "FAILED alley_2.npz" in (o := capsys.readouterr().out) and "term_mean1" in o


# ----------------------------------------------------------------------------- memory
def test_memory_does_not_grow_with_sequences(tmp_path):
    """Peak memory of run_mask_eval is set by one sequence, not by how many there are (sequences are
    loaded one at a time; the pooled AP sample is pool_frac of the pixels)."""
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "realx3d"
    out.mkdir(parents=True)
    rng = np.random.default_rng(5)
    S, H, W = 10, 120, 200

    def save(i):
        np.savez(out / f"lowlight__Scene{i}__train.npz", dynamic_score=rng.random((S, H, W)).astype(np.float32),
                 frame_names=np.array([f"{j:04d}" for j in range(S)]), scene=f"Scene{i}", condition="lowlight")

    def peak():
        tracemalloc.start()
        run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--dataset", "realx3d", "--dyn_thresh", "0.9"])
        p = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return p

    save(0)
    one = peak()
    for i in range(1, 8):
        save(i)
    eight = peak()
    seq_bytes = S * H * W * 4
    assert eight < one + 0.5 * seq_bytes, (one, eight)                          # 7 more sequences ~ free
    assert one < 12 * seq_bytes                                                 # a few copies of one sequence


def test_easi3r_global_percentile_scale_resists_one_outlier(tmp_path):
    """One huge pixel in one train scene sets the plain max (0 100) and squashes every other value of
    that term to ~0, so a fixed threshold flags nothing; the default 1 / 99 percentiles ignore it."""
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    for scene in ("alley_2", "bamboo_1", "cave_2"):                             # 2 train, 1 heldout
        names, gt, _ = sintel_scene(cfg, scene)
        terms = easi3r_terms_for(np.where(gt, 1.0, 0.0))
        if scene == "alley_2":
            terms["cross_att_k_i_var"][0, 0, 0] = 1.0                           # 500x the largest real value
        easi3r_cache(out / f"{scene}.npz", names, scene, gt.astype(np.float32), terms=terms)

    def evaluate(*pct):
        run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global",
                            "--dyn_thresh", "0.05", "--scale_percentiles", *pct, "--recompute_scale"])
        saved = json.load(open(tmp_path / "cache" / "results" / "score_scales.json"))["easi3r"]["easi3r_global"]
        rows = read_rows(tmp_path / "cache" / "results" / "masks_sintel_easi3r__easi3r_global__t0.05.csv")
        return saved, {r["scene"]: r for r in rows if r["level"] == "sequence"}

    saved, seq = evaluate("0", "100")
    assert saved["percentiles"] == [0.0, 100.0]
    assert saved["scale"]["cross_att_k_i_var"][1] == pytest.approx(1.0, rel=1e-3)     # the outlier
    assert float(seq["cave_2"]["iou"]) == 0.0 or math.isnan(float(seq["cave_2"]["iou"]))
    assert int(seq["cave_2"]["n_pred_dyn"]) == 0                                # squashed: nothing flagged

    saved, seq = evaluate("1", "99")
    assert saved["percentiles"] == [1.0, 99.0]
    assert saved["scale"]["cross_att_k_i_var"][1] == pytest.approx(2e-3, rel=1e-2)    # outlier ignored
    assert float(seq["cave_2"]["iou"]) == 1.0                                   # train AND heldout recovered
    with np.load(out / "alley_2.npz") as z:
        s = ms.load_score(z, "easi3r_global", saved["scale"])
    assert s.min() >= 0 and s.max() <= 1                                        # outlier clipped to [0, 1]


def test_easi3r_global_percentiles_saved_and_checked(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    rng = np.random.default_rng(6)
    for scene in ("alley_2", "bamboo_1"):
        names, gt, _ = sintel_scene(cfg, scene)
        terms = {t: (1e-3 * (1 + rng.random(gt.shape))).astype(np.float32) for t in TERMS}
        easi3r_cache(out / f"{scene}.npz", names, scene, gt.astype(np.float32), terms=terms)
    allv = {t: np.concatenate([np.load(out / f"{s}.npz")[f"easi3r_term_{t}"].astype(np.float32).ravel()
                               for s in ("alley_2", "bamboo_1")]) for t in TERMS}
    plain = ms.prepare_score(cfg, "easi3r", "easi3r_global", percentiles=(0, 100))
    for t in TERMS:                                                             # 0 100 = exact min / max
        assert plain[t] == [float(allv[t].min()), float(allv[t].max())]
    with pytest.raises(ValueError, match="percentiles"):                       # saved 0 100, asked 1 99
        ms.prepare_score(cfg, "easi3r", "easi3r_global")
    assert ms.prepare_score(cfg, "easi3r", "easi3r_global", percentiles=None) == plain   # mask_figures
    pct = ms.prepare_score(cfg, "easi3r", "easi3r_global", percentiles=(1, 99), recompute=True)
    for t in TERMS:                                                             # all pixels sampled here
        assert pct[t] == pytest.approx([np.percentile(allv[t], 1), np.percentile(allv[t], 99)], rel=1e-6)
        assert plain[t][0] < pct[t][0] < pct[t][1] < plain[t][1]
    entry = json.load(open(tmp_path / "cache" / "results" / "score_scales.json"))["easi3r"]["easi3r_global"]
    assert entry["percentiles"] == [1.0, 99.0] and entry["sample_per_sequence"] == ms.DEFAULT_SAMPLE_PER_SEQ
    with pytest.raises(ValueError):
        ms.check_percentiles((99, 1))


# ----------------------------------------------------------------------------- all_dynamic baseline column
def test_run_mask_eval_iou_all_dynamic_column(tmp_path):
    """iou_all_dynamic = n_gt_dyn / n_valid on frame, sequence and pooled rows, and equals the iou that
    run_mask_eval itself reports when every pixel is flagged (--dyn_thresh below every score)."""
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    for scene in ("alley_2", "cave_2"):
        names, gt, _ = sintel_scene(cfg, scene)
        easi3r_cache(out / f"{scene}.npz", names, scene, np.where(gt, 0.9, 0.1).astype(np.float32))
    res = tmp_path / "cache" / "results"
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--no_rank"])
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--no_rank", "--dyn_thresh", "-1"])
    good = read_rows(res / "masks_sintel_easi3r.csv")
    flag_all = read_rows(res / "masks_sintel_easi3r__t-1.csv")
    assert len(good) == len(flag_all)
    for g, f in zip(good, flag_all):
        nv = int(g["n_valid"])
        exp = int(g["n_gt_dyn"]) / nv if nv else float("nan")
        if nv:
            assert float(g["iou_all_dynamic"]) == pytest.approx(exp) == pytest.approx(float(f["iou_all_dynamic"]))
        if int(g["n_gt_dyn"]):
            assert float(f["iou"]) == pytest.approx(exp)                          # it IS flag-everything
    seqs = [r for r in good if r["level"] == "sequence"]
    assert all(float(r["iou"]) > float(r["iou_all_dynamic"]) for r in seqs)
    pooled = {r["partition"]: r for r in read_rows(res / "pooled_masks_sintel_easi3r.csv")}
    allp = pooled["all"]
    assert float(allp["iou_all_dynamic"]) == pytest.approx(int(allp["n_gt_dyn"]) / int(allp["n_valid"]))
