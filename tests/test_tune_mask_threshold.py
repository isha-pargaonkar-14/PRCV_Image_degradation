"""
scripts/tune_mask_threshold.py on synthetic Sintel (+ RealX3D) scenes with fake Easi3R / VGGT4D (v2) caches.

Usage:
    python -m pytest tests/test_tune_mask_threshold.py -q
"""
import csv
import fnmatch
import json
import math

import numpy as np
import pytest

from scripts import mask_figures as mf
from scripts import tune_mask_threshold as tm
from tests.mask_cache_fixture import easi3r_cache, sintel_scene, to_tokens, vggt4d_cache, write_paths

# alley_2 / bamboo_1: train; cave_2 / market_2: heldout (configs/splits.yaml)
TRAIN, HELDOUT = ("alley_2", "bamboo_1"), ("cave_2", "market_2")


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def two_level(gt, dyn, static):
    return np.where(gt, dyn, static).astype(np.float32)


def build(tmp_path, heldout_levels=(0.95, 0.9), model="easi3r", static_train=None, realx3d=None):
    """Train scenes: dynamic 0.6 / static 0.2 (any threshold in [0.2, 0.6) is perfect). Held-out scenes:
    heldout_levels (dyn, static). static_train: noise level of an extra fully static train scene
    (ambush_2). realx3d: score of a static RealX3D train sequence."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / model / "sintel"
    for scene in TRAIN + HELDOUT:
        names, gt, _ = sintel_scene(cfg, scene)
        lv = (0.6, 0.2) if scene in TRAIN else heldout_levels
        easi3r_cache(out / f"{scene}.npz", names, scene, two_level(gt, *lv))
    if static_train is not None:
        names, gt, _ = sintel_scene(cfg, "ambush_2", static=True)
        assert not gt.any()
        s = np.full(gt.shape, 0.1, np.float32)
        s[:, :, : gt.shape[2] // 2] = static_train                              # half of every frame noisy
        easi3r_cache(out / "ambush_2.npz", names, "ambush_2", s)
    if realx3d is not None:
        r = tmp_path / "cache" / model / "realx3d"
        names = [f"{i:04d}" for i in range(4)]
        for cond, val in (("lowlight", realx3d), ("smoke", 0.99)):             # smoke: unseen, never tunes
            easi3r_cache(r / f"{cond}__Akikaze__train.npz", names, "Akikaze", np.full((4, 6, 8), val),
                         condition=cond, dataset="realx3d")
    return paths, cfg


def run(paths, *extra, model="easi3r", key="dynamic_score"):
    tm.main(["--paths", paths, "--model", model, "--score_key", key, *extra])


def test_tunes_on_train_and_writes_outputs(tmp_path):
    paths, cfg = build(tmp_path)
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    res = tmp_path / "cache" / "results"
    th = json.load(open(res / "thresholds.json"))
    assert th == {"easi3r": {"dynamic_score": pytest.approx(0.2)}}              # lowest perfect threshold
    det = json.load(open(res / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["tuning_sequences"] == sorted(TRAIN) and det["max_iou"]["train_mean_iou"] == 1.0

    # per-scene CSV in run_mask_eval's format, named so scripts/motion_analysis.py finds it ...
    name = "masks_sintel_easi3r__dynamic_score__tuned.csv"
    assert fnmatch.fnmatch(name, "masks_sintel_easi3r__*.csv")
    rows = read_rows(res / name)
    seq = {r["scene"]: r for r in rows if r["level"] == "sequence"}
    assert set(seq) == set(TRAIN + HELDOUT)
    assert all(float(seq[s]["iou"]) == 1.0 for s in TRAIN)
    assert all(float(seq[s]["fpr"]) == 1.0 for s in HELDOUT)                    # 0.9 static > 0.2
    assert {seq[s]["partition"] for s in HELDOUT} == {"heldout"} and rows[0]["threshold_rule"] == "max_iou"
    assert float(seq["cave_2"]["auroc"]) == 1.0 and float(rows[0]["dyn_thresh"]) == pytest.approx(0.2)
    # ... and the summary in a separate file that does not look like per-scene results
    assert not fnmatch.fnmatch(tm.SUMMARY_NAME, "masks_*")
    summ = read_rows(res / tm.SUMMARY_NAME)
    assert {(r["dataset"], r["partition"], r["unseen_type"], r["rule"]) for r in summ} == {
        (ds, part, "False", rule) for ds in ("sintel",) for part in ("train", "heldout")
        for rule in ("max_iou", "all_dynamic")}
    for col in ("iou", "fpr", "miss_rate", "ap", "auroc", "static_fpr", "threshold", "iou_mean"):
        assert col in summ[0]
    h = [r for r in summ if r["partition"] == "heldout" and r["rule"] == "max_iou"][0]
    assert float(h["fpr"]) == 1.0 and float(h["auroc"]) == 1.0 and int(h["n_sequences"]) == 2


def test_heldout_scenes_never_affect_tuning(tmp_path):
    """Completely different held-out scores (here: ones that would favour a threshold of ~0.9) leave
    the threshold, the candidate grid and everything tuned unchanged."""
    res = tmp_path / "a" / "cache" / "results"
    paths, _ = build(tmp_path / "a", heldout_levels=(0.95, 0.9))
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    paths_b, _ = build(tmp_path / "b", heldout_levels=(0.3, 0.25))
    run(paths_b, "--static_datasets", "none", "--rule", "max_iou")
    a = json.load(open(res / "threshold_tuning.json"))
    b = json.load(open(tmp_path / "b" / "cache" / "results" / "threshold_tuning.json"))
    for d in (a, b):
        d["easi3r"]["dynamic_score"].pop("created")
    assert a == b
    assert not set(HELDOUT) & set(a["easi3r"]["dynamic_score"]["tuning_sequences"])


def test_select_thresholds_ignores_non_tuning_records():
    cands = np.array([0.1, 0.5, 0.9])

    def rec(tune, best_k, static=False):
        c = {k: np.zeros((1, 3), np.int64) for k in ("tp", "fp", "fn", "n_gt_static", "n_gt_dyn")}
        c["tp"][0] = 1
        c["fp"][0] = [5, 5, 5]
        c["fp"][0, best_k] = 0
        c["n_gt_static"][0] = 10
        c["n_gt_dyn"][0] = 1
        c["n_valid"], c["n_pred_dyn"] = c["n_gt_dyn"] + c["n_gt_static"], c["tp"] + c["fp"]
        return {"tune": tune, "main": True, "static": static, "counts": c, "path": f"x{tune}{best_k}.npz"}

    train = rec(True, 0)
    sel = tm.select_thresholds([train, rec(False, 2), rec(False, 2), rec(False, 2)], cands)
    assert sel["max_iou"]["threshold"] == 0.1 and sel["tuning_sequences"] == ["xTrue0"]
    with pytest.raises(RuntimeError):
        tm.select_thresholds([rec(False, 2)], cands)                             # nothing to tune on


def test_unseen_type_in_train_partition_is_not_used(tmp_path):
    paths, cfg = build(tmp_path)
    names, gt, _ = sintel_scene(cfg, "alley_1")                                 # train family, but haze
    easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / "alley_1__dynamic__haze_3.npz", names, "alley_1",
                 two_level(gt, 0.95, 0.9), condition="dynamic__haze_3")
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    res = tmp_path / "cache" / "results"
    det = json.load(open(res / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["tuning_sequences"] == sorted(TRAIN) and det["max_iou"]["threshold"] == pytest.approx(0.2)
    summ = read_rows(res / tm.SUMMARY_NAME)                       # degraded caches never reach a clean run
    assert {(r["partition"], r["unseen_type"]) for r in summ} == {("train", "False"), ("heldout", "False")}
    run(paths, "--condition", "dynamic__haze_3")                  # evaluated at the clean threshold instead
    summ = read_rows(res / "dynamic__haze_3" / tm.SUMMARY_NAME)
    assert {(r["partition"], r["unseen_type"]) for r in summ} == {("train", "True")}


def test_fpr_constrained_rule_and_static_scenes(tmp_path):
    """A fully static train scene (ambush_2) whose noise 0.4 sits above the train static level: max_iou
    (mean over 3 train scenes) still prefers 0.2, the constrained rule moves above the noise."""
    paths, cfg = build(tmp_path, static_train=0.4, realx3d=0.05)
    run(paths)                                                                   # realx3d picked up by default
    res = tmp_path / "cache" / "results"
    det = json.load(open(res / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["static_datasets"] == ["realx3d"]
    assert det["static_sequences"] == ["realx3d/lowlight__Akikaze__train", "sintel/ambush_2"]   # no smoke
    assert "ambush_2" not in det["tuning_sequences"]                             # static: FPR only, not IoU
    m, c = det["max_iou"], det["fpr_constrained"]
    assert m["threshold"] == pytest.approx(0.2) and m["train_static_fpr"] > 0.1
    assert 0.4 <= c["threshold"] < 0.6 and c["train_static_fpr"] <= 0.1 and c["train_mean_iou"] == 1.0
    summ = read_rows(res / tm.SUMMARY_NAME)
    rules = {(r["dataset"], r["partition"], r["unseen_type"], r["rule"]): r for r in summ}
    assert ("realx3d", "train", "True", "max_iou") in rules                      # smoke, reported separately
    tr = rules[("sintel", "train", "False", "max_iou")]
    assert int(tr["n_static_sequences"]) == 1 and float(tr["static_fpr"]) == pytest.approx(0.5)
    assert float(rules[("sintel", "train", "False", "fpr_constrained")]["static_fpr"]) == 0.0
    assert (res / "masks_realx3d_easi3r__dynamic_score__tuned.csv").exists()


def test_thresholds_json_merged_and_read_by_mask_figures(tmp_path):
    paths, cfg = build(tmp_path)
    res = tmp_path / "cache" / "results"
    res.mkdir(parents=True)
    (res / "thresholds.json").write_text(json.dumps({"vggt4d": 0.3, "easi3r": {"dynamic_score_unnorm": 0.05}}))
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    th = json.load(open(res / "thresholds.json"))
    assert th == {"vggt4d": 0.3,                                                 # other models untouched
                  "easi3r": {"dynamic_score_unnorm": 0.05, "dynamic_score": pytest.approx(0.2)}}
    tm.write_json_merged(str(res / "thresholds.json"), "vggt4d", "vggt4d_unnorm", 2.5)
    assert json.load(open(res / "thresholds.json"))["vggt4d"] == {"dynamic_score": 0.3, "vggt4d_unnorm": 2.5}
    read = mf.load_thresholds(cfg["cache_root"])
    assert mf.pick_threshold(read, "easi3r", "dynamic_score", 0.5) == (pytest.approx(0.2), "thresholds.json")
    assert mf.pick_threshold(read, "easi3r", "dynamic_score_unnorm", 0.5) == (0.05, "thresholds.json")
    assert mf.pick_threshold(read, "vggt4d", "dynamic_score", 0.5) == (0.3, "thresholds.json")
    assert mf.pick_threshold(read, "easi3r", "easi3r_global", 0.5) == (0.5, "--thresh")


def test_derived_keys_easi3r_global_and_vggt4d_unnorm(tmp_path):
    paths, cfg = build(tmp_path)                                                 # easi3r caches (with terms)
    for scene in TRAIN + HELDOUT:                                                # + VGGT4D v2 caches
        names, gt, _ = sintel_scene(cfg, scene)
        vggt4d_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{scene}.npz", names, scene, to_tokens(gt))
    run(paths, "--static_datasets", "none", "--rule", "max_iou", key="easi3r_global")
    run(paths, "--static_datasets", "none", "--rule", "max_iou", model="vggt4d", key="vggt4d_unnorm")
    res = tmp_path / "cache" / "results"
    th = json.load(open(res / "thresholds.json"))
    assert set(th) == {"easi3r", "vggt4d"} and set(th["easi3r"]) == {"easi3r_global"}
    assert th["vggt4d"]["vggt4d_unnorm"] > 1                                     # raw scale
    scales = json.load(open(res / "score_scales.json"))["easi3r"]["easi3r_global"]
    assert sorted(scales["sequences"]) == sorted(TRAIN)
    summ = read_rows(res / tm.SUMMARY_NAME)
    assert {(r["model"], r["score_key"]) for r in summ} == {("easi3r", "easi3r_global"),
                                                            ("vggt4d", "vggt4d_unnorm")}
    v = [r for r in summ if r["model"] == "vggt4d" and r["partition"] == "heldout" and r["rule"] == "max_iou"][0]
    assert float(v["auroc"]) > 0.95 and float(v["iou"]) > 0.6
    for f in ("masks_sintel_easi3r__easi3r_global__tuned.csv", "masks_sintel_vggt4d__vggt4d_unnorm__tuned.csv"):
        assert (res / f).exists()
    # mask_figures reads the tuned derived key's threshold and can load the derived score itself
    read = mf.load_thresholds(cfg["cache_root"])
    t, src = mf.pick_threshold(read, "vggt4d", "vggt4d_unnorm", 0.5)
    assert src == "thresholds.json" and t == th["vggt4d"]["vggt4d_unnorm"]
    names = sintel_scene(cfg, "alley_2")[0]
    entries, notes = mf.load_models(cfg["cache_root"], "sintel", "alley_2", ["easi3r", "vggt4d"],
                                    ("dynamic_score", {"easi3r": "easi3r_global", "vggt4d": "vggt4d_unnorm"}),
                                    read, 0.5)
    assert not notes and [e["key"] for e in entries] == ["easi3r_global", "vggt4d_unnorm"]
    assert all(e["source"] == "thresholds.json" and e["names"] == names for e in entries)


def test_binary_score_is_refused(tmp_path):
    paths, cfg = build(tmp_path)
    with pytest.raises(RuntimeError, match="no tuning"):
        run(paths, "--static_datasets", "none", "--rule", "max_iou", key="dynamic_mask_easi3r")


def test_summary_rows_replaced_on_rerun(tmp_path):
    paths, cfg = build(tmp_path)
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    run(paths, "--static_datasets", "none", "--rule", "max_iou", key="dynamic_score_raw")
    run(paths, "--static_datasets", "none", "--rule", "max_iou")
    summ = read_rows(tmp_path / "cache" / "results" / tm.SUMMARY_NAME)
    assert len(summ) == 8 and sum(r["score_key"] == "dynamic_score" for r in summ) == 4
    assert all(not math.isnan(float(r["threshold"])) for r in summ if r["rule"] != "all_dynamic")


# ----------------------------------------------------------------------------- --rule, all_dynamic, flagged warning
def test_rule_selects_saved_threshold_and_tuned_csv(tmp_path):
    """Default --rule fpr_constrained saves the constrained threshold and evaluates the per-scene CSV at
    it; --rule max_iou saves 0.2. Both rules are in threshold_summary.csv either way."""
    res = tmp_path / "cache" / "results"
    paths, cfg = build(tmp_path, static_train=0.4, realx3d=0.05)
    run(paths)
    th = json.load(open(res / "thresholds.json"))["easi3r"]["dynamic_score"]
    det = json.load(open(res / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["rule"] == "fpr_constrained" and th == det["fpr_constrained"]["threshold"] and 0.4 <= th < 0.6
    rows = read_rows(res / "masks_sintel_easi3r__dynamic_score__tuned.csv")
    assert {r["threshold_rule"] for r in rows} == {"fpr_constrained"}
    assert all(float(r["dyn_thresh"]) == pytest.approx(th) for r in rows)
    seq = {r["scene"]: r for r in rows if r["level"] == "sequence"}
    assert float(seq["ambush_2"]["fpr"]) == 0.0                                  # noise 0.4 not flagged
    summ = read_rows(res / tm.SUMMARY_NAME)
    sel = {r["rule"]: r["selected"] for r in summ}
    assert sel == {"fpr_constrained": "True", "max_iou": "False", "all_dynamic": "False"}

    run(paths, "--rule", "max_iou")
    assert json.load(open(res / "thresholds.json"))["easi3r"]["dynamic_score"] == pytest.approx(0.2)
    assert json.load(open(res / "threshold_tuning.json"))["easi3r"]["dynamic_score"]["rule"] == "max_iou"
    rows = read_rows(res / "masks_sintel_easi3r__dynamic_score__tuned.csv")
    assert {r["threshold_rule"] for r in rows} == {"max_iou"}
    seq = {r["scene"]: r for r in rows if r["level"] == "sequence"}
    assert float(seq["ambush_2"]["fpr"]) == 0.5
    summ = read_rows(res / tm.SUMMARY_NAME)
    assert {r["rule"] for r in summ if r["selected"] == "True"} == {"max_iou"}
    assert {r["rule"] for r in summ} == {"max_iou", "fpr_constrained", "all_dynamic"}


def test_default_rule_without_static_scenes_errors_before_writing(tmp_path):
    paths, cfg = build(tmp_path)
    with pytest.raises(RuntimeError, match="--rule max_iou"):
        run(paths, "--static_datasets", "none")
    assert not (tmp_path / "cache" / "results" / "thresholds.json").exists()
    assert not (tmp_path / "cache" / "results" / tm.SUMMARY_NAME).exists()


def test_all_dynamic_baseline_rows(tmp_path):
    """One all_dynamic row per (dataset, partition, unseen_type), equal to flagging every valid pixel:
    iou = GT-dynamic fraction (= run_mask_eval's iou_all_dynamic), fpr 1, miss 0, AP = prevalence."""
    paths, cfg = build(tmp_path, static_train=0.4, realx3d=0.05)
    run(paths)
    res = tmp_path / "cache" / "results"
    summ = read_rows(res / tm.SUMMARY_NAME)
    groups = {(r["dataset"], r["partition"], r["unseen_type"]) for r in summ}
    base = {(r["dataset"], r["partition"], r["unseen_type"]): r for r in summ if r["rule"] == "all_dynamic"}
    assert set(base) == groups and len(base) == sum(r["rule"] == "all_dynamic" for r in summ)
    seq = {r["scene"]: r for r in read_rows(res / "masks_sintel_easi3r__dynamic_score__tuned.csv")
           if r["level"] == "sequence"}
    for part, scenes in (("train", TRAIN + ("ambush_2",)), ("heldout", HELDOUT)):
        b = base[("sintel", part, "False")]
        nd = sum(int(seq[s]["n_gt_dyn"]) for s in scenes)
        nv = sum(int(seq[s]["n_valid"]) for s in scenes)
        moving = [s for s in scenes if s != "ambush_2"]
        assert b["threshold"] == "nan" and float(b["flagged_frac"]) == 1.0
        assert float(b["iou"]) == pytest.approx(nd / nv) and float(b["fpr"]) == 1.0
        assert float(b["miss_rate"]) == 0.0 and float(b["auroc"]) == 0.5 and float(b["ap"]) == pytest.approx(nd / nv)
        assert float(b["iou_mean"]) == pytest.approx(np.mean([float(seq[s]["iou_all_dynamic"]) for s in moving]))
        for s in moving:                                                         # per-scene column
            assert float(seq[s]["iou_all_dynamic"]) == pytest.approx(int(seq[s]["n_gt_dyn"]) / int(seq[s]["n_valid"]))
        assert 0 < float(b["iou"]) < 1
    tr = base[("sintel", "train", "False")]
    assert float(tr["static_fpr"]) == 1.0 and int(tr["n_static_sequences"]) == 1
    rx = base[("realx3d", "train", "False")]                                    # no GT motion
    assert float(rx["fpr"]) == 1.0 and float(rx["iou"]) == 0.0 and rx["ap"] == "nan"
    # the tuned rules beat the baseline on these separable scores
    best = [r for r in summ if r["dataset"] == "sintel" and r["partition"] == "train" and r["selected"] == "True"][0]
    assert float(best["iou_mean"]) > float(tr["iou_mean"])


def degenerate(tmp_path, realx3d=None):
    """Every train / held-out score 0.5 except a few static zeros: the only threshold with a defined
    IoU flags ~everything (the real Easi3R easi3r_global failure)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths, cfg = write_paths(tmp_path)
    for scene in TRAIN + HELDOUT:
        names, gt, _ = sintel_scene(cfg, scene)
        s = np.full(gt.shape, 0.5, np.float32)
        s[:, 0, :4] = np.where(gt[:, 0, :4], 0.5, 0.0)
        easi3r_cache(tmp_path / "cache" / "easi3r" / "sintel" / f"{scene}.npz", names, scene, s)
    if realx3d is not None:
        easi3r_cache(tmp_path / "cache" / "easi3r" / "realx3d" / "lowlight__Akikaze__train.npz",
                     [f"{i:04d}" for i in range(4)], "Akikaze", np.full((4, 6, 8), realx3d),
                     condition="lowlight", dataset="realx3d")
    return paths


def test_warns_when_saved_threshold_flags_most_pixels(tmp_path):
    paths = degenerate(tmp_path)
    with pytest.warns(UserWarning, match=r"max_iou threshold 0 flags 9\d\.\d% .*all_dynamic"):
        run(paths, "--static_datasets", "none", "--rule", "max_iou")
    det = json.load(open(tmp_path / "cache" / "results" / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["max_iou"]["threshold"] == 0.0 and det["max_iou"]["train_flagged_frac"] > 0.8
    # a stricter limit than the flagged fraction is not crossed -> no warning
    import warnings as w
    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        run(paths, "--static_datasets", "none", "--rule", "max_iou", "--warn_flagged_frac", "0.999")
    assert not [c for c in caught if "flags" in str(c.message)]
    # with a static scene the default rule avoids flagging everything, but the only threshold left
    # flags nothing: warned as not beating the all_dynamic baseline
    paths = degenerate(tmp_path / "b", realx3d=0.5)
    with pytest.warns(UserWarning, match=r"fpr_constrained threshold 0.5: train mean IoU 0.000 does not beat"):
        run(paths)
    det = json.load(open(tmp_path / "b" / "cache" / "results" / "threshold_tuning.json"))["easi3r"]["dynamic_score"]
    assert det["max_iou"]["train_static_fpr"] == 1.0 and det["fpr_constrained"]["train_flagged_frac"] == 0.0
    assert det["all_dynamic_train_mean_iou"] == pytest.approx(det["max_iou"]["train_mean_iou"], abs=0.01)


def test_warn_if_flags_most_unit():
    sel = {"max_iou": {"threshold": 0.0, "train_flagged_frac": 0.95},
           "fpr_constrained": {"threshold": 0.4, "train_flagged_frac": 0.3}}
    with pytest.warns(UserWarning, match="95.0%"):
        assert tm.warn_if_flags_most(sel, "max_iou")
    assert not tm.warn_if_flags_most(sel, "fpr_constrained")
    assert not tm.warn_if_flags_most({"max_iou": {"threshold": 0, "train_flagged_frac": float("nan")}}, "max_iou")
    sel = {"max_iou": {"threshold": 0.0, "train_mean_iou": 0.26}, "all_dynamic_train_mean_iou": 0.26,
           "fpr_constrained": {"threshold": 0.4, "train_mean_iou": 0.5}}
    with pytest.warns(UserWarning, match="does not beat the all_dynamic baseline"):
        assert tm.warn_if_not_above_baseline(sel, "max_iou")
    assert not tm.warn_if_not_above_baseline(sel, "fpr_constrained")


def test_vggt4d_v2_fpr_constrained_with_realx3d(tmp_path):
    """Default rule on fake VGGT4D v2 caches (Isha's run/cache_vggt4d.py format) with a static RealX3D
    sequence: derived vggt4d_unnorm key, all_dynamic rows, selected flag."""
    paths, cfg = write_paths(tmp_path)
    for scene in TRAIN + HELDOUT:
        names, gt, _ = sintel_scene(cfg, scene)
        vggt4d_cache(tmp_path / "cache" / "vggt4d" / "sintel" / f"{scene}.npz", names, scene, to_tokens(gt))
    from tests.mask_cache_fixture import TOK
    vggt4d_cache(tmp_path / "cache" / "vggt4d" / "realx3d" / "lowlight__Akikaze__train.npz",
                 [f"{i:04d}" for i in range(3)], "Akikaze", np.zeros((3, *TOK), np.float32),
                 condition="lowlight", dataset="realx3d")
    run(paths, model="vggt4d", key="vggt4d_unnorm")
    res = tmp_path / "cache" / "results"
    det = json.load(open(res / "threshold_tuning.json"))["vggt4d"]["vggt4d_unnorm"]
    assert det["rule"] == "fpr_constrained" and det["fpr_constrained"]["train_static_fpr"] <= 0.1
    assert json.load(open(res / "thresholds.json"))["vggt4d"]["vggt4d_unnorm"] == det["fpr_constrained"]["threshold"]
    summ = read_rows(res / tm.SUMMARY_NAME)
    assert {(r["dataset"], r["rule"]) for r in summ} >= {("sintel", "all_dynamic"), ("realx3d", "all_dynamic"),
                                                         ("sintel", "fpr_constrained")}
    h = {r["rule"]: r for r in summ if r["dataset"] == "sintel" and r["partition"] == "heldout"}
    assert float(h["fpr_constrained"]["iou"]) > float(h["all_dynamic"]["iou"])
    assert (res / "masks_realx3d_vggt4d__vggt4d_unnorm__tuned.csv").exists()
