"""
Tests for scripts/motion_analysis.py: statistics on small synthetic CSVs, missing-model handling, and an
end-to-end VGGT4D run on fake caches in the v2 format of run/cache_vggt4d.py (no GPU, no data).

Usage:
    python -m pytest tests/test_motion_analysis.py -q
"""
import argparse
import csv
import math
import os

import numpy as np
import pytest
import yaml

from scripts import motion_analysis as ma

SINTEL_HW = (224, 518)      # 64x28 fixture frames after VGGT's resize
TUM_HW = (392, 518)         # 64x48


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def write_paths(tmp_path, **extra):
    cfg = {"cache_root": str(tmp_path / "cache"), **extra}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


# ----------------------------------------------------------------------------- statistics
def test_spearman_monotone_nan_and_degenerate():
    rho, p, n = ma.spearman([0.1, 0.2, 0.3, 0.4], [1, 4, 9, 16])
    assert rho == pytest.approx(1.0) and n == 4
    rho, _, n = ma.spearman([0.1, 0.2, float("nan"), 0.4, 0.5], [5, 4, 0, 2, 1])
    assert rho == pytest.approx(-1.0) and n == 4                    # NaN pair dropped
    assert math.isnan(ma.spearman([1, 2], [1, 2])[0])               # n < 3
    assert math.isnan(ma.spearman([1, 1, 1], [1, 2, 3])[0])         # constant side


def test_correlation_table_per_partition():
    recs = [{"scene": f"s{i}", "partition": "train" if i < 4 else "heldout", "dyn_frac": i / 10,
             "ATE": float(i if i < 4 else -i)} for i in range(7)]
    (row,) = ma.correlation_table(recs, ["dyn_frac"], ["ATE"])
    assert row["n"] == 7 and row["n_train"] == 4 and row["n_heldout"] == 3
    assert row["rho_train"] == pytest.approx(1.0) and row["rho_heldout"] == pytest.approx(-1.0)


def test_bins_boundaries_and_thresholds():
    t = (0.10, 0.30)
    assert [ma.bin_of(v, t) for v in (0.0, 0.0999, 0.10, 0.2999, 0.30, 0.9)] == \
        ["small", "small", "moderate", "moderate", "large", "large"]
    assert ma.bin_of(float("nan"), t) is None
    recs = [{"scene": "a", "partition": "train", "dyn_frac": 0.05, "ATE": 1.0},
            {"scene": "b", "partition": "heldout", "dyn_frac": 0.07, "ATE": 3.0},
            {"scene": "c", "partition": "train", "dyn_frac": 0.5, "ATE": 10.0},
            {"scene": "d", "partition": "train", "dyn_frac": float("nan"), "ATE": 99.0}]
    table = ma.bin_table(recs, "dyn_frac", t, ["ATE"])
    assert [b["bin"] for b in table] == list(ma.BIN_NAMES)
    small, moderate, large = table
    assert small["n"] == 2 and small["n_train"] == 1 and small["n_heldout"] == 1 and small["ATE"] == 2.0
    assert moderate["n"] == 0 and math.isnan(moderate["ATE"])
    assert large["scenes"] == ["c"] and large["ATE"] == 10.0
    # other thresholds move the scenes
    table = ma.bin_table(recs, "dyn_frac", (0.06, 0.6), ["ATE"])
    assert [b["n"] for b in table] == [1, 2, 0]


def test_paired_static_dynamic_gap():
    recs = [{"scene": s, "partition": "train", "dyn_frac": d, "depth_static_AbsRel": st,
             "depth_dynamic_AbsRel": dy, "depth_gap": dy - st}
            for s, d, st, dy in [("a", 0.1, 0.1, 0.2), ("b", 0.2, 0.1, 0.4), ("c", 0.3, 0.2, 0.8),
                                 ("d", 0.4, 0.1, float("nan"))]]
    out = ma.paired_static_dynamic(recs)
    assert out["n"] == 3 and out["n_dynamic_worse"] == 3
    assert out["mean_gap"] == pytest.approx((0.1 + 0.3 + 0.6) / 3)
    assert out["rho_gap_dyn_frac"] == pytest.approx(1.0)
    assert 0 < out["wilcoxon_p"] <= 1


def test_tum_groups_and_trend_agreement():
    assert ma.tum_groups("fr3_walking_xyz") == ("walking", "moving")
    assert ma.tum_groups("fr3_walking_static") == ("walking", "static")
    assert ma.tum_groups("fr3_sitting_halfsphere") == ("sitting", "moving")
    recs = [{"scene": s, "human_motion": hm, "camera": cam, "ATE": a}
            for s, hm, cam, a in [("ws", "walking", "static", 0.3), ("wx", "walking", "moving", 0.5),
                                  ("ss", "sitting", "static", 0.1), ("sx", "sitting", "moving", 0.2)]]
    d = ma.tum_differences(recs, "ATE")
    assert d["walk_minus_sit"] == pytest.approx(0.25)
    assert d["walk_minus_sit_matched"] == pytest.approx((0.2 + 0.3) / 2) and d["n_matched_cells"] == 2
    assert d["moving_minus_static"] == pytest.approx(0.15)
    assert ma.trend_agreement(0.6, 0.25) == "agrees"
    assert ma.trend_agreement(-0.6, 0.25) == "disagrees"
    assert ma.trend_agreement(float("nan"), 0.25) == "n/a"


def test_find_mask_csv_prefers_default_name(tmp_path):
    d = str(tmp_path)
    assert ma.find_mask_csv(d, "easi3r") == (None, [])
    open(os.path.join(d, "masks_sintel_easi3r__dynamic_mask_easi3r.csv"), "w").close()
    path, others = ma.find_mask_csv(d, "easi3r")
    assert path.endswith("masks_sintel_easi3r__dynamic_mask_easi3r.csv") and others == []
    open(os.path.join(d, "masks_sintel_easi3r.csv"), "w").close()
    open(os.path.join(d, "masks_sintel_easi3r_extra.csv"), "w").close()      # another model's prefix: ignored
    path, others = ma.find_mask_csv(d, "easi3r")
    assert path.endswith("masks_sintel_easi3r.csv") and others == ["masks_sintel_easi3r__dynamic_mask_easi3r.csv"]
    path, _ = ma.find_mask_csv(d, "easi3r", "masks_sintel_easi3r__dynamic_mask_easi3r.csv")
    assert path.endswith("__dynamic_mask_easi3r.csv")
    assert ma.find_mask_csv(d, "easi3r", "nope.csv")[0] is None


# ----------------------------------------------------------------------------- synthetic CSVs
SINTEL = [  # scene, partition, dyn_frac, largest, comoving
    ("alley_1", "train", 0.02, 0.01, 0.00), ("alley_2", "train", 0.08, 0.05, 0.01),
    ("ambush_2", "train", 0.15, 0.10, 0.02), ("bamboo_1", "train", 0.25, 0.20, 0.10),
    ("cave_2", "heldout", 0.35, 0.30, 0.05), ("market_2", "heldout", 0.45, 0.40, 0.20),
]


def write_synthetic_results(res, with_stats=True, models=("vggt",)):
    stats, dyn = [], {m: [] for m in models}
    for i, (s, p, df, lc, cm) in enumerate(SINTEL):
        stats.append({"dataset": "sintel", "scene": s, "dyn_frac": df, "comoving_frac": cm,
                      "comoving_of_dyn": cm / df, "largest_comp_frac": lc, "largest_comp_frac_max": lc,
                      "partition": p, "unseen_type": False})
        for m in models:
            dyn[m].append({"dataset": "sintel", "model": m, "scene": s, "condition": "dynamic",
                           "ATE": 0.1 + df, "RPE_trans": 0.01 * (i + 1), "RPE_rot_deg": 0.5,
                           "depth_AbsRel": 0.1 + 0.5 * df, "dyn_frac": df + 0.001,
                           "depth_static_AbsRel": 0.1, "depth_dynamic_AbsRel": 0.1 + df,
                           "status": "ok", "partition": p, "unseen_type": False})
            if m == "vggt4d":
                dyn[m][-1]["stage1_ATE"] = 0.2 + df
            # a degraded variant of the same scene must be ignored
            dyn[m].append({**dyn[m][-1], "condition": "dynamic__haze_3", "ATE": 99.0, "unseen_type": True})
    if with_stats:
        write_rows(os.path.join(res, "motion_stats_sintel.csv"), stats)
    for m in models:
        write_rows(os.path.join(res, f"dynamic_sintel_{m}.csv"), dyn[m])
        tum = [{"dataset": "tum", "model": m, "scene": s, "condition": "dynamic", "ATE": a,
                "RPE_trans": a / 10, "RPE_rot_deg": 1.0, "depth_AbsRel": a / 2, "status": "ok", "partition": p}
               for s, a, p in [("fr3_walking_static", 0.30, "train"), ("fr3_walking_xyz", 0.50, "train"),
                               ("fr3_walking_rpy", 0.60, "heldout"), ("fr3_sitting_static", 0.10, "train"),
                               ("fr3_sitting_xyz", 0.20, "heldout")]]
        write_rows(os.path.join(res, f"dynamic_tum_{m}.csv"), tum)


def write_mask_csv(res, model, suffix=""):
    rows = []
    for s, p, df, _, cm in SINTEL:
        base = {"dataset": "sintel", "model": model, "scene": s, "condition": "dynamic",
                "score_key": "dynamic_score", "partition": p, "unseen_type": False}
        rows.append({**base, "level": "frame", "frame": "frame_0001", "iou": 0.0, "fpr": 0.0, "miss_rate": 1.0})
        rows.append({**base, "level": "sequence", "frame": "", "iou": 0.9 - df, "fpr": 0.01, "miss_rate": cm * 2})
    write_rows(os.path.join(res, f"masks_sintel_{model}{suffix}.csv"), rows)


def test_main_on_synthetic_csvs_with_missing_model(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)                      # vggt: dynamic CSVs only
    write_mask_csv(res, "easi3r")                     # easi3r: masks only; vggt4d: nothing yet
    write_mask_csv(res, "easi3r", "__dynamic_mask_easi3r")
    results, skipped = ma.main(["--paths", paths])
    assert [m for m, _ in skipped] == ["vggt4d"]
    by = {r["model"]: r for r in results}
    assert set(by) == {"vggt", "easi3r"}

    v = by["vggt"]
    assert len(v["sintel"]) == 6 and len(v["tum"]) == 5
    assert all(r["ATE"] < 1 for r in v["sintel"])                     # degraded rows filtered out
    assert {r["scene"]: r["partition"] for r in v["sintel"]}["market_2"] == "heldout"
    corr = {(c["x"], c["y"]): c for c in v["corr"]}
    assert corr[("dyn_frac", "ATE")]["rho"] == pytest.approx(1.0) and corr[("dyn_frac", "ATE")]["n"] == 6
    assert corr[("largest_comp_frac", "depth_AbsRel")]["rho"] == pytest.approx(1.0)
    assert ("comoving_frac", "ATE") in corr and not any(y.startswith("mask_") for _, y in corr)
    # dyn_frac comes from the motion stats, not the eval CSV (which is off by 0.001)
    assert v["sintel"][0]["dyn_frac"] == pytest.approx(0.02)
    bins = {b["bin"]: b for b in v["bins"]["dyn_frac"]}
    assert (bins["small"]["n"], bins["moderate"]["n"], bins["large"]["n"]) == (2, 2, 2)
    assert bins["large"]["n_heldout"] == 2 and bins["large"]["ATE"] == pytest.approx(0.5)
    assert v["paired"]["n"] == 6 and v["paired"]["rho_gap_dyn_frac"] == pytest.approx(1.0)
    trend = {t["metric"]: t for t in v["trend"]}
    assert trend["ATE"]["agreement"] == "agrees" and trend["ATE"]["walk_minus_sit_matched"] > 0
    assert trend["RPE_rot_deg"]["agreement"] == "n/a"                 # constant everywhere

    e = by["easi3r"]
    assert e["tum"] == [] and all(math.isnan(r["ATE"]) for r in e["sintel"])
    corr = {(c["x"], c["y"]): c for c in e["corr"]}
    assert set(y for _, y in corr) == {"mask_iou", "mask_miss_rate"}
    assert corr[("dyn_frac", "mask_iou")]["rho"] == pytest.approx(-1.0)
    assert corr[("comoving_frac", "mask_miss_rate")]["rho"] == pytest.approx(1.0)
    assert any("masks_sintel_easi3r.csv" in n and "__dynamic_mask_easi3r" in n for n in e["notes"])

    md = open(os.path.join(res, "motion_analysis.md")).read()
    assert "**vggt4d: skipped**" in md and "## vggt" in md and "## easi3r" in md
    assert "TUM vs the Sintel trend" in md and "most co-moving" in md and "heldout" in md
    figs = os.path.join(cfg["cache_root"], "figures", "motion_analysis")
    for name in ("vggt_scatter", "vggt_static_vs_dynamic", "vggt_bins_dyn_frac", "vggt_bins_largest_comp_frac",
                 "vggt_tum", "easi3r_scatter"):
        assert os.path.getsize(os.path.join(figs, name + ".png")) > 0
    assert not os.path.exists(os.path.join(figs, "easi3r_tum.png"))
    with open(os.path.join(res, "motion_analysis_scenes.csv")) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 + 5 + 6 and {r["model"] for r in rows} == {"vggt", "easi3r"}


def test_mask_csv_choice_and_custom_bins(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)                      # motion stats (+ vggt CSVs, not analysed here)
    write_mask_csv(res, "easi3r")
    write_mask_csv(res, "easi3r", "__t0.1")
    results, _ = ma.main(["--paths", paths, "--models", "easi3r", "--no_figures", "--bin_by", "dyn_frac",
                          "--bin_thresholds", "0.2", "0.4", "--mask_csv", "easi3r=masks_sintel_easi3r__t0.1.csv"])
    (e,) = results
    assert any("masks_sintel_easi3r__t0.1.csv" in n for n in e["notes"])
    assert [b["n"] for b in e["bins"]["dyn_frac"]] == [3, 2, 1] and set(e["bins"]) == {"dyn_frac"}
    assert e["figures"] == []
    with pytest.raises(SystemExit):
        ma.main(["--paths", paths, "--bin_thresholds", "0.3", "0.1"])


def test_without_motion_stats_falls_back_to_eval_dyn_frac(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res, with_stats=False)
    results, skipped = ma.main(["--paths", paths, "--no_figures"])
    (v,) = results
    assert v["sintel"][0]["dyn_frac"] == pytest.approx(0.021)
    assert all(math.isnan(r["comoving_frac"]) for r in v["sintel"])
    assert {c["x"] for c in v["corr"]} == {"dyn_frac"}
    assert set(v["bins"]) == {"dyn_frac"} and any("largest_comp_frac" in n for n in v["notes"])
    md = open(os.path.join(res, "motion_analysis.md")).read()
    assert "no motion_stats_sintel.csv" in md
    assert sorted(m for m, _ in skipped) == ["easi3r", "vggt4d"]


def test_no_csvs_at_all_writes_a_report(tmp_path):
    paths, cfg = write_paths(tmp_path)
    results, skipped = ma.main(["--paths", paths])
    assert results == [] and len(skipped) == 3
    md = open(os.path.join(cfg["cache_root"], "results", "motion_analysis.md")).read()
    assert md.count("skipped") == 3


# ----------------------------------------------------------------------------- end to end, VGGT4D v2 caches
def fake_vggt4d_v2(gt_depth, dyn, w2c, rng):
    """Prediction fields of run/cache_vggt4d.py (cache_version 2): depth exact on static pixels and 1.5x on
    GT-dynamic ones; final poses exact, stage-1 poses perturbed; dynamic score = GT mask (+ noise)."""
    S, H, W = gt_depth.shape
    h_tok, w_tok, L = H // 14, W // 14, 24
    depth = np.where(dyn, 1.5 * gt_depth, gt_depth).astype(np.float32)
    depth[depth <= 0] = 1.0
    stage1 = w2c.copy()
    stage1[:, :3, 3] += rng.normal(scale=0.05, size=(S, 3))
    score = np.clip(dyn * 0.9 + rng.uniform(0, 0.1, dyn.shape), 0, 1).astype(np.float16)
    K = np.tile(np.array([[300.0, 0, W / 2], [0, 300.0, H / 2], [0, 0, 1]], np.float32), (S, 1, 1))
    c2w = np.linalg.inv(np.concatenate([w2c, np.tile([[[0, 0, 0, 1]]], (S, 1, 1))], 1))
    out = {"extrinsic": w2c.astype(np.float32), "extrinsic_stage1": stage1.astype(np.float32),
           "cam2world": c2w.astype(np.float32), "intrinsic": K, "depth": depth,
           "depth_conf": np.ones((S, H, W), np.float32), "world_points": np.zeros((S, H, W, 3), np.float16),
           "world_points_conf": np.ones((S, H, W), np.float32), "images": np.zeros((S, 3, H, W), np.uint8),
           "dyn_score_token": rng.uniform(size=(S, h_tok, w_tok)).astype(np.float16),
           "dyn_map_raw": rng.uniform(size=(S, h_tok, w_tok)).astype(np.float16),
           "dynamic_score": score, "dyn_threshold": np.float32(0.5),
           "dyn_mask_stage1": (score > 0.5).astype(np.uint8), "dyn_mask_refined": dyn.astype(np.uint8),
           "cache_version": 2, "runtime_s": 1.0}
    for a in ("qq", "kk", "qk"):
        for s in ("mean", "std"):
            out[f"layer_{a}_{s}"] = rng.uniform(size=(S, L, h_tok, w_tok)).astype(np.float16)
    for t in ("mean1", "var1", "mean2", "mean3", "var3"):
        out[f"term_{t}"] = rng.uniform(size=(S, h_tok, w_tok)).astype(np.float32)
    return out


def test_end_to_end_vggt4d_v2_caches(tmp_path):
    from data import sintel, tum
    from data.sintel_masks import gt_dynamic_masks
    from eval import run_dynamic_eval, run_mask_eval
    from eval.run_realx3d_eval import vggt_like_resize
    from run.cache_vggt_dynamic import gt_fields
    from tests.fixtures import make_tum
    from tests.sintel_motion_fixture import DEPTH, F, TX, make_sintel_motion

    paths, cfg = write_paths(tmp_path, sintel_root=str(tmp_path / "sintel"), tum_root=str(tmp_path / "tum"))
    rng = np.random.default_rng(0)
    gargs = argparse.Namespace(tum_max_dt=0.02)
    out = os.path.join(cfg["cache_root"], "vggt4d")
    os.makedirs(os.path.join(out, "sintel"))
    os.makedirs(os.path.join(out, "tum"))
    # alley_2 (train): square moving with the camera; ambush_2 (train), cave_2 (heldout): ordinary motion
    for scene, obj_du in [("alley_2", F * TX / DEPTH), ("ambush_2", 4.0), ("cave_2", -6.0)]:
        make_sintel_motion(cfg["sintel_root"], scene=scene, n=5, obj_du=obj_du)
        seq = sintel.load_sequence(cfg["sintel_root"], scene, max_frames=None)
        gt = np.stack([vggt_like_resize(sintel.load_gt_depth(p), SINTEL_HW) for p in seq.depth_paths])
        dyn, _ = gt_dynamic_masks(cfg["sintel_root"], scene, seq.frame_names, SINTEL_HW)
        w2c = np.linalg.inv(seq.c2w)[:, :3, :4]
        np.savez_compressed(os.path.join(out, "sintel", scene + ".npz"),
                            **fake_vggt4d_v2(gt, dyn, w2c, rng), **gt_fields(seq, "sintel", gargs))
    for folder in ("rgbd_dataset_freiburg3_walking_xyz", "rgbd_dataset_freiburg3_sitting_static"):
        make_tum(cfg["tum_root"], folder=folder, n_rgb=40)
    for scene in ("fr3_walking_xyz", "fr3_sitting_static"):
        seq = tum.load_sequence(cfg["tum_root"], scene, num_frames=4, stride=2)
        gt = np.stack([vggt_like_resize(tum.load_gt_depth(p), TUM_HW) for p in seq.depth_paths])
        w2c = np.linalg.inv(seq.c2w)[:, :3, :4]
        np.savez_compressed(os.path.join(out, "tum", scene + ".npz"),
                            **fake_vggt4d_v2(gt, np.zeros(gt.shape, bool), w2c, rng), **gt_fields(seq, "tum", gargs))

    from data import sintel_masks
    sintel_masks.main(["--paths", paths, "--model", "vggt4d"])
    run_dynamic_eval.main(["--paths", paths, "--model", "vggt4d"])
    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--dataset", "sintel"])
    results, skipped = ma.main(["--paths", paths, "--models", "vggt4d", "vggt"])
    assert skipped and skipped[0][0] == "vggt"
    (r,) = results
    s = {x["scene"]: x for x in r["sintel"]}
    assert set(s) == {"alley_2", "ambush_2", "cave_2"} and s["cave_2"]["partition"] == "heldout"
    assert s["alley_2"]["comoving_frac"] > 0 and s["alley_2"]["comoving_of_dyn"] == pytest.approx(1.0)
    assert s["ambush_2"]["comoving_frac"] == 0 and s["cave_2"]["comoving_frac"] == 0
    for x in s.values():
        assert x["status"] == "ok"
        assert x["ATE"] < 1e-4 and x["stage1_ATE"] > x["ATE"]           # exact final, perturbed stage-1 poses
        assert x["depth_dynamic_AbsRel"] > x["depth_static_AbsRel"]      # 1.5x on dynamic pixels
        assert x["mask_iou"] > 0.9 and 0 < x["largest_comp_frac"] < x["dyn_frac"] + 1e-9 + 0.2
    # only alley_2 has co-moving content (< 3 scenes): comoving_frac correlations skipped with a note
    pairs = {(c["x"], c["y"]) for c in r["corr"]}
    assert ("dyn_frac", "stage1_ATE") in pairs and not any(x == "comoving_frac" for x, _ in pairs)
    assert any("comoving_frac" in n and "no comoving_frac correlations" in n for n in r["notes"])
    (r1,), _ = ma.main(["--paths", paths, "--models", "vggt4d", "--no_figures", "--comoving_min_scenes", "1"])
    assert ("comoving_frac", "mask_iou") in {(c["x"], c["y"]) for c in r1["corr"]}
    t = {x["scene"]: x for x in r["tum"]}
    assert t["fr3_walking_xyz"]["human_motion"] == "walking" and t["fr3_sitting_static"]["camera"] == "static"
    assert r["paired"]["n"] == 3 and r["paired"]["n_dynamic_worse"] == 3
    # newer eval columns: the fixture camera dollies 2 units -> not degenerate; static-pixel fit is exact
    assert not any(x["pose_degenerate"] for x in r["sintel"]) and s["alley_2"]["gt_path_length"] == pytest.approx(2.0)
    assert r["paired_staticfit"]["n"] == 3 and r["paired_staticfit"]["mean_static"] < 1e-6
    assert all(x["depth_scale_ratio"] >= 1 for x in s.values())
    md = open(os.path.join(cfg["cache_root"], "results", "motion_analysis.md")).read()
    assert "## vggt4d" in md and "stage1_ATE" in md and "alley_2" in md
    assert os.path.exists(os.path.join(cfg["cache_root"], "figures", "motion_analysis", "vggt4d_scatter.png"))


# ----------------------------------------------------------------------------- degenerate poses + static-pixel fit
STILL = {"alley_1": 0.0, "bamboo_1": 0.02, "fr3_walking_static": 0.01, "fr3_sitting_static": 0.005}


def add_new_eval_columns(res, model="vggt"):
    """Give the synthetic dynamic CSVs the newer run_dynamic_eval columns: GT path stats + pose_degenerate
    (the STILL sequences: ATE 0, AUC 1, as the degenerate alignment produces) and the static-pixel fit."""
    for ds in ("sintel", "tum"):
        path = os.path.join(res, f"dynamic_{ds}_{model}.csv")
        rows = ma.read_csv(path)
        for r in rows:
            L = STILL.get(r["scene"], 2.0)
            r.update(gt_path_length=L, gt_rot_total_deg=5.0, ate_rel=float(r["ATE"]) / L if L else "nan",
                     pose_degenerate=L < 0.1, min_path_length=0.1, min_rot_deg=0.0)
            if r["scene"] in STILL:
                r.update(ATE=0.0, **{"AUC@30": 1.0})
            if ds == "sintel":
                df = float(r["dyn_frac"])
                r.update({"depth_staticfit_AbsRel": 0.1, "depth_staticfit_static_AbsRel": 0.05,
                          "depth_staticfit_dynamic_AbsRel": 0.05 + 2 * df, "depth_scale_ratio": 1 + df})
        write_rows(path, rows)


def test_degenerate_poses_excluded_and_listed(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)
    results, _ = ma.main(["--paths", paths, "--models", "vggt"])
    (v,) = results
    s = {r["scene"]: r for r in v["sintel"]}
    assert s["alley_1"]["pose_degenerate"] and s["bamboo_1"]["pose_degenerate"]
    assert math.isnan(s["alley_1"]["ATE"]) and math.isnan(s["alley_1"]["AUC@30"])
    assert s["alley_1"]["pose_raw"]["ATE"] == 0.0 and s["alley_1"]["pose_raw"]["AUC@30"] == 1.0
    assert finite_depth(s["alley_1"])                                 # depth still counts
    corr = {(c["x"], c["y"]): c for c in v["corr"]}
    assert corr[("dyn_frac", "ATE")]["n"] == 4                        # 6 scenes - 2 degenerate
    assert corr[("dyn_frac", "ATE")]["rho"] == pytest.approx(1.0)
    assert corr[("dyn_frac", "depth_AbsRel")]["n"] == 6
    assert ("dyn_frac", "ate_rel") in corr
    small = v["bins"]["dyn_frac"][0]
    assert small["n"] == 2 and small["ATE"] == pytest.approx(0.18)    # only alley_2; alley_1 left out
    t = {r["scene"]: r for r in v["tum"]}
    assert t["fr3_sitting_static"]["pose_degenerate"] and not t["fr3_walking_xyz"]["pose_degenerate"]
    groups = {g["group"]: g for g in v["tum_groups"]}
    assert math.isnan(groups["static camera"]["ATE"]) and finite(groups["static camera"]["depth_AbsRel"])
    md = open(os.path.join(res, "motion_analysis.md")).read()
    sec = md.split("### Pose-degenerate sequences")[1].split("###")[0]
    for scene in STILL:
        assert scene in sec
    assert "fr3_walking_xyz" not in sec
    assert "| vggt | 6 | 4 |" in md                                   # overview: 4 degenerate (Sintel + TUM)


def finite(v):
    return isinstance(v, float) and math.isfinite(v)


def finite_depth(r):
    return finite(r["depth_AbsRel"]) and finite(r["depth_staticfit_static_AbsRel"])


def test_threshold_override_recomputes_flag(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--no_figures", "--min_path_length", "0.015"])
    deg = sorted(r["scene"] for r in v["sintel"] + v["tum"] if r["pose_degenerate"])
    assert deg == ["alley_1", "fr3_sitting_static", "fr3_walking_static"]      # bamboo_1 (0.02) now kept
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--no_figures", "--min_path_length", "0.001",
                       "--min_rot_deg", "10"])
    assert all(r["pose_degenerate"] for r in v["sintel"] + v["tum"])            # rotation 5 deg < 10 everywhere


def test_old_csvs_without_new_columns_keep_working(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)                                     # no pose_degenerate / staticfit columns
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--no_figures", "--min_path_length", "1"])
    assert not any(r["pose_degenerate"] for r in v["sintel"] + v["tum"])    # nothing to recompute from
    assert v["paired"]["n"] == 6 and v["paired_staticfit"]["n"] == 0
    md = open(os.path.join(res, "motion_analysis.md")).read()
    assert "Pose-degenerate" not in md and "static-pixel scale |" not in md


def test_both_depth_scale_fits_reported(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt"])
    pa, ps = v["paired"], v["paired_staticfit"]
    assert pa["fit"] == "all" and ps["fit"] == "static" and pa["n"] == ps["n"] == 6
    assert ps["mean_static"] == pytest.approx(0.05) and pa["mean_static"] == pytest.approx(0.1)
    assert ps["rho_gap_dyn_frac"] == pytest.approx(1.0)
    assert "depth_staticfit_AbsRel" in {c["y"] for c in v["corr"]}
    assert "depth_staticfit_static_AbsRel" in v["bin_metrics"]
    md = open(os.path.join(res, "motion_analysis.md")).read()
    paired = md.split("static vs dynamic depth AbsRel (paired)")[1].split("###")[0]
    assert "| all-pixel scale | 6 |" in paired and "| static-pixel scale | 6 |" in paired
    assert "depth_scale_ratio" in md
    assert os.path.getsize(os.path.join(cfg["cache_root"], "figures", "motion_analysis",
                                        "vggt_static_vs_dynamic.png")) > 0


# ----------------------------------------------------------------------------- scale outliers, medians, bins, co-moving gate
def set_ratio(res, scene, ratio, static=0.9, model="vggt"):
    """Give one scene a wild static-pixel fit (like ambush_2's ratio 8.5 on the first real VGGT run)."""
    path = os.path.join(res, f"dynamic_sintel_{model}.csv")
    rows = ma.read_csv(path)
    for r in rows:
        if r["scene"] == scene:
            r.update(depth_scale_ratio=ratio, depth_staticfit_AbsRel=static, depth_staticfit_static_AbsRel=static,
                     depth_staticfit_dynamic_AbsRel=static + 5.0)
    write_rows(path, rows)


def test_scale_outlier_excluded_from_static_pixel_statistics(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)
    set_ratio(res, "ambush_2", 8.5)
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt"])
    s = {r["scene"]: r for r in v["sintel"]}
    a = s["ambush_2"]
    assert a["scale_outlier"] and not any(r["scale_outlier"] for n, r in s.items() if n != "ambush_2")
    assert all(math.isnan(a[k]) for k in ma.STATICFIT_KEYS)
    assert a["staticfit_raw"]["depth_staticfit_static_AbsRel"] == 0.9 and a["depth_scale_ratio"] == 8.5
    assert finite(a["depth_AbsRel"]) and finite(a["depth_static_AbsRel"])         # all-pixel fit still counts
    # paired table: static-pixel row without ambush_2, unaffected by its huge gap; all-pixel row keeps it
    assert v["paired"]["n"] == 6 and v["paired_staticfit"]["n"] == 5
    assert v["paired_staticfit"]["n_gap_dyn_frac"] == 5 and v["paired_staticfit"]["rho_gap_dyn_frac"] == pytest.approx(1.0)
    assert v["paired_staticfit"]["mean_gap"] < 1
    corr = {(c["x"], c["y"]): c for c in v["corr"]}
    assert corr[("dyn_frac", "depth_staticfit_AbsRel")]["n"] == 5 and corr[("dyn_frac", "depth_AbsRel")]["n"] == 6
    moderate = v["bins"]["dyn_frac"][1]                                          # ambush_2, bamboo_1
    assert "ambush_2" in moderate["scenes"] and moderate["n"] == 2 and moderate["n_staticfit"] == 1
    assert moderate["depth_staticfit_static_AbsRel"] == pytest.approx(0.05)
    assert moderate["n_metric"]["depth_staticfit_static_AbsRel"] == 1 and moderate["n_metric"]["depth_AbsRel"] == 2
    md = open(os.path.join(res, "motion_analysis.md")).read()
    sec = md.split("### Depth scale outliers")[1].split("###")[0]
    assert "ambush_2" in sec and "8.500" in sec and "0.900" in sec and "bamboo_1" not in sec
    assert any("ambush_2" in n and "depth-scale outlier" in n for n in v["notes"])
    assert "| vggt | 6 | 4 | 1 |" in md                                         # overview: scale outliers column
    # configurable range: 0.1 .. 10 keeps it
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--no_figures", "--scale_ratio_range", "0.1", "10"])
    assert not any(r["scale_outlier"] for r in v["sintel"]) and v["paired_staticfit"]["n"] == 6
    assert "Depth scale outliers" not in open(os.path.join(res, "motion_analysis.md")).read()
    with pytest.raises(SystemExit):
        ma.main(["--paths", paths, "--scale_ratio_range", "2", "0.5"])


def test_scale_ratio_bounds_inclusive_and_nan_kept():
    for ratio, out in ((0.5, False), (2.0, False), (0.49, True), (2.01, True), (float("nan"), False)):
        r = {"depth_scale_ratio": ratio, **{k: 0.1 for k in ma.STATICFIT_KEYS}}
        ma.apply_scale_exclusion(r, None)
        assert r["scale_outlier"] is out and math.isnan(r["depth_staticfit_AbsRel"]) is out


def test_paired_medians_and_overview_leads_with_median(tmp_path):
    recs = [{"scene": s, "partition": "train", "dyn_frac": d, "depth_static_AbsRel": st,
             "depth_dynamic_AbsRel": dy, "depth_gap": dy - st}
            for s, d, st, dy in [("a", 0.1, 0.1, 0.2), ("b", 0.2, 0.1, 0.4), ("c", 0.3, 0.4, 3.0)]]
    out = ma.paired_static_dynamic(recs)
    assert out["median_static"] == pytest.approx(0.1) and out["median_dynamic"] == pytest.approx(0.4)
    assert out["median_gap"] == pytest.approx(0.3) and out["mean_gap"] == pytest.approx((0.1 + 0.3 + 2.6) / 3)
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)
    ma.main(["--paths", paths, "--models", "vggt", "--no_figures"])
    md = open(os.path.join(res, "motion_analysis.md")).read()
    header = [l for l in md.splitlines() if l.startswith("| model |")][0]
    cols = [c.strip() for c in header.strip("|").split("|")]
    assert cols.index("dyn − static median (all-px)") < cols.index("dyn − static mean (all-px)")
    assert cols.index("dyn − static median (static-px)") < cols.index("dyn − static mean (all-px)")
    paired = md.split("static vs dynamic depth AbsRel (paired)")[1].split("###")[0]
    assert "median static" in paired and "median dynamic" in paired and "mean static" in paired


def test_bins_ate_rel_first_and_pose_n(tmp_path):
    assert ma.bin_metric_order(["ATE", "RPE_trans", "ate_rel", "stage1_ATE", "stage1_ate_rel", "depth_AbsRel"]) == \
        ["ate_rel", "ATE", "RPE_trans", "stage1_ate_rel", "stage1_ATE", "depth_AbsRel"]
    assert ma.bin_metric_order(["ate_rel", "depth_AbsRel"]) == ["ate_rel", "depth_AbsRel"]   # no raw ATE
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    add_new_eval_columns(res)                                    # alley_1, bamboo_1 pose-degenerate
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt"])
    m = v["bin_metrics"]
    assert m.index("ate_rel") < m.index("ATE")
    small, moderate, large = v["bins"]["dyn_frac"]
    assert (small["n"], small["n_pose"]) == (2, 1) and (moderate["n"], moderate["n_pose"]) == (2, 1)
    assert (large["n"], large["n_pose"]) == (2, 2) and small["n_metric"]["ATE"] == 1
    md = open(os.path.join(res, "motion_analysis.md")).read()
    sec = md.split("### Sintel: bins by dyn_frac")[1].split("###")[0]
    header = [l for l in sec.splitlines() if l.startswith("| bin |")][0]
    cols = [c.strip() for c in header.strip("|").split("|")]
    assert cols[:6] == ["bin", "range", "n", "train / heldout", "n pose", "n static-px"]
    assert cols.index("ate_rel") < cols.index("ATE")
    assert "| small | [0, 0.1) | 2 | 2 / 0 | 1 | 2 |" in sec


def test_plot_bins_uses_per_metric_n(tmp_path, monkeypatch):
    table = ma.bin_table([{"scene": "a", "partition": "train", "dyn_frac": 0.05, "ATE": float("nan"), "ate_rel": float("nan"),
                           "depth_AbsRel": 0.1},
                          {"scene": "b", "partition": "train", "dyn_frac": 0.06, "ATE": 1.0, "ate_rel": 0.5,
                           "depth_AbsRel": 0.2}], "dyn_frac", (0.1, 0.3), ["ate_rel", "ATE", "depth_AbsRel"])
    labels = []
    plt = ma._plt()
    orig = plt.Axes.set_xticks
    monkeypatch.setattr(plt.Axes, "set_xticks",
                        lambda self, ticks, lab=None, **kw: (labels.append(list(lab or [])), orig(self, ticks, lab, **kw))[1])
    ma.plot_bins(table, "dyn_frac", ["ate_rel", "ATE", "depth_AbsRel"], "vggt", str(tmp_path / "b.png"))
    assert labels[0][0] == "small\nn=1" and labels[1][0] == "small\nn=1" and labels[2][0] == "small\nn=2"


def test_comoving_skipped_with_few_comoving_scenes(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = os.path.join(cfg["cache_root"], "results")
    write_synthetic_results(res)
    path = os.path.join(res, "motion_stats_sintel.csv")
    rows = ma.read_csv(path)
    for r in rows:                                        # only bamboo_1 and market_2 above 1% now
        if r["scene"] not in ("bamboo_1", "market_2"):
            r["comoving_frac"] = 0.005
    write_rows(path, rows)
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--bin_by", "dyn_frac", "comoving_frac"])
    assert not any(c["x"] == "comoving_frac" for c in v["corr"]) and set(v["bins"]) == {"dyn_frac"}
    note = [n for n in v["notes"] if "comoving_frac" in n]
    assert note and "only 2 scene(s) with comoving_frac > 0.01" in note[0]
    md = open(os.path.join(res, "motion_analysis.md")).read()
    assert "no comoving_frac correlations or bins" in md and "bins by comoving_frac" not in md
    assert "most co-moving" in md                          # the descriptive top-5 table stays
    # 2 such scenes meet --comoving_min_scenes 2: the analysis runs (the gate is inclusive)
    (v,), _ = ma.main(["--paths", paths, "--models", "vggt", "--no_figures", "--bin_by", "comoving_frac",
                       "--comoving_min_scenes", "2"])
    assert any(c["x"] == "comoving_frac" for c in v["corr"]) and set(v["bins"]) == {"comoving_frac"}
