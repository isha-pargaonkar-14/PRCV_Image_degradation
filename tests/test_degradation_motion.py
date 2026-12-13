"""
scripts/degradation_motion.py: degraded vs clean motion masks / pose / depth, on synthetic eval CSVs (exact
numbers), on fake VGGT4D caches (Isha's v2 format + lite degraded copies) run through the evals with
--run_missing, and on a patch-mode condition read from fake Easi3R caches (inside vs outside the patch).

Usage:
    python -m pytest tests/test_degradation_motion.py -q
"""
import csv
import json
import os

import numpy as np
import pytest

from eval.run_mask_eval import write_csv
from scripts import degradation_motion as dm
from tests.mask_cache_fixture import HW, easi3r_cache, sintel_scene, to_tokens, vggt4d_cache, write_paths

HAZE3, JPEG1, JPEG5 = "dynamic__haze_3", "dynamic__jpeg_1", "dynamic__jpeg_5"
T = 0.3                                                       # clean vggt4d_global threshold of the CSV test


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def mask_row(scene, cond, part, tp, fn, fp, tn, ap=0.5, auroc=0.8):
    n_dyn, n_sta = tp + fn, fp + tn
    return {"dataset": "sintel", "model": "vggt4d", "scene": scene, "condition": cond, "score_key": "vggt4d_global",
            "dyn_thresh": T, "level": "sequence", "frame": "", "n_frames": 5, "n_valid": n_dyn + n_sta,
            "n_gt_dyn": n_dyn, "n_gt_static": n_sta, "n_pred_dyn": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else float("nan"), "fpr": fp / n_sta,
            "miss_rate": fn / n_dyn if n_dyn else float("nan"), "ap": ap, "auroc": auroc,
            "partition": part, "unseen_type": cond == HAZE3}


def frame_row(r):
    return {**r, "level": "frame", "frame": "frame_0001", "tp": 999}         # must be ignored


def dyn_row(scene, cond, part, ate_rel, rpe, absrel, st, dy, degenerate=False, status="ok"):
    return {"dataset": "sintel", "model": "vggt", "scene": scene, "condition": cond, "ate_rel": ate_rel,
            "RPE_rot_deg": rpe, "depth_AbsRel": absrel, "depth_static_AbsRel": st, "depth_dynamic_AbsRel": dy,
            "pose_degenerate": degenerate, "status": status, "partition": part, "unseen_type": cond == HAZE3}


@pytest.fixture
def csv_setup(tmp_path):
    paths, cfg = write_paths(tmp_path)
    res = tmp_path / "cache" / "results"
    res.mkdir(parents=True)
    (res / "thresholds.json").write_text(json.dumps({"vggt4d": {"vggt4d_global": T}}))
    name = f"masks_sintel_vggt4d__vggt4d_global__t{T:g}.csv"
    clean = [mask_row("alley_2", "dynamic", "train", 80, 20, 10, 890),
             mask_row("cave_2", "dynamic", "heldout", 60, 40, 20, 880, ap=0.4, auroc=0.7),
             mask_row("sleeping_1", "dynamic", "train", 0, 0, 5, 995, ap=float("nan"), auroc=float("nan"))]
    write_csv([frame_row(clean[0])] + clean, res / name)
    deg = {JPEG5: [mask_row("alley_2", JPEG5, "train", 50, 50, 100, 800, ap=0.3, auroc=0.6),
                   mask_row("cave_2", JPEG5, "heldout", 30, 70, 40, 860, ap=0.2, auroc=0.6),
                   mask_row("sleeping_1", JPEG5, "train", 0, 0, 300, 700, ap=float("nan"), auroc=float("nan"))],
           JPEG1: [mask_row("alley_2", JPEG1, "train", 78, 22, 12, 888)],                 # cave_2 failed: unpaired
           HAZE3: [mask_row("alley_2", HAZE3, "train", 70, 30, 50, 850),
                   mask_row("sleeping_1", HAZE3, "train", 0, 0, 200, 800, ap=float("nan"), auroc=float("nan"))]}
    for c, rows in deg.items():
        (res / c).mkdir()
        write_csv(rows, res / c / name)
    write_csv([dyn_row("alley_2", "dynamic", "train", 0.1, 1.0, 0.2, 0.15, 0.4),
               dyn_row("cave_2", "dynamic", "heldout", 0.05, 0.5, 0.1, 0.1, 0.2, degenerate=True),
               dyn_row("temple_2", "dynamic", "heldout", 0.2, 2.0, 0.3, 0.2, 0.5)], res / "dynamic_sintel_vggt.csv")
    write_csv([dyn_row("alley_2", JPEG5, "train", 0.3, 1.5, 0.25, 0.2, 0.6),
               dyn_row("cave_2", JPEG5, "heldout", 0.9, 0.9, 0.2, 0.15, 0.3, degenerate=True),
               dyn_row("temple_2", JPEG5, "heldout", float("nan"), float("nan"), float("nan"), float("nan"),
                       float("nan"), status="FAILED: broken")], res / JPEG5 / "dynamic_sintel_vggt.csv")
    tum = tmp_path / "cache" / "vggt" / "tum"
    tum.mkdir(parents=True)
    (tum / "fr3_walking_xyz.npz").write_bytes(b"x")          # a cache without its CSV -> a missing-input command
    return paths, cfg, res


def by(rows, **kw):
    out = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(out) == 1, (kw, out)
    return out[0]


def test_parse_and_discover(csv_setup):
    paths, cfg, res = csv_setup
    assert dm.parse_degraded("dynamic") is None and dm.parse_degraded("lowlight") is None
    assert dm.parse_degraded("dynamic__blur_3") is None
    i = dm.parse_degraded("dynamic__low_light_5__patch_frame3")
    assert (i["type"], i["severity"], i["mode"], i["frame"], i["unseen"]) == ("low_light", 5, "patch", 3, False)
    assert dm.parse_degraded(HAZE3)["unseen"] is True
    found = [i["condition"] for i in dm.discover_conditions(cfg["cache_root"], dm.MODELS, ["sintel", "tum"])]
    assert found == [HAZE3, JPEG1, JPEG5]                    # degrade.DEGRADATIONS order, then severity


def test_csv_comparison_exact(csv_setup, capsys):
    paths, cfg, res = csv_setup
    dm.main(["--paths", paths, "--datasets", "sintel", "tum"])
    masks = read_rows(res / "degradation_motion_masks.csv")
    r = by(masks, condition=JPEG5, group="train")
    assert r["n_scenes"] == "1" and r["model"] == "vggt4d" and r["unseen_type"] == "False"
    assert float(r["clean_miss_rate"]) == pytest.approx(0.2) and float(r["deg_miss_rate"]) == pytest.approx(0.5)
    assert float(r["delta_miss_rate"]) == pytest.approx(0.3)
    assert float(r["delta_fpr"]) == pytest.approx(90 / 900)
    assert float(r["delta_iou"]) == pytest.approx(50 / 200 - 80 / 110)
    assert float(r["delta_ap"]) == pytest.approx(-0.2) and float(r["delta_auroc"]) == pytest.approx(-0.2)
    h = by(masks, condition=JPEG5, group="heldout")
    assert float(h["delta_miss_rate"]) == pytest.approx(0.3) and h["n_scenes"] == "1"
    s = by(masks, condition=JPEG5, group="static")                       # sleeping_1 is not a "train" moving scene
    assert float(s["clean_fpr"]) == pytest.approx(0.005) and float(s["deg_fpr"]) == pytest.approx(0.3)
    assert float(s["delta_flagged"]) == pytest.approx(0.295) and s["clean_miss_rate"] in ("", "nan")
    assert by(masks, condition=HAZE3, group="static")["unseen_type"] == "True"
    assert not [x for x in masks if x["condition"] == JPEG1 and x["group"] == "heldout"]   # unpaired scene left out
    scenes = read_rows(res / "degradation_motion_masks_scenes.csv")
    assert by(scenes, condition=JPEG5, scene="sleeping_1")["group"] == "static"

    geo = read_rows(res / "degradation_motion_geometry.csv")
    g = by(geo, model="vggt", dataset="sintel", condition=JPEG5, group="train")
    assert float(g["delta_ate_rel"]) == pytest.approx(0.2) and float(g["delta_depth_dynamic_AbsRel"]) == pytest.approx(0.2)
    g = by(geo, model="vggt", dataset="sintel", condition=JPEG5, group="heldout")
    assert g["n_scenes"] == "1" and g["n_pose_degenerate"] == "1"        # temple_2 FAILED; cave_2 degenerate
    assert g["n_ate_rel"] == "0" and g["delta_ate_rel"] in ("", "nan")
    assert float(g["delta_depth_AbsRel"]) == pytest.approx(0.1)          # depth of a degenerate scene still counts

    md = (res / "degradation_motion.md").read_text()
    for s_ in ("Static scenes (no GT motion)", "haze (unseen)", "## Pose / depth: vggt on sintel",
               "Pose-degenerate scenes", "## Headlines", "## Missing inputs",
               f"python -m eval.run_dynamic_eval --paths {paths} --model vggt --datasets tum", "easi3r: no clean"):
        assert s_ in md, s_
    figs = os.listdir(tmp := os.path.join(cfg["cache_root"], "figures", "degradation_motion"))
    for f in ("vggt4d_miss_rate_severity.png", "vggt4d_fpr_heatmap.png", "vggt4d_static_fpr_heatmap.png",
              "vggt_sintel_ate_rel_heatmap.png", "vggt_sintel_depth_static_AbsRel_severity.png"):
        assert f in figs, (f, tmp)
    assert "vggt_tum_ate_rel_heatmap.png" not in figs                    # no TUM CSVs
    out = capsys.readouterr().out
    assert "evaluation CSVs missing" in out


def test_list_commands_and_bad_condition(csv_setup, capsys):
    paths, cfg, res = csv_setup
    dm.main(["--paths", paths, "--list_commands"])
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1] == f"python -m eval.run_dynamic_eval --paths {paths} --model vggt --datasets tum"
    assert not (res / "degradation_motion.md").exists()
    with pytest.raises(SystemExit, match="not a degraded"):
        dm.main(["--paths", paths, "--conditions", "dynamic"])


# ----------------------------------------------------------------------------- fake caches end to end
def test_run_missing_on_fake_vggt4d_caches(tmp_path):
    from tests.test_vggt4d_global import lite_copy, real_range_terms
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "sintel"
    for i, scene in enumerate(("alley_2", "cave_2", "sleeping_1")):
        names, gt, _ = sintel_scene(cfg, scene, static=scene == "sleeping_1")
        tok = to_tokens(gt)
        vggt4d_cache(out / f"{scene}.npz", names, scene, tok, terms=real_range_terms(tok, seed=i))
        # JPEG 5: every token gets the terms of a mostly moving token -> static pixels look like motion
        lite_copy(out / f"{scene}.npz", out / f"{scene}__{JPEG5}.npz", JPEG5,
                  term_fn=lambda t: real_range_terms(np.full_like(t["mean1"], 0.8), seed=9))
    res = tmp_path / "cache" / "results"
    res.mkdir(parents=True)
    (res / "thresholds.json").write_text(json.dumps({"vggt4d": {"vggt4d_global": 0.05}}))
    dm.main(["--paths", paths, "--models", "vggt4d", "--datasets", "sintel", "--run_missing"])
    assert (res / "masks_sintel_vggt4d__vggt4d_global__t0.05.csv").exists()
    assert (res / JPEG5 / "masks_sintel_vggt4d__vggt4d_global__t0.05.csv").exists()
    assert (res / JPEG5 / "dynamic_sintel_vggt4d.csv").exists()
    masks = read_rows(res / "degradation_motion_masks.csv")
    s = by(masks, condition=JPEG5, group="static")
    assert float(s["delta_fpr"]) > 0                                     # degradation mistaken for motion
    assert {r["group"] for r in masks} == {"train", "heldout", "static"}
    geo = read_rows(res / "degradation_motion_geometry.csv")
    assert {r["dataset"] for r in geo} == {"sintel"} and all(r["model"] == "vggt4d" for r in geo)
    md = (res / "degradation_motion.md").read_text()
    assert "## Missing inputs" not in md and "vggt4d_global" in md


def test_patch_regions_from_caches(tmp_path):
    from eval import run_mask_eval
    cond = "dynamic__jpeg_3__patch"
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "sintel"
    patch = np.zeros(HW, bool)
    patch[:, 40:56] = True                                   # right of the moving square (cols 16-32)
    for scene in ("alley_2", "cave_2"):
        names, gt, valid = sintel_scene(cfg, scene)
        clean = np.where(gt, 0.9, 0.1).astype(np.float32)
        easi3r_cache(out / f"{scene}.npz", names, scene, clean)
        deg = clean.copy()
        deg[:, patch] = 0.9                                  # the patch lights up as "motion"
        easi3r_cache(out / f"{scene}__{cond}.npz", names, scene, deg, condition=cond)
        d = tmp_path / "cache" / "degraded" / "sintel" / scene / cond
        d.mkdir(parents=True)
        m = np.broadcast_to(patch, gt.shape).copy()
        np.savez_compressed(d / "degrade_mask.npz", mask=m, mask_vggt=m, frame_names=np.array(names))
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--score_key", "easi3r_global", "--dyn_thresh", "0.25"])
    res = tmp_path / "cache" / "results"
    (res / "thresholds.json").write_text(json.dumps({"easi3r": {"easi3r_global": 0.25}}))
    dm.main(["--paths", paths, "--models", "easi3r", "--datasets", "sintel", "--run_missing", "--no_figures"])
    reg = read_rows(res / "degradation_motion_regions.csv")
    r = by(reg, model="easi3r", condition=cond, group="train")
    assert r["mode"] == "patch" and float(r["newfp_inside_frac"]) == pytest.approx(1.0)
    assert float(r["inside_new_fp_rate"]) > 0.9 and float(r["outside_new_fp_rate"]) == 0
    assert float(r["inside_fpr_clean"]) == 0 and float(r["iou_newfp_region"]) > 0.9
    assert float(r["outside_new_miss_rate"]) == 0
    assert by(reg, model="easi3r", condition=cond, group="heldout")["n_scenes"] == "1"
    scenes = read_rows(res / "degradation_motion_regions_scenes.csv")
    assert {x["scene"] for x in scenes} == {"alley_2", "cave_2"}
    md = (res / "degradation_motion.md").read_text()
    assert "inside vs outside the degraded region" in md
    # patch conditions stay out of the severity curves / heatmaps (whole-sequence mode only)
    masks = read_rows(res / "degradation_motion_masks.csv")
    assert masks and dm.curve_data([{**x, "severity": int(x["severity"]),
                                     **{k: float(v) for k, v in x.items() if k.startswith(("clean_", "deg_"))}}
                                    for x in masks], "train", "fpr") == {}
