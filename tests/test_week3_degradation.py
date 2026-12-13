"""
Week 3, degradation side: scripts/confusion_degradation.py, scripts/layer_study.py, scripts/failure_cases.py on
fake caches with known answers (no GPU, no data).

Usage:
    python -m pytest tests/test_week3_degradation.py -q
"""
import os

import numpy as np
import pytest

from data import static_synth as ss
from data.degraded import MASK_FILE, condition_dir
from tests.test_static_synth import N_FRAMES, VH, VW, fake_cache, read_csv, world  # noqa: F401 (fixture)

S, L = N_FRAMES, 24
HT, WT = VH // 14, VW // 14                      # VGGT token grid: 28 x 37
PATCH = (slice(150, 250), slice(200, 320))       # pixels; 14-aligned enough for a clean token majority


def layer_fields(rng, shift_layer=None, shift=0.0, region=None, region_layer=None):
    """Fake VGGT4D v2 per-layer stats: N(0, 1) noise; + shift on one layer; + 3 inside a token region."""
    out = {}
    for pair in ("qq", "kk", "qk"):
        for stat in ("mean", "std"):
            x = rng.standard_normal((S, L, HT, WT)).astype(np.float32)
            if pair == "qq" and stat == "mean":
                if shift_layer is not None:
                    x[:, shift_layer] += shift
                if region is not None:
                    x[:, region_layer][region] += 3.0
            out[f"layer_{pair}_{stat}"] = x.astype(np.float16)
    out["term_mean1"] = rng.standard_normal((S, HT, WT)).astype(np.float32)
    return out


@pytest.fixture
def study(world, tmp_path):
    """Clean / degraded VGGT4D caches for every study + the degradation_study CSVs."""
    from data import splits
    from scripts import degradation_study as dstudy
    cache = world["cache"]
    rng = np.random.default_rng(3)
    ref = ss.clean_ref_path(cache, "vggt4d", "lowlight", "Akikaze")
    fake_cache(ref, rng=rng, extra=layer_fields(rng))
    # real degraded capture: 30 % flagged, qq_mean layer 5 shifted by +2 std
    fake_cache(ref.replace("__val", "__train"), flag=rng.random((S, VH, VW)) < 0.3, split="train",
               extra=layer_fields(rng, shift_layer=5, shift=2.0), rng=rng)
    for s in (1, 5):                             # sweep: severity s flags s * 10 %, qq_mean layer 20 shifted by s
        fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", f"static__jpeg_{s}"),
                   flag=rng.random((S, VH, VW)) < 0.1 * s, condition=f"static__jpeg_{s}",
                   extra={"source_condition": "lowlight", **layer_fields(rng, shift_layer=20, shift=float(s))},
                   rng=rng)
    # temporal: frame 10 flagged everywhere
    ft = np.zeros((S, VH, VW), bool)
    ft[10] = True
    cond_t = "static__jpeg_5__frame10"
    dt = condition_dir(cache, ss.DATASET, "Akikaze", cond_t)
    os.makedirs(dt, exist_ok=True)
    np.savez_compressed(os.path.join(dt, MASK_FILE), mask_vggt=ft)
    fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", cond_t), flag=ft, condition=cond_t,
               extra={"source_condition": "lowlight", **layer_fields(rng)}, rng=rng)
    # patch: flags exactly the patch; qq_mean layer 7 is high inside it
    region = np.zeros((S, VH, VW), bool)
    region[:, PATCH[0], PATCH[1]] = True
    cond_p = "static__jpeg_5__patch"
    dp = condition_dir(cache, ss.DATASET, "Akikaze", cond_p)
    os.makedirs(dp, exist_ok=True)
    np.savez_compressed(os.path.join(dp, MASK_FILE), mask_vggt=region)
    from scripts.layer_study import to_grid
    tok = to_grid(region, (HT, WT))
    fake_cache(ss.synth_cache_path(cache, "vggt4d", "Akikaze", cond_p), flag=region, condition=cond_p,
               extra={"source_condition": "lowlight", **layer_fields(rng, region=tok, region_layer=7)}, rng=rng)
    extra = [] if splits.partition("realx3d", "Akikaze") == "train" else ["--include_heldout"]
    out = str(tmp_path / "study")
    dstudy.main(["--paths", world["cfg"], "--specs", "vggt4d:dyn_mask_stage1", "--geom_models", "vggt4d",
                 "--out_dir", out, "--rank_pixels", "20000", "--sections", "real_masks", "sweep", "temporal",
                 "patch"] + extra)
    return {**world, "study_dir": out, "extra": extra, "tmp": tmp_path}


def test_confusion_table(study):
    from scripts import confusion_degradation as cd
    out = str(study["tmp"] / "conf")
    cd.main(["--paths", study["cfg"], "--study_dir", study["study_dir"], "--out_dir", out])
    rows = read_csv(os.path.join(out, "degradation_as_motion.csv"))
    get = {(r["source"], r["mode"], r["region"], r["type"], r["severity"]): r for r in rows}
    real = get[("realx3d", "all", "all", "low_light", "-")]
    assert float(real["fpr_clean_mean"]) == 0 and float(real["fpr_deg_mean"]) == pytest.approx(0.3, abs=0.01)
    assert real["conditions"] == "lowlight" and float(real["frac_scenes_worse"]) == 1
    assert float(get[("synthetic", "all", "all", "jpeg", "5")]["fpr_deg_mean"]) == pytest.approx(0.5, abs=0.01)
    assert float(get[("synthetic", "frame", "degraded_frame", "jpeg", "5")]["fpr_deg_mean"]) == 1
    assert float(get[("synthetic", "frame", "other_frames", "jpeg", "5")]["fpr_deg_mean"]) == 0
    assert float(get[("synthetic", "patch", "patch", "jpeg", "5")]["fpr_deg_mean"]) == 1
    assert float(get[("synthetic", "patch", "outside_patch", "jpeg", "5")]["fpr_deg_mean"]) == 0
    assert get[("synthetic", "patch", "outside_patch", "jpeg", "5")]["degraded"] == "False"
    assert os.path.exists(os.path.join(out, "figures", "degradation_as_motion_vggt4d_dyn_mask_stage1.png"))


def test_confusion_without_inputs(world, tmp_path, capsys):
    from scripts import confusion_degradation as cd
    assert cd.main(["--paths", world["cfg"], "--study_dir", str(tmp_path / "none")]) is None
    assert "run scripts.degradation_study first" in capsys.readouterr().out


def test_layer_study(study):
    from scripts import layer_study as ls
    out = str(study["tmp"] / "layers")
    ls.main(["--paths", study["cfg"], "--out_dir", out, "--models", "vggt4d", "--rank_pixels", "20000"]
            + study["extra"])
    rank = read_csv(os.path.join(out, "layer_ranking.csv"))
    top = {(r["source"], r["condition"]): r for r in rank if r["rank"] == "1"}
    real = top[("real", "lowlight")]
    assert (real["field"], real["layer"], real["in_vggt4d_band"]) == ("qq_mean", "5", "True")   # band 3-7
    assert float(real["effect"]) == pytest.approx(2.0, abs=0.1) and float(real["shift_strength"]) > 0.8
    sw = top[("sweep", "static__jpeg_5")]
    assert (sw["field"], sw["layer"], sw["in_vggt4d_band"]) == ("qq_mean", "20", "True")        # band 17-21

    summ = read_csv(os.path.join(out, "layer_summary.csv"))
    pick = {(r["source"], r["field"], r["layer"]): r for r in summ}
    p7 = pick[("patch", "qq_mean", "7")]
    assert float(p7["loc_auroc_mean"]) > 0.95 and float(p7["loc_auroc_ref_mean"]) == pytest.approx(0.5, abs=0.06)
    assert float(p7["effect_in_mean"]) == pytest.approx(3.0, abs=0.3) and abs(float(p7["effect_out_mean"])) < 0.2
    assert abs(float(pick[("patch", "qq_mean", "8")]["loc_gain_mean"])) < 0.1
    assert pick[("real", "kk_mean", "5")]["in_vggt4d_band"] == "False"                         # kk: layer 0 only
    assert pick[("real", "term_mean1", "")]["layer"] == ""
    assert os.path.exists(os.path.join(out, "figures", "layers_real_vggt4d.png"))
    assert os.path.exists(os.path.join(out, "figures", "layers_patch_vggt4d.png"))


def test_to_grid_and_band():
    from scripts.layer_study import in_vggt4d_band, to_grid
    r = np.zeros((1, 28, 28), bool)
    r[0, :14, :14] = True
    assert to_grid(r, (2, 2)).tolist() == [[[True, False], [False, False]]]
    assert to_grid(r, (3, 3)).shape == (1, 3, 3)                         # nearest when the grid does not divide
    assert in_vggt4d_band("qk_std", 0) and not in_vggt4d_band("qk_std", 1) and not in_vggt4d_band("term_x", None)


def test_failure_cases(study):
    from scripts import failure_cases as fc
    out = str(study["tmp"] / "fail")
    drawn = fc.main(["--paths", study["cfg"], "--study_dir", study["study_dir"], "--out_dir", out,
                     "--specs", "vggt4d:dyn_mask_stage1", "--n_frames", "2"])
    by = {}
    for d in drawn:
        by.setdefault(d["source"], d)                                    # rank 1 of each study
    assert set(by) == {"real", "sweep", "frame", "patch"}
    assert by["frame"]["frames"].split()[0] == "10"
    assert by["sweep"]["condition"] == "static__jpeg_5"                  # the larger delta_fpr first
    assert by["patch"]["rank_value"] == pytest.approx(1.0)
    for d in drawn:
        assert os.path.exists(d["figure"])
    assert len(read_csv(os.path.join(out, "failure_cases.csv"))) == len(drawn)
