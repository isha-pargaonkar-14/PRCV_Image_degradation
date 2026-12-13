"""partition / unseen_type columns (data.splits) on every row of eval/run_mask_eval.py and
eval/run_dynamic_eval.py. No GPU or data needed."""
import csv
import os

import numpy as np
import pytest
import yaml

from data.splits import partition, use_for_tuning
from eval import run_dynamic_eval, run_mask_eval
from eval.run_mask_eval import split_columns
from tests.sintel_motion_fixture import make_sintel_motion

SPLIT_COLS = ["partition", "unseen_type"]


def read_csv(path):
    with open(path) as fh:
        r = csv.DictReader(fh)
        return r.fieldnames, list(r)


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "tum_root": str(tmp_path / "tum"),
           "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def save(cfg, model, dataset, name, **fields):
    d = os.path.join(cfg["cache_root"], model, dataset)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f"{name}.npz"), **fields)


# ----------------------------------------------------------------------------- split_columns
@pytest.mark.parametrize("dataset, scene, condition, part, unseen", [
    ("sintel", "alley_2", "dynamic", "train", False),
    ("sintel", "cave_2", "dynamic", "heldout", False),
    ("sintel", "alley_2", "dynamic__haze_3", "train", True),            # unseen synthetic op
    ("sintel", "market_5", "dynamic__haze_1", "heldout", True),
    ("sintel", "alley_2", "dynamic__low_light_2", "train", False),     # op names with "_" parse
    ("sintel", "alley_2", "dynamic__motion_blur_5", "train", False),
    ("tum", "fr3_walking_xyz", "dynamic", "train", False),
    ("tum", "fr3_walking_rpy", "dynamic", "heldout", False),
    ("tum", "fr3_sitting_xyz", "dynamic__haze_2", "heldout", True),
    ("realx3d", None, "smoke", None, True),                            # unseen real condition
    ("realx3d", None, "lowlight", None, False),
    ("realx3d", None, "lowlight__haze_1", None, True),
    ("realx3d", None, "smoke__jpeg_2", None, True),
    ("sintel", "alley_2", "", "train", False),                          # unknown condition (failed rows)
    ("sintel", "alley_2", "odd__name", "train", False),                 # no severity: not synthetic
])
def test_split_columns(dataset, scene, condition, part, unseen):
    scene = scene or "Akikaze"
    out = split_columns(dataset, scene, condition)
    assert out == {"partition": part or partition(dataset, scene), "unseen_type": unseen}


@pytest.mark.parametrize("dataset, scenes", [
    ("sintel", ["alley_2", "cave_2", "temple_3"]), ("tum", ["fr3_walking_xyz", "fr3_sitting_xyz"]),
    ("realx3d", [f"scene{i}" for i in range(20)])])
@pytest.mark.parametrize("condition", ["dynamic", "lowlight", "smoke", "dynamic__haze_3",
                                       "lowlight__haze_2", "smoke__jpeg_1", "dynamic__defocus_blur_4"])
def test_consistent_with_use_for_tuning(dataset, scenes, condition):
    """A row is usable for tuning exactly when it is train-partition and not an unseen type."""
    from degrade.pipeline import parse_condition
    base, op, _ = parse_condition(condition)
    for s in scenes:
        c = split_columns(dataset, s, condition)
        expected = use_for_tuning(dataset, s, condition=base, synthetic=op)
        assert expected == (c["partition"] == "train" and not c["unseen_type"]), (s, condition, c)


# ----------------------------------------------------------------------------- run_mask_eval
def test_mask_eval_every_row_has_split_columns(tmp_path):
    paths, cfg = write_paths(tmp_path)
    score = np.zeros((2, 4, 6), np.float32)
    names = np.array(["0001", "0002"])
    for cond, scene in (("lowlight", "Akikaze"), ("smoke", "Akikaze"), ("lowlight__haze_2", "Bonsai")):
        save(cfg, "vggt4d", "realx3d", f"{cond}__{scene}__train", dynamic_score=score, frame_names=names,
             scene=scene, condition=cond)
    run_mask_eval.main(["--paths", paths, "--dataset", "realx3d"])
    header, rows = read_csv(tmp_path / "cache" / "results" / "masks_realx3d_vggt4d.csv")
    assert header[-2:] == SPLIT_COLS and header[:-2] == [h for h in header if h not in SPLIT_COLS]
    assert header[:7] == ["dataset", "model", "scene", "condition", "score_key", "dyn_thresh", "epe_thresh"]
    assert len(rows) == 3 * 3                                        # 2 frames + 1 sequence row each
    for r in rows:
        assert r["partition"] == partition("realx3d", r["scene"])
        assert r["unseen_type"] == str(r["condition"] in ("smoke", "lowlight__haze_2"))


def test_mask_eval_sintel_partitions(tmp_path):
    paths, cfg = write_paths(tmp_path)
    for scene in ("alley_2", "cave_2"):
        names = make_sintel_motion(cfg["sintel_root"], scene=scene, n=3)
        save(cfg, "vggt4d", "sintel", scene, dynamic_score=np.zeros((3, 28, 64), np.float32),
             frame_names=np.array(names), scene=scene, condition="dynamic")
    run_mask_eval.main(["--paths", paths, "--dataset", "sintel"])
    _, rows = read_csv(tmp_path / "cache" / "results" / "masks_sintel_vggt4d.csv")
    assert {(r["scene"], r["partition"], r["unseen_type"]) for r in rows} == {
        ("alley_2", "train", "False"), ("cave_2", "heldout", "False")}
    assert len(rows) == 2 * 4


# ----------------------------------------------------------------------------- run_dynamic_eval
def test_dynamic_eval_every_row_has_split_columns(tmp_path):
    """Including rows whose blocks fail and the FAILED row of an unreadable cache."""
    paths, cfg = write_paths(tmp_path)
    save(cfg, "vggt", "tum", "fr3_walking_xyz", scene="fr3_walking_xyz", condition="dynamic")
    save(cfg, "vggt", "tum", "fr3_sitting_xyz__dynamic__haze_3", scene="fr3_sitting_xyz",
         condition="dynamic__haze_3")
    (tmp_path / "cache" / "vggt" / "tum" / "fr3_walking_rpy.npz").write_bytes(b"not a zip")
    run_dynamic_eval.main(["--paths", paths, "--datasets", "tum"])
    header, rows = read_csv(tmp_path / "cache" / "results" / "dynamic_tum_vggt.csv")
    assert set(SPLIT_COLS) <= set(header) and header[0] == "dataset"
    got = {r["scene"]: (r["partition"], r["unseen_type"]) for r in rows}
    assert got == {"fr3_walking_xyz": ("train", "False"), "fr3_walking_rpy": ("heldout", "False")}  # clean only
    assert rows[[r["scene"] for r in rows].index("fr3_walking_rpy")]["status"].startswith("FAILED")
    # the degraded cache is evaluated with --condition (unseen type: haze)
    run_dynamic_eval.main(["--paths", paths, "--datasets", "tum", "--condition", "dynamic__haze_3"])
    _, rows = read_csv(tmp_path / "cache" / "results" / "dynamic__haze_3" / "dynamic_tum_vggt.csv")
    assert {r["scene"]: (r["partition"], r["unseen_type"]) for r in rows} == {"fr3_sitting_xyz": ("heldout", "True")}


def test_dynamic_eval_columns_after_existing_ones(tmp_path):
    paths, cfg = write_paths(tmp_path)
    save(cfg, "vggt", "sintel", "alley_2", scene="alley_2", condition="dynamic")
    run_dynamic_eval.main(["--paths", paths, "--datasets", "sintel"])
    header, rows = read_csv(tmp_path / "cache" / "results" / "dynamic_sintel_vggt.csv")
    assert header[-3:] == ["status", *SPLIT_COLS]                   # appended after the existing columns
    assert rows[0]["partition"] == "train" and rows[0]["unseen_type"] == "False"


# ----------------------------------------------------------------------------- dynamic conditions
@pytest.mark.parametrize("condition, dynamic", [
    ("dynamic", True), ("dynamic__haze_3", True), ("dynamic__low_light_2", True), ("dynamic__odd", True),
    ("lowlight", False), ("lowlight__haze_3", False), ("smoke", False), ("", False),
    ("dynamics", False), ("static_dynamic", False)])
def test_is_dynamic_condition(condition, dynamic):
    assert run_mask_eval.is_dynamic_condition(condition) is dynamic


def test_mask_eval_realx3d_degraded_dynamic_is_not_scored_as_static(tmp_path, capsys):
    """RealX3D's dynamic condition has moving objects and no GT masks: it must fail, not be scored as a
    static scene (all-zero GT), whether clean or degraded (dynamic__haze_3)."""
    paths, cfg = write_paths(tmp_path)
    score = np.zeros((2, 4, 6), np.float32)
    for cond in ("dynamic", "dynamic__haze_3", "lowlight", "lowlight__haze_3"):
        save(cfg, "vggt4d", "realx3d", f"{cond}__Akikaze__train", dynamic_score=score,
             frame_names=np.array(["0001", "0002"]), scene="Akikaze", condition=cond)
    run_mask_eval.main(["--paths", paths, "--dataset", "realx3d"])
    out = capsys.readouterr().out
    assert "FAILED dynamic__Akikaze__train.npz" in out
    assert "FAILED dynamic__haze_3__Akikaze__train.npz" in out and "condition='dynamic__haze_3'" in out
    _, rows = read_csv(tmp_path / "cache" / "results" / "masks_realx3d_vggt4d.csv")
    assert {r["condition"] for r in rows} == {"lowlight", "lowlight__haze_3"}
    assert {r["condition"]: r["unseen_type"] for r in rows} == {"lowlight": "False", "lowlight__haze_3": "True"}
