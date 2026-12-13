import csv
import math

import numpy as np
import yaml

from data.sintel_masks import gt_dynamic_masks
from eval import run_mask_eval
from tests.sintel_motion_fixture import make_sintel_motion

OUT_HW = (224, 518)


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_sintel_end_to_end(tmp_path):
    paths, cfg = write_paths(tmp_path)
    names = make_sintel_motion(cfg["sintel_root"], n=4, static_frames=(1,))
    keep = names                                                    # 4 frames: moving, static, moving, last
    gt, _ = gt_dynamic_masks(cfg["sintel_root"], "alley_2", keep, OUT_HW)
    out = tmp_path / "cache" / "vggt4d" / "sintel"
    out.mkdir(parents=True)
    score = np.where(gt, 0.9, 0.1).astype(np.float32)               # perfect prediction ...
    score[1, :10] = 0.8                                             # ... plus a false alarm on the static frame
    np.savez_compressed(out / "alley_2.npz", dynamic_score=score, frame_names=np.array(keep),
                        scene="alley_2", condition="dynamic", depth=np.zeros((4, *OUT_HW), np.float32))
    np.savez_compressed(out / "no_score.npz", scene="x", condition="dynamic")   # skipped, not fatal

    run_mask_eval.main(["--paths", paths, "--model", "vggt4d", "--dataset", "sintel"])
    rows = read_rows(tmp_path / "cache" / "results" / "masks_sintel_vggt4d.csv")
    frames = [r for r in rows if r["level"] == "frame"]
    seq = [r for r in rows if r["level"] == "sequence"]
    assert len(frames) == 4 and len(seq) == 1 and [r["frame"] for r in frames] == keep

    f0, f1, f2, f3 = frames
    assert float(f0["iou"]) == 1.0 and float(f0["miss_rate"]) == 0.0 and float(f0["fpr"]) == 0.0
    assert math.isnan(float(f1["miss_rate"])) and float(f1["iou"]) == 0.0          # no GT motion
    assert float(f1["fpr"]) == np.float64(10 * 518) / (224 * 518)
    assert all(math.isnan(float(f3[m])) for m in ("iou", "fpr", "miss_rate"))     # last frame: no GT
    s = seq[0]
    assert int(s["n_frames"]) == 4 and int(s["n_frames_miss_rate"]) == 2
    assert float(s["miss_rate"]) == 0.0 and float(s["miss_rate_frame_mean"]) == 0.0
    assert float(s["iou"]) < 1.0 and float(s["dyn_thresh"]) == 0.5


def test_realx3d_static_only_fpr(tmp_path):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "realx3d"
    out.mkdir(parents=True)
    score = np.zeros((2, 4, 6), np.float32)
    score[0, 0] = 1.0                                               # 6 of 48 px flagged
    np.savez_compressed(out / "lowlight__Akikaze__train.npz", dynamic_score=score,
                        frame_names=np.array(["0001", "0002"]), scene="Akikaze", condition="lowlight")
    run_mask_eval.main(["--paths", paths, "--dataset", "realx3d"])
    s = [r for r in read_rows(tmp_path / "cache" / "results" / "masks_realx3d_vggt4d.csv")
         if r["level"] == "sequence"][0]
    assert float(s["fpr"]) == 6 / 48 and math.isnan(float(s["miss_rate"])) and int(s["n_frames_miss_rate"]) == 0


def test_csv_name_only_suffixes_non_defaults():
    p = run_mask_eval.build_parser()
    name = lambda *a, binary=False: run_mask_eval.csv_name(p.parse_args(["--paths", "x", *a]), binary)
    assert name() == "masks_sintel_vggt4d.csv"                                    # unchanged default
    assert name("--dyn_thresh", "0.3") == "masks_sintel_vggt4d__t0.3.csv"
    assert name("--model", "easi3r", "--score_key", "dynamic_score_unnorm", "--dyn_thresh", "0.05") \
        == "masks_sintel_easi3r__dynamic_score_unnorm__t0.05.csv"
    assert name("--score_key", "m", "--dyn_thresh", "0.3", binary=True) == "masks_sintel_vggt4d__m.csv"


def test_score_key_bool_mask_and_missing_key(tmp_path, capsys):
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "easi3r" / "realx3d"
    out.mkdir(parents=True)
    mask = np.zeros((2, 4, 6), bool)
    mask[1, :2] = True                                              # 12 of 48 px
    np.savez_compressed(out / "lowlight__Akikaze__train.npz", dynamic_score=np.zeros((2, 4, 6), np.float32),
                        my_mask=mask, frame_names=np.array(["0001", "0002"]), scene="Akikaze", condition="lowlight")
    for t in ("0.5", "2.0"):                                        # a bool mask ignores the threshold
        run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--dataset", "realx3d",
                            "--score_key", "my_mask", "--dyn_thresh", t])
        rows = read_rows(tmp_path / "cache" / "results" / "masks_realx3d_easi3r__my_mask.csv")
        s = [r for r in rows if r["level"] == "sequence"][0]
        assert float(s["fpr"]) == 12 / 48 and s["score_key"] == "my_mask" and math.isnan(float(s["dyn_thresh"]))
    run_mask_eval.main(["--paths", paths, "--model", "easi3r", "--dataset", "realx3d", "--score_key", "nope"])
    assert "FAILED lowlight__Akikaze__train.npz: 'no nope in cache'" in capsys.readouterr().out
    assert not (tmp_path / "cache" / "results" / "masks_realx3d_easi3r.csv").exists()   # default name untouched


def test_score_key_uint8_mask_like_vggt4d(tmp_path, capsys):
    """VGGT4D stores dyn_mask_stage1 / dyn_mask_refined as uint8 0/1: scored as masks, not thresholded."""
    paths, cfg = write_paths(tmp_path)
    out = tmp_path / "cache" / "vggt4d" / "realx3d"
    out.mkdir(parents=True)
    m = np.zeros((2, 4, 6), np.uint8)
    m[0, 0] = 1                                                     # 6 of 48 px
    np.savez_compressed(out / "lowlight__Akikaze__train.npz", dynamic_score=np.zeros((2, 4, 6), np.float16),
                        dyn_mask_refined=m, bad=m * 3, frame_names=np.array(["0001", "0002"]),
                        scene="Akikaze", condition="lowlight")
    run_mask_eval.main(["--paths", paths, "--dataset", "realx3d", "--score_key", "dyn_mask_refined",
                        "--dyn_thresh", "1.5"])                     # a threshold > 1 would flag nothing
    s = [r for r in read_rows(tmp_path / "cache" / "results" / "masks_realx3d_vggt4d__dyn_mask_refined.csv")
         if r["level"] == "sequence"][0]
    assert float(s["fpr"]) == 6 / 48 and math.isnan(float(s["dyn_thresh"]))
    run_mask_eval.main(["--paths", paths, "--dataset", "realx3d", "--score_key", "bad"])
    assert "not a 0/1 mask" in capsys.readouterr().out
