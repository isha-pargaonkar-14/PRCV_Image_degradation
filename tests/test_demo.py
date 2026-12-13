"""
scripts/demo.py on tiny fake versions of the two demo archives (tests/demo_fixture.py): it runs end to end
without torch, writes the expected files, never modifies the downloads, matches eval.run_mask_eval's numbers on
Part A and the hand-computed false-positive rates on Part B.
"""
import csv
import glob
import hashlib
import os
import subprocess
import sys

import pytest

from tests.demo_fixture import A_SCENE, B_CLEAN, B_SMOKE, build_demo_data, expected

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A_FILES = ("part_a_sintel.md", "part_a_metrics.csv", "part_a_clean.png", "part_a_motion_blur_3.png")
B_FILES = ("part_b_hinoki.md", "part_b_fpr.csv", "part_b_hinoki.png", "part_b_rerun_vs_da.png")
KEYS = ("vggt4d_global", "geometric", "fused_rule_mean", "fused_lr_deg")

# the demo in a fresh interpreter where importing torch (or opencv) fails
NO_TORCH = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "torchvision", "cv2"):
            raise ImportError("blocked by the test: " + name)
sys.meta_path.insert(0, Block())
from scripts import demo
demo.main(sys.argv[1:])
print("IMPORTED:", sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "cv2")))
"""


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def tree_digest(d):
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, d).encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("demo")
    data, world_paths = build_demo_data(tmp)
    before = tree_digest(data)
    out = tmp / "demo_out"
    r = subprocess.run([sys.executable, "-c", NO_TORCH, "--data", str(data), "--out", str(out)], cwd=REPO,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return {"data": data, "out": out, "stdout": r.stdout, "before": before, "world": world_paths, "tmp": tmp}


def test_runs_without_torch_and_writes_every_output(demo_run):
    assert "IMPORTED: []" in demo_run["stdout"]
    for f in A_FILES + B_FILES:
        p = demo_run["out"] / f
        assert p.exists() and p.stat().st_size > 0, f
    assert open(demo_run["out"] / "part_a_clean.png", "rb").read(4) == b"\x89PNG"


def test_downloads_are_never_modified(demo_run):
    data, out = demo_run["data"], demo_run["out"]
    assert tree_digest(data) == demo_run["before"]
    assert not (data / "demo_assets" / "cache" / "results").exists()
    rt = out / "_cache_root"
    assert (rt / "results" / "thresholds.json").is_file() and not os.path.islink(rt / "results")
    for sub in ("vggt4d", "degscore", "gt_masks"):
        assert (rt / sub / "sintel").is_dir()
        assert os.path.realpath(rt / sub) == os.path.realpath(data / "demo_assets" / "cache" / sub)


def test_part_a_rows_and_adaptive_effect(demo_run):
    rows = read_rows(demo_run["out"] / "part_a_metrics.csv")
    assert {(r["score_key"], r["condition"]) for r in rows} == {(k, c) for k in KEYS for c in ("clean", "motion_blur_3")}
    modes = {(r["score_key"], r["threshold_mode"]) for r in rows}
    for k in ("vggt4d_global", "fused_rule_mean"):
        assert (k, "adaptive") in modes
    for k in ("geometric", "fused_lr_deg"):                       # no shipped fit: reported, not invented
        assert (k, "adaptive (no fit)") in modes and (k, "adaptive") not in modes
    get = {(r["score_key"], r["condition"], r["threshold_mode"]): r for r in rows}
    fixed, adapt = get[("vggt4d_global", "motion_blur_3", "fixed")], get[("vggt4d_global", "motion_blur_3", "adaptive")]
    assert float(adapt["miss_rate"]) < float(fixed["miss_rate"])  # the fixture's scores shrink under blur
    assert float(adapt["threshold_mean"]) < float(fixed["threshold_mean"])
    clean = get[("vggt4d_global", "clean", "fixed")]
    assert float(fixed["mean_score_moving"]) < float(clean["mean_score_moving"])
    md = (demo_run["out"] / "part_a_sintel.md").read_text(encoding="utf-8")
    assert "**heldout** partition" in md and "| fused_lr_deg | motion blur 3 | fixed |" in md
    assert "No usable adaptive fit for: `geometric`, `fused_lr_deg`" in md and "- `fused_lr_deg`: no adaptive" in md


def test_part_a_matches_run_mask_eval(demo_run):
    """The demo's fixed and adaptive numbers equal eval.run_mask_eval's on the same caches and fits."""
    from eval import run_mask_eval as rme
    paths = demo_run["world"]
    root = os.path.join(os.path.dirname(paths), "cache")
    rme.main(["--paths", paths, "--model", "vggt4d", "--score_key", "vggt4d_global", "--condition",
              "dynamic__motion_blur_3", "--adaptive_threshold"])
    rme.main(["--paths", paths, "--model", "vggt4d", "--score_key", "fused_lr_deg", "--condition",
              "dynamic__motion_blur_3"])
    demo = {(r["score_key"], r["threshold_mode"]): r for r in read_rows(demo_run["out"] / "part_a_metrics.csv")
            if r["condition"] == "motion_blur_3"}
    for key, mode, pattern in (("vggt4d_global", "adaptive", "masks_sintel_vggt4d__vggt4d_global__t*__adaptive.csv"),
                               ("fused_lr_deg", "fixed", "masks_sintel_vggt4d__fused_lr_deg__t*.csv")):
        (csv_path,) = glob.glob(os.path.join(root, "results", "dynamic__motion_blur_3", pattern))
        (seq,) = [r for r in read_rows(csv_path) if r["level"] == "sequence" and r["scene"] == A_SCENE]
        d = demo[(key, mode)]
        for col in ("iou", "miss_rate", "fpr", "ap", "auroc", "tp", "fp", "fn"):
            assert float(d[col]) == pytest.approx(float(seq[col]), abs=1e-9), (key, col)


def test_part_b_false_positive_rates(demo_run):
    rows = read_rows(demo_run["out"] / "part_b_fpr.csv")
    exp = expected()
    assert len(rows) == 4
    for r in rows:
        before, after = exp[(r["sequence"], r["mask"])]
        assert float(r["fpr_before"]) == pytest.approx(before, abs=1e-9)
        assert float(r["fpr_after"]) == pytest.approx(after, abs=1e-9)
        assert float(r["tau"]) == 0.5
    src = {r["sequence"]: r["cues"] for r in rows}
    assert src == {B_SMOKE: "cue file", B_CLEAN: "computed from RGB"}   # missing cue file -> computed on the CPU
    smoke = {r["mask"]: r for r in rows if r["sequence"] == B_SMOKE}
    assert float(smoke["VGGT4D"]["fpr_after"]) < float(smoke["VGGT4D"]["fpr_before"])
    assert float(smoke["Easi3R"]["fpr_after"]) == 0.0


def test_part_b_summary(demo_run):
    md = (demo_run["out"] / "part_b_hinoki.md").read_text(encoding="utf-8")
    assert "**unseen degradation type**" in md and "**best case**" in md and "**heldout** partition" in md
    assert "reported 9.2 % -> 0.06 %" in md and "DIFFERS" in md       # fake data: the check says so
    assert "agrees with `vggt4d_da`'s mask_used on 100.00 %" in md
    assert "Koharu" not in md and "9.0000" not in md                    # Hinoki rows only
    assert "Geometry barely changes" in md and "| smoke / train | ATE | 0.1000 | 0.1010 | +0.0010 |" in md
    assert "[DIFFERS] VGGT4D" in demo_run["stdout"]


def test_rerun_into_the_same_out_keeps_the_downloads(demo_run):
    from scripts import demo
    demo.main(["--data", str(demo_run["data"]), "--out", str(demo_run["out"]), "--parts", "A", "--frames", "2"])
    assert tree_digest(demo_run["data"]) == demo_run["before"]
    assert (demo_run["data"] / "demo_assets" / "cache" / "vggt4d" / "sintel" / f"{A_SCENE}.npz").exists()


def test_results_inside_cache_is_used_as_is(tmp_path):
    from scripts.demo import part_a_cache_root
    (tmp_path / "a" / "cache" / "results").mkdir(parents=True)
    root, how = part_a_cache_root(str(tmp_path / "a"), str(tmp_path / "out"))
    assert root == str((tmp_path / "a" / "cache").resolve()) or os.path.samefile(root, tmp_path / "a" / "cache")
    assert not (tmp_path / "out").exists()


def test_missing_archive_names_the_download(tmp_path):
    from scripts import demo
    with pytest.raises(SystemExit, match="sharepoint.com"):
        demo.main(["--data", str(tmp_path), "--out", str(tmp_path / "o"), "--parts", "B"])


def _scores(iou, ap):
    keys = ("vggt4d_global", "geometric", "fused_rule_mean", "fused_lr_deg")
    return dict(zip(keys, ap)), dict(zip(keys, iou))


TEMPLE_2 = ((0.005, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493))   # real clean temple_2 IoU, AP
TEMPLE_2_FPR = (0.019, 0.156, 0.027, 0.012)


def test_scene_fusion_claim_holds_on_the_real_temple_2_numbers():
    from scripts.demo import scene_fusion_claim
    aps, ious = _scores(*TEMPLE_2)
    fprs = dict(zip(aps, TEMPLE_2_FPR))
    text, evidence, ok = scene_fusion_claim(aps, ious, fprs)
    assert ok
    assert "geometry ranks motion best (highest AP)" in text and "the fusion gives the best mask (highest IoU)" in text
    assert "IoU 0.449 fusion, 0.370 geometric, 0.311 attention" in text
    assert "Best fused mask: fused_rule_mean" in evidence and "geometric 0.237 / 0.810 / 15.6 %" in evidence


@pytest.mark.parametrize("iou, ap, fpr", [
    ((0.005, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), (0.019, 0.020, 0.027, 0.012)),  # geometry's FPR below the best fusion's
    ((0.005, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), (0.019, 0.027, 0.027, 0.012)),  # equal FPR: not above
    ((0.005, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), (0.019, float("nan"), 0.027, 0.012)),  # undefined FPR
    ((0.005, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.900), TEMPLE_2_FPR),   # a fusion has the highest AP
    ((0.005, 0.400, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), TEMPLE_2_FPR),   # geometry has the highest IoU
    ((0.400, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), TEMPLE_2_FPR),   # attention has the highest IoU
    ((0.300, 0.237, 0.349, 0.315), (0.061, 0.810, 0.384, 0.493), TEMPLE_2_FPR),   # geometry below attention in IoU
    ((0.005, 0.237, 0.349, 0.315), (0.500, 0.810, 0.384, 0.493), TEMPLE_2_FPR),   # best fused below attention in AP
    ((0.005, 0.237, 0.349, float("nan")), (0.061, 0.810, 0.384, 0.493), TEMPLE_2_FPR),   # undefined metric
])
def test_scene_fusion_claim_fails_otherwise(iou, ap, fpr):
    from scripts.demo import scene_fusion_claim
    aps, ious = _scores(iou, ap)
    assert scene_fusion_claim(*_scores(*TEMPLE_2), dict(zip(aps, TEMPLE_2_FPR)))[2]     # the base case passes
    assert not scene_fusion_claim(aps, ious, dict(zip(aps, fpr)))[2]
