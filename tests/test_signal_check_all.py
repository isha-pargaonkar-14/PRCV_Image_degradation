import csv
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from signal_check_all import compare  # noqa: E402

S, L, H, W = 4, 3, 5, 6


def _cache(rng, shift=0.0, layers=True):
    d = {"dynamic_score": np.clip(rng.random((S, H, W)) * 0.5 + shift, 0, 1).astype(np.float16),
         "dyn_mask_stage1": (rng.random((S, H, W)) < 0.1 + shift).astype(np.uint8),
         "dyn_mask_refined": (rng.random((S, H, W)) < 0.05 + shift).astype(np.uint8)}
    if layers:
        base = rng.normal(size=(S, L, 2, 3)).astype(np.float32)
        base[:, 1] += 10 * shift                               # only layer 1 responds
        d["layer_qq_mean"] = base.astype(np.float16)
        d["term_mean1"] = rng.normal(size=(S, 2, 3)).astype(np.float32)
    return d


def test_compare_detects_shift_and_layer():
    rng = np.random.default_rng(0)
    row = compare(_cache(rng), _cache(rng, shift=0.3))
    assert row["score_mean_deg"] > row["score_mean_clean"]
    assert row["frac_above_clean_p90"] > 0.5
    assert abs(row["d_qq_mean_L1"]) > 2 > abs(row["d_qq_mean_L0"])
    assert "d_term_mean1" in row


def test_compare_without_layer_stats():
    rng = np.random.default_rng(1)
    row = compare(_cache(rng, layers=False), _cache(rng, layers=False))
    assert not any(k.startswith("d_") for k in row)


def test_main_writes_csvs(tmp_path):
    rng = np.random.default_rng(2)
    cache = tmp_path / "cache" / "vggt4d" / "realx3d"
    cache.mkdir(parents=True)
    for cond in ("lowlight", "dynamic"):
        np.savez(cache / f"{cond}__SceneA__val.npz", **_cache(rng))
        np.savez(cache / f"{cond}__SceneA__train.npz", **_cache(rng, 0.2))
    np.savez(cache / "smoke__SceneB__train.npz", **_cache(rng))      # no clean pair -> skipped
    paths = tmp_path / "paths.yaml"
    paths.write_text(f"cache_root: {(tmp_path / 'cache').as_posix()}\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "signal_check_all.py"),
                        "--paths", str(paths), "--include_heldout"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    with open(tmp_path / "cache" / "analysis" / "signal_check_by_condition.csv") as fh:
        rows = {row["condition"]: row for row in csv.DictReader(fh)}
    assert set(rows) == {"lowlight", "dynamic"}
    assert rows["dynamic"]["static"] == "False"
