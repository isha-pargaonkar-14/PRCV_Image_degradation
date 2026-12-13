"""
Fake world for the adaptive-threshold tests: VGGT4D (Isha's v2 format) and Easi3R (v3) caches of synthetic Sintel
scenes (tests/sintel_motion_fixture.py), lite degraded copies (run/lite_cache.py) whose motion scores SHRINK with
the degradation (the Week 3 calibration failure), and Isha's degradation score files (degscore/: a fitted
one-cue model in results/degscore_model.json + <cache_root>/degscore/sintel/<sequence>.npz) whose P(degraded) is
known per condition.

    clean scores   token score = 0.1 + 0.8 * GT-dynamic fraction of the token + noise (attention is informative)
    degraded       token score * SHRINK[condition] (moving pixels drop below the clean threshold); on the static
                   scene the degraded copy keeps its clean scores, so a threshold that drops too far flags it
                   (this is what bounds k through the static-FPR constraint)
    degradation d  DEG[condition] everywhere (+-0.02), clean 0.02

Usage:
    from tests.adaptive_fixture import build_world, BLUR3, JPEG1, HAZE3
    paths, cfg = build_world(tmp_path, models=("vggt4d", "easi3r"))
"""
import os

import numpy as np

from data.degraded import sequence_name
from tests.fusion_fixture import lite_copy
from tests.mask_cache_fixture import HW, easi3r_cache, sintel_scene, to_tokens, vggt4d_cache, write_paths

BLUR3, JPEG1, HAZE3 = "dynamic__motion_blur_3", "dynamic__jpeg_1", "dynamic__haze_3"
CONDITIONS = (JPEG1, BLUR3, HAZE3)
SHRINK = {JPEG1: 0.8, BLUR3: 0.45, HAZE3: 0.45}
STRONG_SHRINK = {JPEG1: 0.6, BLUR3: 0.15, HAZE3: 0.15}   # easi3r_global: its t0 sits near the noise floor
DEG = {"dynamic": 0.02, JPEG1: 0.25, BLUR3: 0.75, HAZE3: 0.75}
# configs/splits.yaml: alley_2 / bamboo_1 / sleeping_1 train (sleeping_1: no motion), cave_2 / market_2 heldout
SCENES = {"alley_2": False, "bamboo_1": False, "sleeping_1": True, "cave_2": False, "market_2": False}
N_FRAMES = 5


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def write_degscore_model(cache_root):
    """Isha's model file with one logreg variant 'full' on cue 'blur': d = sigmoid(cue_blur)."""
    from degscore.scorer import DegradationScorer, save_model
    sc = DegradationScorer.from_dict({"combine": "logreg", "cues": ["blur"], "mean": [0.0], "std": [1.0],
                                      "w": [1.0], "b": 0.0})
    save_model(cache_root, {"full": sc}, 15, {"test": True})


def write_cues(cache_root, name, names, d, rng):
    from degscore.data import CUES_VERSION, cue_path
    p = cue_path(cache_root, "sintel", name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    x = np.clip(d + rng.uniform(-0.02, 0.02, (len(names), *HW)), 0.001, 0.999)
    np.savez_compressed(p, cue_blur=logit(x).astype(np.float16), window=15, cues_version=CUES_VERSION,
                        frame_names=np.array(names), source_cache=name)


def scene_tokens(gt, rng):
    tok = to_tokens(gt)
    return np.clip(0.1 + 0.8 * tok + 0.05 * rng.random(tok.shape), 0, 1).astype(np.float32)


def write_model_cache(model, path, names, scene, tok, condition="dynamic"):
    if model == "vggt4d":
        vggt4d_cache(path, names, scene, tok, condition=condition)
    else:
        up = np.repeat(np.repeat(tok, HW[0] // tok.shape[1], 1), HW[1] // tok.shape[2], 2)
        easi3r_cache(path, names, scene, up, condition=condition)


def build_world(tmp_path, models=("vggt4d",), conditions=CONDITIONS, scenes=None, seed=0, cues=True, shrink=None):
    shrink = shrink or SHRINK
    paths, cfg = write_paths(tmp_path)
    root = cfg["cache_root"]
    rng = np.random.default_rng(seed)
    if cues:
        write_degscore_model(root)
    for scene, static in (scenes or SCENES).items():
        names, gt, _ = sintel_scene(cfg, scene, n=N_FRAMES, static=static)
        tok = scene_tokens(gt, rng)
        if cues:
            write_cues(root, scene, names, DEG["dynamic"], rng)
        for cond in conditions:
            dtok = tok if static else tok * shrink[cond]
            if cues:
                write_cues(root, sequence_name(scene, cond), names, DEG[cond], rng)
            for m in models:
                tmp = tmp_path / "full" / m / f"{scene}__{cond}.npz"
                write_model_cache(m, tmp, names, scene, dtok.astype(np.float32), condition=cond)
                dst = tmp_path / "cache" / m / "sintel" / f"{sequence_name(scene, cond)}.npz"
                dst.parent.mkdir(parents=True, exist_ok=True)
                lite_copy(tmp, dst, m, cond)
        for m in models:
            write_model_cache(m, tmp_path / "cache" / m / "sintel" / f"{scene}.npz", names, scene, tok)
    return paths, cfg
