"""
Fake VGGT4D (Isha's v2 format), VGGT and Easi3R caches for the fusion tests, on synthetic Sintel scenes
(tests/sintel_motion_fixture.py) in two regimes where the cues are right on DIFFERENT scenes:
    translate  camera moves TX per frame: the predicted depth is exact on the background and the moving square
               is predicted closer (depth 2 / 3, alternating), so the geometric score finds it; the attention
               terms are noise.
    still      camera does not move (tx 0): the predicted depth is noise everywhere (no parallax to check it
               against), so the geometric score is uninformative; the attention terms follow the GT square.
Predicted poses = the GT ones (w2c, OpenCV), intrinsics at the cache resolution (= native, HW).

Usage:
    from tests.fusion_fixture import build_caches, TRAIN_SCENES, HELDOUT_SCENES
    paths, cfg, gts = build_caches(tmp_path, models=("vggt4d",))
"""
import numpy as np

from data.degraded import sequence_name
from run.lite_cache import lite_fields
from tests.mask_cache_fixture import HW, easi3r_cache, meta, sintel_scene, to_tokens, vggt4d_cache, write_paths
from tests.sintel_motion_fixture import COLS, DEPTH, F, ROWS, TX

# configs/splits.yaml: alley_* / ambush_* / bamboo_* / bandage_* train; cave_2 / market_2 heldout
TRAIN_SCENES = {"alley_2": "translate", "ambush_2": "translate", "bamboo_1": "still", "bandage_1": "still"}
HELDOUT_SCENES = {"cave_2": "translate", "market_2": "still"}
N_FRAMES = 6
JPEG3 = "dynamic__jpeg_3"


def geometry(regime, n, seed):
    """Predicted depth (S,H,W), w2c (S,3,4), K (S,3,3), depth_conf (S,H,W) for a regime."""
    H, W = HW
    rng = np.random.default_rng(seed)
    tx = TX if regime == "translate" else 0.0
    w2c = np.stack([np.hstack([np.eye(3), [[-tx * i], [0], [0]]]) for i in range(n)]).astype(np.float32)
    K = np.tile(np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], np.float32), (n, 1, 1))
    if regime == "translate":
        depth = np.full((n, H, W), DEPTH, np.float32)
        for i in range(n):
            depth[i, ROWS, COLS] = 2.0 if i % 2 == 0 else 3.0
    else:
        depth = (DEPTH * (1 + 0.6 * rng.uniform(-1, 1, (n, H, W)))).astype(np.float32)
    conf = rng.uniform(1.0, 3.0, (n, H, W)).astype(np.float32)
    return depth, w2c, K, conf


def attention_tokens(regime, gt, seed):
    rng = np.random.default_rng(seed + 100)
    tok = to_tokens(gt)
    if regime == "still":
        return np.clip(tok + 0.05 * rng.random(tok.shape), 0, 1).astype(np.float32)
    return rng.random(tok.shape).astype(np.float32)


def patch(path, **fields):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d.update(fields)
    np.savez_compressed(path, **d)


def vggt_cache(path, names, scene, depth, w2c, K, conf, condition="dynamic"):
    path.parent.mkdir(parents=True, exist_ok=True)
    S, H, W = depth.shape
    np.savez_compressed(path, depth=depth, extrinsic=w2c, intrinsic=K, depth_conf=conf,
                        images=np.zeros((S, 3, H, W), np.uint8), gt_c2w=np.tile(np.eye(4), (S, 1, 1)),
                        gt_K=np.eye(3), gt_wh=np.array([W, H]), runtime_s=1.0, cache_version=1,
                        **meta(names, scene, condition))


def lite_copy(src, dst, model, condition):
    """Lite degraded copy (run/lite_cache.py), as the degraded cache scripts write them."""
    keep = ("frame_names", "frame_indices", "scene", "dataset", "split", "gt_c2w", "gt_K", "gt_wh", "runtime_s",
            "cache_version", "ref_model")
    with np.load(src) as z:
        full = {k: z[k] for k in z.files}
    m = {k: full.pop(k) for k in keep if k in full}
    full.pop("condition")
    np.savez_compressed(dst, **lite_fields(model, full), **m, condition=condition)


def build_caches(tmp_path, models=("vggt4d",), scenes=None, degraded=(), seed=0):
    """Fake caches of `models` (vggt4d, vggt, easi3r: easi3r's reference VGGT caches only if "vggt" is in
    models) for every scene, plus lite copies for the `degraded` conditions. -> (paths, cfg, {scene: gt})."""
    paths, cfg = write_paths(tmp_path)
    scenes = scenes or {**TRAIN_SCENES, **HELDOUT_SCENES}
    root = tmp_path / "cache"
    gts = {}
    for k, (scene, regime) in enumerate(scenes.items()):
        names, gt, _ = sintel_scene(cfg, scene, n=N_FRAMES)
        if regime == "still":                         # regenerate the scene with a static camera (same GT square)
            from tests.sintel_motion_fixture import make_sintel_motion
            from data.sintel_masks import gt_dynamic_masks
            names = make_sintel_motion(cfg["sintel_root"], scene=scene, n=N_FRAMES, tx=0.0)
            gt, _ = gt_dynamic_masks(cfg["sintel_root"], scene, names, HW)
        gts[scene] = gt
        depth, w2c, K, conf = geometry(regime, len(names), seed + k)
        tok = attention_tokens(regime, gt, seed + k)
        for m in models:
            p = root / m / "sintel" / f"{scene}.npz"
            if m == "vggt4d":
                vggt4d_cache(p, names, scene, tok)
                patch(p, depth=depth, extrinsic=w2c, extrinsic_stage1=w2c, intrinsic=K, depth_conf=conf)
            elif m == "vggt":
                vggt_cache(p, names, scene, depth, w2c, K, conf)
            elif m == "easi3r":
                up = np.repeat(np.repeat(tok, HW[0] // tok.shape[1], 1), HW[1] // tok.shape[2], 2)
                easi3r_cache(p, names, scene, up)
            for cond in degraded:
                lite_copy(p, root / m / "sintel" / f"{sequence_name(scene, cond)}.npz", m, cond)
    return paths, cfg, gts
