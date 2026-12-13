"""
Fake Easi3R (cache v3) and VGGT4D (Isha's v2 format, run/cache_vggt4d.py) caches for the mask-metric
and threshold-tuning tests, on synthetic Sintel scenes (tests/sintel_motion_fixture.py).

Usage:
    from tests.mask_cache_fixture import write_paths, sintel_scene, easi3r_cache, vggt4d_cache
"""
import numpy as np
import yaml

from data.sintel_masks import gt_dynamic_masks
from run.easi3r_model import TERMS
from tests.sintel_motion_fixture import make_sintel_motion

HW = (28, 64)                       # = the fixture's native size, so GT is not resampled
TOK = (14, 32)                      # VGGT4D token grid for the fake v2 caches (2x upsampling to HW)
VGGT4D_TERMS = ("mean1", "var1", "mean2", "mean3", "var3")


def write_paths(tmp_path):
    cfg = {"sintel_root": str(tmp_path / "sintel"), "cache_root": str(tmp_path / "cache")}
    p = tmp_path / "paths_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


def sintel_scene(cfg, scene, n=5, static=False):
    """Synthetic Sintel scene -> (frame names, gt (S,H,W), valid (S,H,W)) at HW."""
    names = make_sintel_motion(cfg["sintel_root"], scene=scene, n=n,
                               static_frames=tuple(range(n)) if static else ())
    gt, valid = gt_dynamic_masks(cfg["sintel_root"], scene, names, HW)
    return names, gt, valid


def meta(names, scene, condition="dynamic", dataset="sintel"):
    return dict(frame_names=np.array(names), frame_indices=np.arange(len(names)), scene=scene,
                condition=condition, dataset=dataset, split="training")


def easi3r_terms_for(score01, scale=1e-3):
    """Raw Easi3R terms whose product (1-a) b c (1-d) increases with score01 (S,H,W in [0,1]).
    a, d constant; b = c = scale * (1 + score01): attention-sized numbers, like the real ones."""
    s = np.asarray(score01, np.float32)
    return {"cross_att_k_i_mean": np.full_like(s, 0.5 * scale), "cross_att_k_i_var": scale * (1 + s),
            "cross_att_k_j_mean": scale * (1 + s), "cross_att_k_j_var": np.full_like(s, 0.5 * scale)}


def easi3r_cache(path, names, scene, score01, condition="dynamic", dataset="sintel", terms=None):
    """Fields as run/cache_easi3r.py (CACHE_VERSION 3) writes them. dynamic_score = score01, and the
    four easi3r_term_* fields (float16) from easi3r_terms_for(score01) unless `terms` is given."""
    terms = terms if terms is not None else easi3r_terms_for(score01)
    s = np.asarray(score01, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, dynamic_score=s, dynamic_score_raw=s, dynamic_score_unnorm=s * 0.1,
        **{f"easi3r_term_{t}": np.asarray(terms[t]).astype(np.float16) for t in TERMS},
        score_fields=np.array(["dynamic_score"]), score_normalization=np.array(["per_frame_minmax"]),
        dynamic_mask_easi3r=s > 0.5, easi3r_threshold=np.float32(0.5), sam2_refine=False,
        ref_model="vggt", cache_version=3, **meta(names, scene, condition, dataset))


def vggt4d_terms_for(score_tok):
    """Raw VGGT4D terms (S,h_tok,w_tok) whose product (1-m1)(1-v1) m2 (1-m3) v3 increases with
    score_tok in [0,1]. Values like attention dot products: not in [0,1] (mean2 up to 3)."""
    s = np.asarray(score_tok, np.float32)
    return {"mean1": np.full_like(s, -0.5), "var1": np.full_like(s, 0.2), "mean2": 1 + 2 * s,
            "mean3": np.full_like(s, 0.1), "var3": 0.5 + s}


def vggt4d_cache(path, names, scene, score_tok, condition="dynamic", hw=HW, dataset="sintel", terms=None):
    """Fields as run/cache_vggt4d.py (CACHE_VERSION 2) writes them; score_tok (S,h_tok,w_tok) in [0,1]."""
    S = len(names)
    t = terms if terms is not None else vggt4d_terms_for(score_tok)
    H, W = hw
    h_tok, w_tok = np.asarray(score_tok).shape[1:]
    rng = np.random.default_rng(0)
    up = np.repeat(np.repeat(np.asarray(score_tok, np.float32), H // h_tok, 1), W // w_tok, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, dynamic_score=up.astype(np.float16), dyn_score_token=np.asarray(score_tok, np.float16),
        dyn_threshold=np.float32(0.5), dyn_mask_stage1=(up > 0.5).astype(np.uint8),
        dyn_mask_refined=(up > 0.5).astype(np.uint8),
        **{f"layer_{p}_{s}": rng.random((S, 24, h_tok, w_tok)).astype(np.float16)
           for p in ("qq", "kk", "qk") for s in ("mean", "std")},
        **{f"term_{n}": np.asarray(t[n], np.float32) for n in VGGT4D_TERMS},
        extrinsic=np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
        extrinsic_stage1=np.tile(np.eye(4)[:3], (S, 1, 1)).astype(np.float32),
        cam2world=np.tile(np.eye(4), (S, 1, 1)).astype(np.float32),
        intrinsic=np.tile(np.eye(3), (S, 1, 1)).astype(np.float32),
        depth=np.ones((S, H, W), np.float32), depth_conf=np.ones((S, H, W), np.float32),
        world_points=np.zeros((S, H, W, 3), np.float16), world_points_conf=np.ones((S, H, W), np.float32),
        images=np.zeros((S, 3, H, W), np.uint8), gt_c2w=np.tile(np.eye(4), (S, 1, 1)), gt_K=np.eye(3),
        gt_wh=np.array([W, H]), runtime_s=1.0, cache_version=2, **meta(names, scene, condition, dataset))


def to_tokens(gt, tok=TOK):
    """(S,H,W) bool -> (S,h_tok,w_tok) float fraction of dynamic pixels per token."""
    S, H, W = gt.shape
    return gt.reshape(S, tok[0], H // tok[0], tok[1], W // tok[1]).mean((2, 4)).astype(np.float32)
