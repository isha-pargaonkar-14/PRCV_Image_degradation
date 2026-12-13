"""
Thin wrapper around Easi3R's training-free dynamic-mask extraction (external repo at ../Easi3R, not vendored).
Everything that touches torch / Easi3R lives here, so run/cache_easi3r.py and the tests can swap in a fake.

Usage:
    from run import easi3r_model as e3
    model = e3.load_model(repo, weights, device="cuda")
    out = e3.run_easi3r(model, image_paths, repo)       # dict, see run_easi3r
    commit = e3.repo_commit(repo)

What run_easi3r does (mirrors Easi3R's dust3r/pose_eval.py with --use_atten_mask --n_iter 0):
    pass 1: load_images(size=512, crop) -> make_pairs(swinstride-5-noncyclic, symmetrized) -> DUSt3R
            inference -> PointCloudOptimizer(use_atten_mask) aggregates the cross-attention maps into a
            per-frame dynamic map, clusters it with KMeans on encoder features, and thresholds it with
            adaptive multi-Otsu -> masks
    pass 2: the same, with pass-1 masks fed back as `atten_mask` (attention re-weighting) -> final maps
    No global alignment is run (masks only), no optical flow (flow_loss_weight=0, so no RAFT), and
    SAM2 refinement is off unless sam2_refine=True.
"""
import contextlib
import math
import os
import subprocess
import sys
import warnings

import numpy as np

EASI3R_SIZE = 512                               # load_images(size=512): long side -> 512, crop to /16
SCENE_GRAPH = "swinstride-5-noncyclic"          # Easi3R default (dust3r/training.py --scene_graph_type)
# Easi3R's four attention terms (base_opt.py names; the "_var" ones are standard deviations across pairs).
# dynamic map = (1 - k_i_mean) * k_i_var * k_j_mean * (1 - k_j_var), each term min-max scaled first
TERMS = ("cross_att_k_i_mean", "cross_att_k_i_var", "cross_att_k_j_mean", "cross_att_k_j_var")
CHECKPOINTS = {                                 # relative to the Easi3R repo (data/download_ckpt.sh)
    "dust3r": "checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth",
    "monst3r": "checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth",
}


def default_repo():
    """../Easi3R next to this repo (same convention as ../vggt)."""
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Easi3R"))


def scene_graph_for(n, scene_graph=SCENE_GRAPH):
    """Clamp the window to ceil((n-1)/2) for short sequences, as pose_eval.py does."""
    kind, win, *rest = scene_graph.split("-")
    win = min(int(win), max(1, math.ceil((n - 1) / 2)))
    return "-".join([kind, str(win), *rest])


def count_pairs(n, scene_graph=SCENE_GRAPH):
    """Number of (ordered) image pairs make_pairs(symmetrize=True) builds for n frames - pure Python
    copy of Easi3R's swin* branch, for --dry_run and the PR's scaling numbers."""
    sg = scene_graph_for(n, scene_graph)
    kind, win = sg.split("-")[:2]
    if not kind.startswith("swin"):
        raise ValueError(f"count_pairs only knows swin* graphs, got {sg}")
    stride = 3 if kind.startswith("swin2stride") else 2 if kind.startswith("swinstride") else 1
    cyclic = not sg.endswith("noncyclic")
    ids = set()
    for i in range(n):
        for j in range(1, stride * int(win) + 1, stride):
            k = (i + j) % n if cyclic else i + j
            if k < n and k != i:
                ids.add((min(i, k), max(i, k)))
    return 2 * len(ids)


def minmax_sequence(x):
    """Easi3R's per-sequence scaling of one term: (x - min) / (max - min) over all frames. Easi3R adds 1e-6 to
    the range of an already [0,1]-scaled map (negligible there); on unscaled attention terms (range ~1e-3)
    the same constant would be a 0.1% bias, so here only a zero range is guarded."""
    x = np.asarray(x, np.float32)
    rng = float(x.max() - x.min())
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


def combine_terms(terms, normalize=minmax_sequence):
    """{TERMS name: (S,H,W) unscaled term} -> (S,H,W) Easi3R dynamic product. With the default
    normalize this reproduces dynamic_score_unnorm (Easi3R averages its 144 layer x head channels after
    one global min-max, which is affine, so scaling the channel mean is the same thing). Pass another
    normalize (e.g. a fixed scale) to try other normalisations without rerunning Easi3R."""
    a, b, c, d = (normalize(np.asarray(terms[t], np.float32)) for t in TERMS)
    return (1 - a) * b * c * (1 - d)


def repo_commit(repo):
    """`git rev-parse HEAD` of the Easi3R checkout (+ "-dirty" if it has local changes), or "unknown"."""
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        warnings.warn(f"could not read the git commit of {repo}; recording 'unknown'", stacklevel=2)
        return "unknown"


@contextlib.contextmanager
def in_repo(repo):
    """Easi3R imports top-level packages (dust3r, croco, third_party, sam2 configs) and uses repo-relative
    paths (SAM2 checkpoint), so put it first on sys.path and cd into it while we call it."""
    repo = os.path.abspath(repo)
    if not os.path.isdir(os.path.join(repo, "dust3r")):
        raise FileNotFoundError(f"{repo} is not an Easi3R checkout (no dust3r/); see README: Easi3R")
    if sys.path[0] != repo:
        sys.path.insert(0, repo)
    old = os.getcwd()
    os.chdir(repo)
    try:
        yield repo
    finally:
        os.chdir(old)


def _check_import_origin(module, repo):
    path = os.path.abspath(module.__file__)
    if not path.startswith(repo + os.sep):
        raise ImportError(f"'{module.__name__}' was imported from {path}, not from {repo} "
                          "(another dust3r on the path?)")


def load_model(repo, weights, device="cuda"):
    weights = os.path.abspath(os.path.join(repo, weights) if not os.path.isabs(weights) else weights)
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Easi3R checkpoint not found: {weights} (see README: Easi3R)")
    with in_repo(repo) as repo:
        import dust3r
        from dust3r.model import AsymmetricCroCo3DStereo
        _check_import_origin(dust3r, repo)
        with checkpoint_safe_globals():
            return AsymmetricCroCo3DStereo.from_pretrained(weights).to(device).eval()


def checkpoint_safe_globals():
    """DUSt3R / MonST3R checkpoints pickle their training args as an argparse.Namespace. torch >= 2.6 loads with
    weights_only=True and refuses that class unless allowlisted, so allow exactly it (and nothing else) while
    loading. Same weights as with older torch; a no-op context on torch without safe_globals."""
    import argparse
    import torch
    safe = getattr(torch.serialization, "safe_globals", None)
    return safe([argparse.Namespace]) if safe is not None else contextlib.nullcontext()


def run_easi3r(model, image_paths, repo, device="cuda", sam2_refine=False, scene_graph=SCENE_GRAPH, seed=0):
    """
    image_paths: S frames, in the order the outputs should come back in.
    Returns (h, w = Easi3R's cropped 512-px resolution, the same for all frames):
        score      (S,h,w) float32 [0,1]  pass-2 cluster-refined dynamic map (what Easi3R thresholds),
                                          bilinearly upsampled from the patch grid exactly as Easi3R does
        score_raw  (S,h,w) float32 [0,1]  pass-2 attention product before KMeans clustering
                                          (score and score_raw are min-max normalised per frame)
        score_unnorm (S,h,w) float32 [0,1] score_raw before that per-frame min-max: the product of
                                          Easi3R's four attention factors, each min-max normalised over
                                          the whole sequence (one scale per sequence, not per frame)
        terms      {TERMS name: (S,h,w) float32}  those four factors before any scaling (channel mean
                                          of Easi3R's raw attention mean / std); combine_terms(terms)
                                          gives score_unnorm back
        mask       (S,h,w) bool           Easi3R's final mask (what save_dynamic_masks writes: the
                                          SAM2 mask if sam2_refine, else the multi-Otsu mask)
        threshold  float                  adaptive multi-Otsu threshold on `score`
        image_hw   (h, w);  scene_graph str;  n_pairs int;  instances: list of paths, same order as input
    """
    import torch
    import torch.nn.functional as F

    paths = [os.path.abspath(p) for p in image_paths]   # we chdir into the repo below
    if len(paths) < 3:
        raise ValueError(f"Easi3R's mask extraction needs >= 3 frames, got {len(paths)}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    with in_repo(repo) as repo, torch.no_grad():
        import dust3r
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
        from dust3r.cloud_opt.base_opt import adaptive_multiotsu_variance
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference
        from dust3r.utils.image import load_images
        _check_import_origin(dust3r, repo)

        imgs = load_images(paths, size=EASI3R_SIZE, verbose=False, crop=True)
        for img in imgs:
            img.pop("dynamic_mask", None)        # load_images picks up Sintel GT labels if present; never use them
        shapes = {tuple(img["img"].shape[-2:]) for img in imgs}
        if len(shapes) != 1:
            raise ValueError(f"frames have different sizes after Easi3R's crop: {shapes}")
        sg = scene_graph_for(len(imgs), scene_graph)
        kw = dict(device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False, shared_focal=True,
                  flow_loss_weight=0.0, use_self_mask=True, use_atten_mask=True, sam2_mask_refine=sam2_refine,
                  num_total_iter=0, batchify=False)

        pairs = make_pairs(imgs, scene_graph=sg, prefilter=None, symmetrize=True)
        n_pairs = len(pairs)
        scene = global_aligner(inference(pairs, model, device, batch_size=1, verbose=False), **kw)
        masks1 = scene.dynamic_masks                                       # pass 1
        del pairs, scene
        torch.cuda.empty_cache()
        for i, img in enumerate(imgs):
            img["atten_mask"] = masks1[i].cpu().unsqueeze(0)
        pairs = make_pairs(imgs, scene_graph=sg, prefilter=None, symmetrize=True)
        out = inference(pairs, model, device, batch_size=1, verbose=False)
        scene = global_aligner(out, **kw)                                  # pass 2
        # the four terms before any scaling: Easi3R's own aggregation (mean / std over a frame's pairs),
        # averaged over its 144 layer x head channels; base_opt.py only keeps min-max-scaled copies
        raw_terms = dict(zip(TERMS, scene.aggregate_attention_maps(out["pred1"], out["pred2"])))
        del out

        H, W = scene.imshape

        def up(a, clamp=True):                                             # (S,h',w') patch grid -> (S,H,W)
            a = F.interpolate(a.detach().float().cpu()[:, None], size=(H, W), mode="bilinear", align_corners=False)
            return (a[:, 0].clamp(0, 1) if clamp else a[:, 0]).numpy().astype(np.float32)

        score, score_raw = up(scene.get_atts()), up(scene.dynamic_map)
        # the same product base_opt.py forms before its per-frame min-max (each factor is min-max
        # normalised once over the whole sequence, so all frames of a sequence share one scale)
        unnorm_grid = ((1 - scene.cross_att_k_i_mean_fused) * scene.cross_att_k_i_var_fused
                       * scene.cross_att_k_j_mean_fused * (1 - scene.cross_att_k_j_var_fused))
        score_unnorm = up(unnorm_grid)
        term_grid = {t: v.detach().float().cpu().mean(dim=-1) for t, v in raw_terms.items()}   # (S,h',w')
        err = float(np.abs(combine_terms({t: v.numpy() for t, v in term_grid.items()})
                           - unnorm_grid.detach().float().cpu().numpy()).max())
        if err > 1e-3:
            warnings.warn(f"unscaled terms don't reproduce Easi3R's dynamic product (max diff {err:.2e})")
        terms = {t: up(v, clamp=False) for t, v in term_grid.items()}
        final = scene.sam2_dynamic_masks if getattr(scene, "sam2_dynamic_masks", None) is not None \
            else scene.dynamic_masks
        mask = np.stack([m.detach().bool().cpu().numpy() for m in final])
        threshold = float(adaptive_multiotsu_variance(score))
        if not sam2_refine:
            disagree = float(((score > threshold) != mask).mean())
            if disagree > 1e-3:
                warnings.warn(f"Easi3R mask vs. score > {threshold:.3f} disagree on {disagree:.2%} of pixels")
        instances = [os.path.abspath(img["instance"]) for img in imgs]
        del pairs, scene
        torch.cuda.empty_cache()

    if sorted(instances) != sorted(paths):
        raise RuntimeError("Easi3R returned different frames than it was given")
    order = [instances.index(p) for p in paths]                            # load_images sorts by basename
    return {"score": score[order], "score_raw": score_raw[order], "score_unnorm": score_unnorm[order],
            "terms": {t: v[order] for t, v in terms.items()}, "mask": mask[order],
            "threshold": threshold, "image_hw": (int(H), int(W)), "scene_graph": sg, "n_pairs": n_pairs,
            "instances": [instances[o] for o in order]}
