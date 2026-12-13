"""
Degraded variants of the Sintel / TUM sequences: folder layout, sequence / cache names, and cache discovery.

The degraded frames are written once by scripts/make_degraded.py and read by data/sintel.py and data/tum.py
(load_sequence(..., condition=..., degraded_root=...)), so every model sees the same degraded pixels.

Usage:
    from data.degraded import (sequence_name, split_sequence_name, condition_dir, cache_files,
                               results_dir, is_degraded)
    sequence_name("alley_2", "dynamic__haze_3")       # -> "alley_2__dynamic__haze_3"
    sequence_name("alley_2", "dynamic")               # -> "alley_2" (clean: name unchanged)
    split_sequence_name("alley_2__dynamic__haze_3")   # -> ("alley_2", "dynamic__haze_3")
    condition_dir(cache_root, "sintel", "alley_2", "dynamic__haze_3")
    cache_files(cache_root, "vggt", "sintel")                       # clean caches only
    cache_files(cache_root, "vggt", "sintel", "dynamic__haze_3")    # that condition only

Layout:
    <cache_root>/degraded/<dataset>/<scene>/<condition>/<frame_name>.png   degraded frames, native resolution
    <cache_root>/degraded/<dataset>/<scene>/<condition>/params.json        written last = folder complete;
                                                                          frames_deleted = PNGs deleted after
                                                                          caching (make_degraded --cleanup)
    <cache_root>/degraded/<dataset>/<scene>/<condition>/degrade_mask.npz   (frame / patch modes) mask (S,H,W)
    <cache_root>/degraded/conditions/<condition>.json                     the condition's parameters
    <cache_root>/<model>/<dataset>/<scene>__<condition>.npz                caches of a degraded condition
    <cache_root>/<model>/<dataset>/<scene>.npz                             clean caches (unchanged)
    <cache_root>/results/<condition>/<same CSV names as the clean run>     condition-specific eval CSVs

Scene ids never contain "__" (Sintel folder names, TUM fr3_<name>), so "<scene>__<condition>" splits on the
first "__". Conditions are degrade.condition_name("dynamic", type, severity[, mode suffix]).
"""
import glob
import json
import os

CLEAN_CONDITION = "dynamic"           # cache `condition` of the clean Sintel / TUM sequences
DEGRADED_DIR = "degraded"
PARAMS_FILE = "params.json"
MASK_FILE = "degrade_mask.npz"
SEP = "__"


def is_degraded(condition):
    """True for a degraded condition ("dynamic__haze_3"), False for None / "" / "dynamic"."""
    return bool(condition) and condition != CLEAN_CONDITION


def sequence_name(scene, condition=None):
    """Cache / sequence name: the scene for clean data, "<scene>__<condition>" for a degraded condition."""
    if SEP in scene:
        raise ValueError(f"scene id {scene!r} contains '{SEP}'")
    return f"{scene}{SEP}{condition}" if is_degraded(condition) else scene


def split_sequence_name(name):
    """Inverse of sequence_name: "alley_2__dynamic__haze_3" -> ("alley_2", "dynamic__haze_3");
    "alley_2" -> ("alley_2", None)."""
    if SEP not in name:
        return name, None
    scene, condition = name.split(SEP, 1)
    return scene, condition


def degraded_root(cache_root, dataset):
    return os.path.join(cache_root, DEGRADED_DIR, dataset)


def condition_dir(cache_root, dataset, scene, condition):
    return os.path.join(degraded_root(cache_root, dataset), scene, condition)


def read_params(cond_dir):
    """params.json of a degraded folder (FileNotFoundError if the folder is missing or incomplete)."""
    p = os.path.join(cond_dir, PARAMS_FILE)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no degraded frames at {cond_dir} ({PARAMS_FILE} missing): run "
                                "python -m scripts.make_degraded for this condition first")
    with open(p) as fh:
        return json.load(fh)


def degraded_image_paths(cond_dir, frame_names, frame_indices=None):
    """Degraded PNG paths for the loader's frames. Raises if the folder was made for other frames
    (params.json frame_names / frame_indices) or a PNG is missing."""
    params = read_params(cond_dir)
    names = [str(n) for n in frame_names]
    if params.get("frame_names") != names:
        raise ValueError(
            f"{cond_dir}: degraded frames were made for {len(params.get('frame_names', []))} other frames "
            f"(first {params.get('frame_names', ['?'])[:1]}) than the loader's {len(names)} "
            f"(first {names[:1]}); pass the same subsampling flags as the clean VGGT cache")
    if frame_indices is not None and params.get("frame_indices") is not None \
            and [int(i) for i in frame_indices] != [int(i) for i in params["frame_indices"]]:
        raise ValueError(f"{cond_dir}: frame_names match but frame_indices differ")
    paths = [os.path.join(cond_dir, n + ".png") for n in names]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing and params.get("frames_deleted"):
        raise FileNotFoundError(
            f"{cond_dir}: frames deleted on {params['frames_deleted']} by make_degraded --cleanup / "
            f"--delete_frames_for (caches of {', '.join(params.get('frames_deleted_models', [])) or '?'} were "
            f"complete); regenerate them exactly with python -m scripts.make_degraded --conditions "
            f"{params.get('condition', '<condition>')} --regenerate")
    if missing:
        raise FileNotFoundError(f"{len(missing)} degraded frames missing, first {missing[0]}")
    return paths, params


def apply_condition(seq, degraded_root_dir, condition):
    """Point a clean Sintel / TUM sequence at its degraded frames (in place; returns seq). GT poses,
    intrinsics, depth paths and frame lists stay those of the clean sequence."""
    if not is_degraded(condition):
        return seq
    if not degraded_root_dir:
        raise ValueError(f"condition {condition!r} needs degraded_root (<cache_root>/{DEGRADED_DIR}/<dataset>)")
    cond_dir = os.path.join(degraded_root_dir, seq.scene, condition)
    paths, params = degraded_image_paths(cond_dir, seq.frame_names, seq.frame_indices)
    if params.get("condition") not in (None, condition):
        raise ValueError(f"{cond_dir}: params.json is for condition {params['condition']!r}")
    seq.image_paths = paths
    seq.condition = condition
    seq.degraded_dir = cond_dir
    return seq


def is_clean_cache(path):
    return SEP not in os.path.splitext(os.path.basename(path))[0]


def cache_files(cache_root, model, dataset, condition=None):
    """Sorted cache paths under <cache_root>/<model>/<dataset>/: the clean ones (no "__" in the name)
    when condition is None / "dynamic", else exactly the "<scene>__<condition>.npz" files.
    RealX3D is returned whole when condition is None (its names are "<condition>__<scene>__<split>")."""
    files = sorted(glob.glob(os.path.join(cache_root, model, dataset, "*.npz")))
    if dataset == "realx3d":
        if is_degraded(condition):
            raise ValueError("synthetic degraded conditions exist only for sintel / tum")
        return files
    if not is_degraded(condition):
        return [f for f in files if is_clean_cache(f)]
    return [f for f in files if split_sequence_name(os.path.splitext(os.path.basename(f))[0])[1] == condition]


def results_dir(cache_root, condition=None):
    """<cache_root>/results for clean data, <cache_root>/results/<condition> for a degraded condition."""
    base = os.path.join(cache_root, "results")
    return os.path.join(base, condition) if is_degraded(condition) else base
