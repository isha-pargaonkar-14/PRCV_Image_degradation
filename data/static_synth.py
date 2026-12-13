"""
Synthetic degradations of STATIC RealX3D scenes (Week 2 severity sweep, temporal and local-patch experiments):
condition names, the studies' condition grids, folder / cache names and the clean source capture of a scene.

The degraded frames are copies of a scene's CLEAN capture (RealX3D split "val") with a degrade/ op applied,
so every pixel is still GT-static and the clean cache of the same frames is the severity-0 reference.

Usage:
    from data.static_synth import (BASE, DATASET, study_conditions, sequence_name, clean_ref_name,
                                   pick_source_condition, synth_cache_files)
    study_conditions("sweep")       # 6 types x severities 1..5, whole sequence      -> 30 conditions
    study_conditions("temporal")    # 6 types x severities 3, 5, one frame (frame 10) -> 12
    study_conditions("patch")       # 6 types x severities 3, 5, centre patch, every frame -> 12
    sequence_name("Akikaze", "static__haze_3")   # -> "Akikaze__static__haze_3"
    clean_ref_name("lowlight", "Akikaze")        # -> "lowlight__Akikaze__val" (the clean cache's name)

Names:
    condition   degrade.condition_name("static", type, severity, mode_suffix):  "static__haze_3",
                "static__jpeg_5__frame10", "static__defocus_blur_3__patch"
    frames      <cache_root>/degraded/realx3d_synth/<scene>/<condition>/<frame>.png  (+ params.json,
                degrade_mask.npz for frame / patch modes; data/degraded.py layout, scripts/make_degraded_static.py)
    caches      <cache_root>/<model>/realx3d_synth/<scene>__<condition>.npz          (run/cache_static_synth.py)
    reference   <cache_root>/<model>/realx3d/<source_condition>__<scene>__val.npz   (the existing clean caches)
The synthetic caches live in their own dataset folder ("realx3d_synth"), so scripts that glob
<cache_root>/<model>/realx3d/ (run_realx3d_eval, signal_check_all, tune_mask_threshold's static scenes) never
mix them with the real RealX3D captures.

Source capture: a RealX3D scene can appear under several conditions, each with its own clean (val) capture.
One is used per scene: the first condition of SOURCE_PRIORITY (then any other, never "dynamic") that has
the scene with a transforms_val.json and - when a cache root is given - a clean reference cache.
"""
import glob
import os

BASE = "static"                         # cache `condition` base of the synthetic static conditions
DATASET = "realx3d_synth"               # dataset folder of their frames and caches
SOURCE_SPLIT = "val"                    # RealX3D: val = clean capture
NOT_STATIC = ("dynamic",)               # RealX3D conditions with real moving objects
SOURCE_PRIORITY = ("lowlight", "varyexp", "motion_mild", "motion_strong", "defocus_mild", "defocus_strong",
                   "reflection", "smoke")
TYPES = ("motion_blur", "defocus_blur", "low_light", "haze", "gaussian_noise", "jpeg")
STUDIES = {
    # name: (mode, frame, severities) - frame None = every frame
    "sweep": ("all", None, (1, 2, 3, 4, 5)),
    "temporal": ("frame", 10, (3, 5)),
    "patch": ("patch", None, (3, 5)),
}
DEFAULT_PATCH_CENTER = (0.5, 0.5)       # (cy, cx), fractions of (H, W)
DEFAULT_PATCH_SIZE = (0.25, 0.25)       # (h, w): 1/16 of the image


def study_conditions(study, types=TYPES, severities=None, frame=None):
    """-> list of {condition, type, severity, mode, frame} of one study (STUDIES), optionally narrowed."""
    from degrade import condition_name, mode_suffix
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; choose from {tuple(STUDIES)}")
    mode, default_frame, default_sev = STUDIES[study]
    fr = default_frame if frame is None else frame
    if mode == "patch":
        fr = frame                      # patch study: every frame unless a frame is asked for
    out = []
    for name in types:
        for sev in (severities or default_sev):
            out.append({"condition": condition_name(BASE, name, int(sev), mode_suffix(mode, fr)), "type": name,
                        "severity": int(sev), "mode": mode, "frame": fr})
    return out


def parse_static_condition(condition):
    """"static__haze_3__patch" -> {condition, type, severity, mode, frame}; ValueError if not a synthetic
    static condition in canonical form."""
    from degrade import DEGRADATIONS, condition_mode, condition_name, mode_suffix, parse_condition, \
        parse_mode_suffix
    base, name, sev = parse_condition(condition)
    if base != BASE or name not in DEGRADATIONS or not 1 <= sev <= 5:
        raise ValueError(f"{condition!r} is not a synthetic static condition ({BASE}__<type>_<1..5>[__<mode>])")
    mode, frame = parse_mode_suffix(condition_mode(condition))
    if condition_name(base, name, sev, mode_suffix(mode, frame)) != condition:
        raise ValueError(f"{condition!r} is not in canonical form")
    return {"condition": condition, "type": name, "severity": sev, "mode": mode, "frame": frame}


def is_static_synth(condition):
    try:
        parse_static_condition(str(condition))
        return True
    except ValueError:
        return False


def sequence_name(scene, condition):
    from data.degraded import SEP
    if SEP in scene:
        raise ValueError(f"scene id {scene!r} contains '{SEP}'")
    return f"{scene}{SEP}{condition}"


def split_sequence_name(name):
    """"Akikaze__static__haze_3" -> ("Akikaze", "static__haze_3")."""
    from data.degraded import split_sequence_name as split
    return split(name)


def clean_ref_name(source_condition, scene):
    return f"{source_condition}__{scene}__{SOURCE_SPLIT}"


def clean_ref_path(cache_root, model, source_condition, scene):
    return os.path.join(cache_root, model, "realx3d", clean_ref_name(source_condition, scene) + ".npz")


def synth_cache_path(cache_root, model, scene, condition):
    return os.path.join(cache_root, model, DATASET, sequence_name(scene, condition) + ".npz")


def synth_cache_files(cache_root, model, condition=None):
    """Sorted synthetic caches of a model (one condition, or all)."""
    files = sorted(glob.glob(os.path.join(cache_root, model, DATASET, "*.npz")))
    if condition is None:
        return files
    return [f for f in files if split_sequence_name(os.path.splitext(os.path.basename(f))[0])[1] == condition]


def candidate_sources(root, scene, res="data_4", priority=SOURCE_PRIORITY):
    """RealX3D conditions holding a clean capture of `scene`, in priority order (never NOT_STATIC)."""
    from data.realx3d import list_conditions
    conds = [c for c in list_conditions(root, res) if c not in NOT_STATIC]
    ordered = [c for c in priority if c in conds] + sorted(c for c in conds if c not in priority)
    return [c for c in ordered
            if os.path.exists(os.path.join(root, res, c, scene, f"transforms_{SOURCE_SPLIT}.json"))]


def pick_source_condition(root, scene, res="data_4", cache_root=None, ref_model="vggt4d",
                          priority=SOURCE_PRIORITY):
    """The condition whose clean capture of `scene` is degraded (see module docstring); None if none."""
    for c in candidate_sources(root, scene, res, priority):
        if cache_root is None or os.path.exists(clean_ref_path(cache_root, ref_model, c, scene)):
            return c
    return None


def static_scenes(root, res="data_4"):
    """Every RealX3D scene with a clean capture under some static condition."""
    from data.realx3d import scenes_by_condition
    return sorted(s for s, conds in scenes_by_condition(root, res).items()
                  if any(c not in NOT_STATIC for c in conds))
