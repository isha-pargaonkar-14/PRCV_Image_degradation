"""
Dataset-agnostic synthetic degradation of an image sequence (uint8 frames, before VGGT preprocessing).

Usage:
    from degrade import degrade_sequence
    imgs, mask = degrade_sequence(images, "motion_blur", 3, mode="all", seed=0)
    imgs, mask = degrade_sequence(images, "haze", 4, depths=depths)                 # GT depth for haze
    imgs, mask = degrade_sequence(images, "low_light", 5, mode="frame", frame=10)   # temporal experiments
    imgs, mask = degrade_sequence(images, "defocus_blur", 5, mode="patch",
                                  patch_center=(0.5, 0.3), patch_size=(0.25, 0.25), frame=None)
    # images: list of S (H,W,3) uint8;  imgs: list of S (H,W,3) uint8;  mask: (S,H,W) bool

Modes:
    "all"   - every frame, whole image.                      mask = all True
    "frame" - only frame `frame`, whole image.               mask = True on that frame only
    "patch" - a box of the image, on every frame (frame=None) or one frame. mask = True inside the box
              on degraded frames. The degradation is computed on the full frame and pasted inside the
              box, so blur uses real context and pixels outside the mask are bit-identical to the input.
    The mask marks the selected region even at severity 0 (where the images are returned unchanged).

Randomness (blur angle, noise draws) comes from numpy Generators seeded by `seed`, so the output is
reproducible. per_frame=True gives frame i its own stream seeded by (seed, i); per_frame=False makes
all frames share the stream seeded by `seed` (same blur angle, same noise field for same-size frames).
per_frame=None (default) uses each degradation's `per_frame` in the config: True for the sensor-noise
degradations (gaussian_noise, poisson_gaussian_noise, low_light), False for motion_blur (one blur
direction per sequence); defocus_blur, haze and jpeg have no random draws.

low_light gain (config `gain: true`, the default): after darkening and sensor noise, the frames are
multiplied by one gain that restores the clean mean brightness (ops.low_light_gain), like a camera's
auto-exposure raising its gain. It is computed once from the clean pixels being degraded - all
degraded frames in "all" mode, the one frame in "frame" mode, the patch pixels (of the degraded frames)
in "patch" mode - so brightness does not flicker and pixels outside the mask are still untouched.
`gain: false` gives the darkening-only behaviour (output black-ish at high severity).
"""
import functools
import os

import numpy as np

from degrade import ops

DEGRADATIONS = ("motion_blur", "defocus_blur", "low_light", "haze",
                "gaussian_noise", "poisson_gaussian_noise", "jpeg")
MODES = ("all", "frame", "patch")
MAX_SEVERITY = 5
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "configs", "degradations.yaml")

# haze fallback when no depth is given: depth falls linearly from 1 (top row, "sky / far") to
# HAZE_FALLBACK_NEAR (bottom row, "ground / near"), i.e. a typical outdoor layout.
HAZE_FALLBACK_NEAR = 0.2
HAZE_DEPTH_PERCENTILE = 95       # depth is divided by this percentile of the sequence's valid depth


@functools.lru_cache(maxsize=None)
def _load_yaml(path):
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


SEQUENCE_KEYS = ("angle_range", "per_frame", "gain")   # config keys that are not per-severity lists


def load_config(path=None):
    """{degradation: {param: [5 values for severity 1..5], per_frame: bool, ...}} from
    configs/degradations.yaml."""
    cfg = _load_yaml(os.path.abspath(path or DEFAULT_CONFIG))
    for name in DEGRADATIONS:
        if not isinstance(cfg[name].get("per_frame"), bool):
            raise ValueError(f"{name}.per_frame must be true or false in the degradations config")
        if "gain" in cfg[name] and not isinstance(cfg[name]["gain"], bool):
            raise ValueError(f"{name}.gain must be true or false in the degradations config")
        for k, v in cfg[name].items():
            if k not in SEQUENCE_KEYS and len(v) != MAX_SEVERITY:
                raise ValueError(f"{name}.{k} needs {MAX_SEVERITY} values (severity 1..5), got {len(v)}")
    return cfg


def _cfg(config):
    return config if isinstance(config, dict) else load_config(config)


def severity_params(name, severity, config=None):
    """Parameters of `name` at `severity` (1..5) as {param: value}; angle_range and gain pass through,
    per_frame is left out (see default_per_frame)."""
    return {k: (v if k in SEQUENCE_KEYS else v[severity - 1])
            for k, v in _cfg(config)[name].items() if k != "per_frame"}


def default_per_frame(name, config=None):
    """The config's per_frame default for `name` (used when degrade_sequence gets per_frame=None)."""
    return _cfg(config)[name]["per_frame"]


def mode_suffix(mode="all", frame=None):
    """Condition-name suffix of a degradation mode: "" (all), "frame<i>" (frame mode), "patch" (patch on
    every frame) or "patch_frame<i>" (patch on one frame)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if mode == "all":
        return ""
    if mode == "frame":
        if frame is None:
            raise ValueError('mode="frame" needs frame=<index>')
        return f"frame{int(frame)}"
    return "patch" if frame is None else f"patch_frame{int(frame)}"


def parse_mode_suffix(suffix):
    """Inverse of mode_suffix: "" -> ("all", None), "frame10" -> ("frame", 10), "patch" -> ("patch", None),
    "patch_frame3" -> ("patch", 3)."""
    suffix = suffix or ""
    if suffix == "":
        return "all", None
    if suffix == "patch":
        return "patch", None
    for prefix, mode in (("patch_frame", "patch"), ("frame", "frame")):
        if suffix.startswith(prefix) and suffix[len(prefix):].lstrip("-").isdigit():
            return mode, int(suffix[len(prefix):])
    raise ValueError(f"unknown mode suffix {suffix!r} (expected '', frame<i>, patch or patch_frame<i>)")


def condition_name(base, name, severity, suffix=""):
    """Cache `condition` of a degraded variant, e.g. ("dynamic", "haze", 3) -> "dynamic__haze_3";
    with a mode suffix (mode_suffix) ("dynamic", "haze", 3, "frame10") -> "dynamic__haze_3__frame10"."""
    if severity == 0:
        return base
    return f"{base}__{name}_{severity}" + (f"__{suffix}" if suffix else "")


def parse_condition(condition):
    """Inverse of condition_name: "dynamic__haze_3" -> ("dynamic", "haze", 3); "dynamic" -> (.., None, 0).
    A trailing mode suffix ("dynamic__haze_3__patch") is ignored here; condition_mode returns it."""
    if "__" not in condition:
        return condition, None, 0
    base, rest = condition.split("__", 1)
    name, sev = rest.split("__", 1)[0].rsplit("_", 1)
    return base, name, int(sev)


def condition_mode(condition):
    """Mode suffix of a condition ("" for whole-sequence "all" mode): "dynamic__haze_3__frame10" -> "frame10"."""
    parts = str(condition).split("__")
    return parts[2] if len(parts) > 2 else ""


def patch_box(hw, center=(0.5, 0.5), size=(0.25, 0.25)):
    """(y0, y1, x0, x1) pixel box. center = (cy, cx) and size = (h, w) as fractions of (H, W);
    a scalar size means the same fraction for both. The box is clipped to the image."""
    H, W = hw
    sh, sw = (size, size) if np.isscalar(size) else size
    cy, cx = center
    h, w = max(int(round(sh * H)), 1), max(int(round(sw * W)), 1)
    y0, x0 = int(round(cy * H - h / 2)), int(round(cx * W - w / 2))
    y0, y1 = np.clip([y0, y0 + h], 0, H)
    x0, x1 = np.clip([x0, x0 + w], 0, W)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"patch center={center} size={size} lies outside the {H}x{W} image")
    return int(y0), int(y1), int(x0), int(x1)


def haze_depths(depths, hw, S):
    """List of S (H,W) float32 normalized depths for the haze model.
    With GT depth: resized (nearest) to the image size if needed, divided by the 95th percentile of
    valid (finite, > 0) depth over the whole sequence - so haze does not flicker between frames -
    and invalid pixels (often sky / out of range) are set to the largest valid normalized depth.
    Without: the vertical-gradient fallback (1 at the top row -> HAZE_FALLBACK_NEAR at the bottom)."""
    H, W = hw
    if depths is None:
        ramp = np.linspace(1.0, HAZE_FALLBACK_NEAR, H, dtype=np.float32)[:, None]
        return [np.broadcast_to(ramp, (H, W))] * S
    if len(depths) != S:
        raise ValueError(f"got {len(depths)} depth maps for {S} images")
    ds = []
    for d in depths:
        d = np.asarray(d, np.float32)
        if d.shape != (H, W):
            import cv2
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        ds.append(d)
    valid = [d[np.isfinite(d) & (d > 0)] for d in ds]
    allv = np.concatenate(valid) if valid else np.zeros(0)
    if allv.size == 0:
        raise ValueError("haze: depth maps have no valid (finite, > 0) pixels")
    scale = np.percentile(allv, HAZE_DEPTH_PERCENTILE)
    far = allv.max() / scale
    return [np.where(np.isfinite(d) & (d > 0), d / scale, far).astype(np.float32) for d in ds]


def degrade_image(img, name, p, long_side, rng, depth=None, gain=1.0):
    """Apply degradation `name` with params `p` (from severity_params) to one (H,W,3) float32 sRGB image.
    gain: low_light's camera gain (a number, from ops.low_light_gain; 1 = darkening only)."""
    if name == "motion_blur":
        angle = rng.uniform(*p["angle_range"])
        return ops.motion_blur(img, p["length"] * long_side, angle)
    if name == "defocus_blur":
        return ops.defocus_blur(img, p["radius"] * long_side)
    if name == "low_light":
        return ops.low_light(img, p["exposure"], p["gamma"], p["photons"], p["read_sigma"], rng, gain)
    if name == "haze":
        return ops.haze(img, depth, p["beta"], p["airlight"])
    if name == "gaussian_noise":
        return ops.gaussian_noise(img, p["sigma"], rng)
    if name == "poisson_gaussian_noise":
        return ops.poisson_gaussian_noise(img, p["photons"], p["read_sigma"], rng)
    if name == "jpeg":
        return ops.jpeg(img, p["quality"])
    raise ValueError(f"unknown degradation {name!r}; choose from {DEGRADATIONS}")


def degrade_sequence(images, name, severity, mode="all", seed=0, depths=None, frame=None,
                     patch_center=(0.5, 0.5), patch_size=(0.25, 0.25), per_frame=None, config=None):
    """
    images      : list of S (H,W,3) uint8 (or an (S,H,W,3) uint8 array), all the same size
    name        : one of DEGRADATIONS
    severity    : 0..5 (0 = identity)
    mode        : "all" | "frame" | "patch" (see module docstring)
    seed        : seeds blur angle and noise
    depths      : optional list of S (H',W') depth maps (any units; 0 / non-finite = invalid), haze only
    frame       : frame index for mode="frame" (required) or mode="patch" (None = all frames)
    patch_center, patch_size : (cy, cx), (h, w) as fractions of (H, W), mode="patch" only
    per_frame   : True = independent blur angle / noise per frame, False = shared across frames,
                  None = the degradation's `per_frame` default from the config
    config      : path to a degradations yaml, or an already-loaded dict (default configs/degradations.yaml)
    returns     : (list of S (H,W,3) uint8, mask (S,H,W) bool)
    """
    if name not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {name!r}; choose from {DEGRADATIONS}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if not (isinstance(severity, (int, np.integer)) and 0 <= severity <= MAX_SEVERITY):
        raise ValueError(f"severity must be an int in 0..{MAX_SEVERITY}, got {severity!r}")
    images = [np.asarray(im) for im in images]
    S = len(images)
    if S == 0:
        raise ValueError("no images")
    H, W = images[0].shape[:2]
    for im in images:
        if im.dtype != np.uint8 or im.shape != (H, W, 3):
            raise ValueError(f"expected uint8 ({H},{W},3) frames, got {im.dtype} {im.shape}")

    # which frames, and which region, get degraded
    if mode == "frame" and frame is None:
        raise ValueError('mode="frame" needs frame=<index>')
    if frame is not None and not -S <= frame < S:
        raise IndexError(f"frame {frame} out of range for {S} frames")
    frames = list(range(S)) if mode == "all" or frame is None else [frame % S]
    region = np.ones((H, W), bool)
    if mode == "patch":
        y0, y1, x0, x1 = patch_box((H, W), patch_center, patch_size)
        region[:] = False
        region[y0:y1, x0:x1] = True
    mask = np.zeros((S, H, W), bool)                # (S,H,W)
    mask[frames] = region

    out = [im.copy() for im in images]
    if severity == 0:
        return out, mask

    p = severity_params(name, severity, config)
    if per_frame is None:
        per_frame = default_per_frame(name, config)
    hz = haze_depths(depths, (H, W), S) if name == "haze" else [None] * S
    gain = 1.0
    if name == "low_light" and p.get("gain", True):          # one gain from the clean pixels degraded
        gain = ops.low_light_gain((images[i][region] for i in frames), p["exposure"], p["gamma"])
    for i in frames:
        rng = np.random.default_rng([seed, i] if per_frame else seed)
        deg = degrade_image(images[i].astype(np.float32) / 255.0, name, p, max(H, W), rng, hz[i], gain)
        deg = np.clip(np.round(deg * 255.0), 0, 255).astype(np.uint8)    # (H,W,3)
        out[i][region] = deg[region]
    return out, mask
