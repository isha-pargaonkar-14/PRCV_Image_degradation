"""
Per-pixel image-level degradation cues (Week 4 degradation score), computed at VGGT's grid from the images a
VGGT / VGGT4D cache stores, plus VGGT's own depth confidence. Every cue is oriented so that HIGHER = MORE
DEGRADED, so the rule-based combination (degscore/scorer.py) can take a maximum without sign flips.

    blur          -log10 local variance of the Laplacian (Pech-Pacheco et al.): a sharp region has a strong,
                  varied second derivative; motion / defocus blur and haze flatten it
    dark_channel  local minimum over a window of the per-pixel RGB minimum (He et al.): haze / smoke lift it
                  towards the airlight
    darkness      1 - local mean luminance: low light
    clipping      local fraction of clipped pixels (any channel <= 2/255 or >= 253/255): over / under exposure
    noise         log10 local noise sigma (Immerkaer's Laplacian-difference operator, local mean of |response|
                  * sqrt(pi/2) / 6): sensor noise, JPEG ringing
    vggt_conf     -log10 VGGT depth confidence: the network's own "I cannot match this" signal

Window: --window pixels (default 15, about one VGGT token). Inputs: images (S,3,H,W) or (S,H,W,3), uint8 or
float in [0,1]; depth_conf (S,H,W) or None (then vggt_conf is left out). Output: {cue: (S,H,W) float32}.

Known limits (why the cues are combined, not used alone): textureless regions look blurry, dark scenes look
"low light", and fine texture looks noisy. The fitted combination (and the clean percentiles of the rule) is
what turns them into a degradation score.
"""
import numpy as np

CUES = ("blur", "dark_channel", "darkness", "clipping", "noise", "vggt_conf")
IMAGE_CUES = CUES[:-1]
DEFAULT_WINDOW = 15
CLIP_LO, CLIP_HI = 2 / 255, 253 / 255
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def to_hwc_float(images):
    """(S,3,H,W) or (S,H,W,3), uint8 or float -> (S,H,W,3) float32 in [0,1]."""
    x = np.asarray(images)
    if x.ndim != 4:
        raise ValueError(f"images must be (S,3,H,W) or (S,H,W,3), got {x.shape}")
    if x.shape[1] == 3 and x.shape[-1] != 3:
        x = x.transpose(0, 2, 3, 1)
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float32) / 255.0
    x = x.astype(np.float32)
    return x / 255.0 if x.max() > 1.0 + 1e-6 else x


def luminance(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _mean(x, w):
    from scipy.ndimage import uniform_filter
    return uniform_filter(x, size=w, mode="reflect")


def blur_cue(gray, w=DEFAULT_WINDOW):
    from scipy.ndimage import laplace
    lap = laplace(gray, mode="reflect")
    var = np.maximum(_mean(lap * lap, w) - _mean(lap, w) ** 2, 0)
    return -np.log10(var + 1e-6).astype(np.float32)


def dark_channel_cue(rgb, w=DEFAULT_WINDOW):
    from scipy.ndimage import minimum_filter
    return minimum_filter(rgb.min(-1), size=w, mode="reflect").astype(np.float32)


def darkness_cue(gray, w=DEFAULT_WINDOW):
    return (1.0 - _mean(gray, w)).astype(np.float32)


def clipping_cue(rgb, w=DEFAULT_WINDOW):
    clipped = ((rgb <= CLIP_LO) | (rgb >= CLIP_HI)).any(-1).astype(np.float32)
    return _mean(clipped, w).astype(np.float32)


def noise_cue(gray, w=DEFAULT_WINDOW):
    from scipy.ndimage import convolve
    r = np.abs(convolve(gray, _IMMERKAER, mode="reflect"))
    sigma = _mean(r, w) * np.sqrt(np.pi / 2) / 6.0
    return np.log10(sigma + 1e-4).astype(np.float32)


def conf_cue(conf):
    return -np.log10(np.maximum(np.asarray(conf, np.float32), 1e-6))


def compute_cues(images, depth_conf=None, window=DEFAULT_WINDOW, cues=CUES):
    """-> {cue: (S,H,W) float32}; one frame at a time (peak memory ~ a few frames)."""
    unknown = set(cues) - set(CUES)
    if unknown:
        raise ValueError(f"unknown cues {sorted(unknown)}; choose from {CUES}")
    rgb_all = to_hwc_float(images)
    S, H, W, _ = rgb_all.shape
    out = {c: np.empty((S, H, W), np.float32) for c in cues if c != "vggt_conf"}
    for i in range(S):
        rgb = rgb_all[i]
        gray = luminance(rgb)
        if "blur" in out:
            out["blur"][i] = blur_cue(gray, window)
        if "dark_channel" in out:
            out["dark_channel"][i] = dark_channel_cue(rgb, window)
        if "darkness" in out:
            out["darkness"][i] = darkness_cue(gray, window)
        if "clipping" in out:
            out["clipping"][i] = clipping_cue(rgb, window)
        if "noise" in out:
            out["noise"][i] = noise_cue(gray, window)
    if "vggt_conf" in cues and depth_conf is not None:
        conf = np.asarray(depth_conf, np.float32)
        if conf.ndim == 4:
            conf = conf[..., 0]
        if conf.shape != (S, H, W):
            raise ValueError(f"depth_conf {conf.shape} does not match the images {(S, H, W)}")
        out["vggt_conf"] = conf_cue(conf)
    return out
