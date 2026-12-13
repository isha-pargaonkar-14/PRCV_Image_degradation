"""
Per-image degradation operators on float32 images in [0, 1]. No modes, frames or config here -
degrade/pipeline.py picks the parameters and calls these.

Usage:
    from degrade.ops import motion_blur, srgb_to_linear
    out = motion_blur(img, length_px=12.0, angle_deg=30.0)     # img, out: (H,W,3) float32 sRGB

Conventions:
    - images are (H,W,3) float32 sRGB in [0, 1]; "linear" means linear-light RGB (sRGB decoded).
    - blur, low light, haze and Poisson-Gaussian noise act in linear light (where the physics is
      additive), then re-encode to sRGB. Gaussian noise and JPEG act on the sRGB values.
    - outputs are clipped to [0, 1]; the caller quantizes back to uint8.
"""
import io

import numpy as np


# ---------------------------------------------------------------- colour space
def srgb_to_linear(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


# ---------------------------------------------------------------- kernels
def motion_kernel(length_px, angle_deg):
    """Normalized linear motion-blur kernel (k,k), k odd. Line through the centre, bilinearly splatted
    so sub-pixel lengths and arbitrary angles are anti-aliased. angle 0 = horizontal, CCW positive."""
    length_px = float(length_px)
    k = 2 * int(np.ceil(length_px / 2)) + 3                 # odd, >= length + 3 (room to splat)
    ker = np.zeros((k, k), np.float64)
    c = (k - 1) / 2
    n = max(int(np.ceil(length_px * 8)), 1)
    t = np.linspace(-length_px / 2, length_px / 2, n) if n > 1 else np.zeros(1)
    a = np.deg2rad(angle_deg)
    xs, ys = c + t * np.cos(a), c - t * np.sin(a)          # image y points down
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                      (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(ker, (y0 + dy, x0 + dx), w)
    return (ker / ker.sum()).astype(np.float32)


def disk_kernel(radius_px, supersample=8):
    """Normalized anti-aliased disk (pillbox) kernel (k,k): each tap = fraction of its pixel inside
    the circle, estimated on a supersample x supersample grid. radius < 0.5 tends to a delta."""
    r = float(radius_px)
    k = 2 * int(np.ceil(r)) + 1
    c = (k - 1) / 2
    s = (np.arange(k * supersample) + 0.5) / supersample - 0.5 - c     # sub-pixel centres
    yy, xx = np.meshgrid(s, s, indexing="ij")
    inside = (xx ** 2 + yy ** 2 <= r ** 2).astype(np.float64)
    ker = inside.reshape(k, supersample, k, supersample).mean(axis=(1, 3))
    if ker.sum() == 0:
        ker[k // 2, k // 2] = 1.0
    return (ker / ker.sum()).astype(np.float32)


def convolve_linear(img, kernel):
    """Convolve an sRGB image with `kernel` in linear light (reflect-101 borders)."""
    import cv2
    lin = srgb_to_linear(img)
    out = cv2.filter2D(lin, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return linear_to_srgb(out)


# ---------------------------------------------------------------- degradations
def motion_blur(img, length_px, angle_deg):
    return convolve_linear(img, motion_kernel(length_px, angle_deg))


def defocus_blur(img, radius_px):
    return convolve_linear(img, disk_kernel(radius_px))


def poisson_gaussian(lin, photons, read_sigma, rng):
    """Sensor noise on a linear image: shot noise Poisson(x * photons) / photons + N(0, read_sigma^2)."""
    shot = rng.poisson(np.clip(lin, 0, None) * photons).astype(np.float32) / np.float32(photons)
    return shot + rng.normal(0.0, read_sigma, lin.shape).astype(np.float32)


def low_light(img, exposure, gamma, photons, read_sigma, rng, gain=1.0):
    """Dark capture: in linear light scale by `exposure`, apply `gamma` (>1 darkens further), then add
    Poisson-Gaussian sensor noise AFTER darkening (so the noise is large relative to the signal), then
    multiply by the camera `gain` (auto-exposure / ISO; see low_light_gain), which amplifies the noise
    together with the signal. gain=1 is darkening only (the behaviour before gain existed)."""
    lin = (exposure * srgb_to_linear(img)) ** gamma
    noisy = poisson_gaussian(lin, photons, read_sigma, rng)
    if gain != 1.0:
        noisy = noisy * np.float32(gain)
    return linear_to_srgb(noisy)


def low_light_gain(pixels, exposure, gamma):
    """Scalar gain that brings the noise-free dark signal (exposure * x) ** gamma back to the clean mean,
    in linear light: mean(x) / mean((exposure * x) ** gamma), x = linear clean pixels.
    pixels: iterable of uint8 sRGB arrays (..., 3), e.g. the frames (or patch pixels) being degraded;
    one gain for all of them, so brightness does not flicker between frames. Returns 1.0 for black input."""
    num, den = 0.0, 0.0
    for px in pixels:
        lin = srgb_to_linear(np.asarray(px, np.float32) / 255.0)
        num += float(lin.sum(dtype=np.float64))
        den += float(((exposure * lin) ** gamma).sum(dtype=np.float64))
    return num / den if den > 0 else 1.0


def haze(img, depth, beta, airlight):
    """Atmospheric scattering in linear light: I = J * t + A * (1 - t), t = exp(-beta * depth).
    depth: (H,W) normalized depth (see pipeline.haze_depths), already finite."""
    t = np.exp(-beta * depth.astype(np.float32))[..., None]
    lin = srgb_to_linear(img) * t + airlight * (1.0 - t)
    return linear_to_srgb(lin)


def gaussian_noise(img, sigma, rng):
    return np.clip(img + rng.normal(0.0, sigma, img.shape).astype(np.float32), 0.0, 1.0)


def poisson_gaussian_noise(img, photons, read_sigma, rng):
    return linear_to_srgb(poisson_gaussian(srgb_to_linear(img), photons, read_sigma, rng))


def jpeg(img, quality):
    from PIL import Image
    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0
