import numpy as np
import pytest

from degrade import (DEGRADATIONS, MAX_SEVERITY, condition_name, default_per_frame, degrade_sequence,
                     load_config, parse_condition, patch_box)
from degrade.ops import disk_kernel, linear_to_srgb, motion_kernel, srgb_to_linear

S, H, W = 3, 48, 64


def make_frames(seed=0, s=S, h=H, w=W):
    """Smooth random shapes + fine texture, mid-grey on average: has edges for blur to remove."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    frames = []
    for _ in range(s):
        base = 0.5 + 0.25 * np.sin(2 * np.pi * (rng.uniform(2, 5) * xx + rng.uniform(2, 5) * yy))
        tex = rng.uniform(-0.2, 0.2, size=(h, w, 3))
        frames.append(np.clip((base[..., None] + tex) * 255, 0, 255).astype(np.uint8))
    return frames


def make_depths(s=S, h=H, w=W):
    d = np.tile(np.linspace(1.0, 10.0, w, dtype=np.float32), (h, 1))     # far on the right
    d[0, 0] = 0.0
    d[0, 1] = np.inf
    return [d.copy() for _ in range(s)]


def laplacian_var(img):
    g = img.astype(np.float64).mean(-1)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return lap.var()


def run(name, sev, **kw):
    depths = make_depths() if name == "haze" else None
    return degrade_sequence(make_frames(), name, sev, seed=0, depths=depths, **kw)


def test_config_has_five_levels_for_every_degradation():
    cfg = load_config()
    assert set(DEGRADATIONS) <= set(cfg)


@pytest.mark.parametrize("name", DEGRADATIONS)
@pytest.mark.parametrize("sev", range(MAX_SEVERITY + 1))
def test_shape_dtype_and_mask_preserved(name, sev):
    imgs, mask = run(name, sev)
    assert len(imgs) == S
    assert all(im.dtype == np.uint8 and im.shape == (H, W, 3) for im in imgs)
    assert mask.shape == (S, H, W) and mask.dtype == bool and mask.all()


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_severity_zero_is_identity(name):
    frames = make_frames()
    for mode, kw in (("all", {}), ("frame", {"frame": 1}), ("patch", {})):
        imgs, _ = degrade_sequence(frames, name, 0, mode=mode, **kw)
        assert all(np.array_equal(a, b) for a, b in zip(imgs, frames))


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_severity_nonzero_changes_image(name):
    frames = make_frames()
    imgs, _ = run(name, 3)
    assert all(not np.array_equal(a, b) for a, b in zip(imgs, frames))


@pytest.mark.parametrize("name", DEGRADATIONS)
@pytest.mark.parametrize("per_frame", [False, True])
def test_deterministic_given_seed(name, per_frame):
    a, _ = run(name, 4, per_frame=per_frame)
    b, _ = run(name, 4, per_frame=per_frame)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


RANDOM = ["motion_blur", "gaussian_noise", "poisson_gaussian_noise", "low_light"]
PER_FRAME_DEFAULT = {"gaussian_noise": True, "poisson_gaussian_noise": True, "low_light": True,
                     "motion_blur": False, "defocus_blur": False, "haze": False, "jpeg": False}


def all_same(imgs):
    return all(np.array_equal(imgs[0], im) for im in imgs)


def test_per_frame_defaults_in_config():
    assert {n: default_per_frame(n) for n in DEGRADATIONS} == PER_FRAME_DEFAULT


@pytest.mark.parametrize("name", RANDOM)
def test_seed_and_per_frame_control_randomness(name):
    frames = [make_frames(s=1)[0]] * S                     # identical frames isolate the randomness
    shared, _ = degrade_sequence(frames, name, 4, seed=0, per_frame=False)
    assert all_same(shared)                                            # same draws on every frame
    own, _ = degrade_sequence(frames, name, 4, seed=0, per_frame=True)
    assert not np.array_equal(own[0], own[1])                          # independent draws
    other, _ = degrade_sequence(frames, name, 4, seed=1, per_frame=False)
    assert not np.array_equal(shared[0], other[0])


@pytest.mark.parametrize("name", RANDOM)
def test_per_frame_none_uses_config_default(name):
    frames = [make_frames(s=1)[0]] * S
    default, _ = degrade_sequence(frames, name, 4, seed=0)             # per_frame=None
    explicit, _ = degrade_sequence(frames, name, 4, seed=0, per_frame=PER_FRAME_DEFAULT[name])
    assert all(np.array_equal(a, b) for a, b in zip(default, explicit))
    assert all_same(default) != PER_FRAME_DEFAULT[name]                # noise varies, blur angle shared


@pytest.mark.parametrize("name,flag", [("gaussian_noise", False), ("motion_blur", True)])
def test_explicit_per_frame_overrides_config(name, flag):
    frames = [make_frames(s=1)[0]] * S
    imgs, _ = degrade_sequence(frames, name, 4, seed=0, per_frame=flag)
    assert all_same(imgs) != flag


def test_config_override_via_dict():
    cfg = {k: dict(v) for k, v in load_config().items()}
    cfg["gaussian_noise"]["per_frame"] = False
    frames = [make_frames(s=1)[0]] * S
    assert all_same(degrade_sequence(frames, "gaussian_noise", 4, config=cfg)[0])


def test_config_without_per_frame_rejected(tmp_path):
    import yaml
    cfg = {k: dict(v) for k, v in load_config().items()}
    del cfg["jpeg"]["per_frame"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="per_frame"):
        load_config(str(p))


@pytest.mark.parametrize("name", ["motion_blur", "defocus_blur"])
def test_blur_laplacian_variance_falls_with_severity(name):
    frames = make_frames(h=192, w=256)        # blur sizes scale with the long side; 64 px is too small
    lv = [np.mean([laplacian_var(im) for im in degrade_sequence(frames, name, s)[0]])
          for s in range(MAX_SEVERITY + 1)]
    assert all(a > b for a, b in zip(lv, lv[1:])), lv


# low_light before the gain existed (configs/degradations.yaml keeps these values in a comment)
OLD_LOW_LIGHT = {"exposure": [0.5, 0.25, 0.12, 0.06, 0.03], "gamma": [1.1, 1.2, 1.3, 1.4, 1.5],
                 "photons": [2000, 1500, 1000, 700, 500], "read_sigma": [0.001, 0.002, 0.003, 0.004, 0.005]}


def low_light_cfg(gain, old_params=False):
    cfg = {k: dict(v) for k, v in load_config().items()}
    cfg["low_light"]["gain"] = gain
    if old_params:
        cfg["low_light"].update(OLD_LOW_LIGHT)
    return cfg


def old_low_light_reference(frames, sev, seed=0):
    """The pre-gain low_light, copied from main before this change (per_frame=True)."""
    p = {k: v[sev - 1] for k, v in OLD_LOW_LIGHT.items()}
    out = []
    for i, im in enumerate(frames):
        rng = np.random.default_rng([seed, i])
        lin = (p["exposure"] * srgb_to_linear(im.astype(np.float32) / 255.0)) ** p["gamma"]
        shot = rng.poisson(np.clip(lin, 0, None) * p["photons"]).astype(np.float32) / np.float32(p["photons"])
        noisy = shot + rng.normal(0.0, p["read_sigma"], lin.shape).astype(np.float32)
        out.append(np.clip(np.round(linear_to_srgb(noisy) * 255.0), 0, 255).astype(np.uint8))
    return out


def test_low_light_gain_keeps_mean_brightness():
    frames = make_frames()
    clean = np.mean(frames)
    m = [np.mean(run("low_light", s)[0]) for s in range(MAX_SEVERITY + 1)]
    assert all(abs(x - clean) < 0.08 * clean for x in m), (clean, m)


def test_low_light_noise_grows_with_severity():
    frames = [np.full((H, W, 3), 110, np.uint8)] * S                   # flat region: all change is noise
    std = [np.mean([(a.astype(float) - b).std() for a, b in zip(degrade_sequence(frames, "low_light", s)[0], frames)])
           for s in range(MAX_SEVERITY + 1)]
    assert all(a < b for a, b in zip(std, std[1:])), std
    assert std[1] < 10 < std[MAX_SEVERITY], std                         # s1 mild, s5 strong (of 255)


def test_low_light_gain_off_darkens():
    cfg = low_light_cfg(gain=False)
    m = [np.mean(run("low_light", s, config=cfg)[0]) for s in range(MAX_SEVERITY + 1)]
    assert all(a > b for a, b in zip(m, m[1:])), m


@pytest.mark.parametrize("sev", range(1, MAX_SEVERITY + 1))
def test_low_light_gain_off_reproduces_old_behaviour(sev):
    frames = make_frames()
    imgs, _ = degrade_sequence(frames, "low_light", sev, seed=0, config=low_light_cfg(False, old_params=True))
    assert all(np.array_equal(a, b) for a, b in zip(imgs, old_low_light_reference(frames, sev)))


def test_low_light_one_gain_per_sequence():
    """Gain comes from all clean frames together: a darker frame stays darker (no per-frame
    equalisation / flicker), while the sequence mean is restored."""
    frames = [np.full((H, W, 3), v, np.uint8) for v in (60, 120, 180)]
    imgs, _ = degrade_sequence(frames, "low_light", 4)
    m = [im.mean() for im in imgs]
    assert m[0] < m[1] < m[2], m
    assert all(abs(a - b) < 15 for a, b in zip(m, (60, 120, 180))), m


def test_low_light_gain_from_degraded_frame_and_patch():
    """In frame / patch mode the gain comes from the clean pixels being degraded. With gamma = 1 (the
    default config) the gain is 1 / exposure whatever the pixels, so use gamma > 1 (the old parameters,
    gain on), where a dark region needs a larger gain than the full frame would give it."""
    cfg = low_light_cfg(gain=True, old_params=True)
    frames = [np.full((H, W, 3), v, np.uint8) for v in (200, 40, 200)]
    one, _ = degrade_sequence(frames, "low_light", 2, mode="frame", frame=1, config=cfg)
    seq, _ = degrade_sequence(frames, "low_light", 2, config=cfg)
    assert abs(one[1].mean() - 40) < 6 and seq[1].mean() < 30, (one[1].mean(), seq[1].mean())
    img = np.full((H, W, 3), 200, np.uint8)
    img[:, : W // 2] = 30                                               # dark left half, bright right half
    kw = dict(patch_center=(0.5, 0.25), patch_size=(0.5, 0.25))        # patch inside the dark half
    imgs, mask = degrade_sequence([img] * S, "low_light", 2, mode="patch", config=cfg, **kw)
    full, _ = degrade_sequence([img] * S, "low_light", 2, config=cfg)
    for im, f, m in zip(imgs, full, mask):
        assert abs(im[m].mean() - 30) < 6 and f[m].mean() < 22, (im[m].mean(), f[m].mean())
        assert np.array_equal(im[~m], img[~m])                          # outside the patch untouched


def test_low_light_gain_must_be_bool(tmp_path):
    import yaml
    cfg = low_light_cfg(gain=True)
    cfg["low_light"]["gain"] = 2.0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="gain"):
        load_config(str(p))


def test_haze_contrast_falls_and_far_is_hazier():
    std = [np.mean([im.std() for im in run("haze", s)[0]]) for s in range(MAX_SEVERITY + 1)]
    assert all(a > b for a, b in zip(std, std[1:])), std
    frames = make_frames()
    imgs, _ = run("haze", 5)
    airlight = 255 * linear_to_srgb(np.float32(load_config()["haze"]["airlight"][4]))
    diff_near = np.abs(imgs[0][:, :8].astype(float) - airlight).mean()      # depth ~1
    diff_far = np.abs(imgs[0][:, -8:].astype(float) - airlight).mean()      # depth ~10
    assert diff_far < diff_near
    assert not np.array_equal(imgs[0][0, :2], frames[0][0, :2])              # invalid depth -> still hazed


def test_haze_fallback_without_depth_is_hazier_at_top():
    frames = [np.full((H, W, 3), 30, np.uint8)] * S
    imgs, _ = degrade_sequence(frames, "haze", 5)
    col = imgs[0][:, :, 0].mean(1)                     # dark scene + bright airlight: brighter = hazier
    assert col[0] > col[-1] and np.all(np.diff(col.astype(int)) <= 0)


@pytest.mark.parametrize("name", ["gaussian_noise", "poisson_gaussian_noise", "jpeg"])
def test_error_grows_with_severity(name):
    frames = make_frames()
    err = [np.mean([np.abs(a.astype(float) - b).mean() for a, b in zip(run(name, s)[0], frames)])
           for s in range(MAX_SEVERITY + 1)]
    assert all(a < b for a, b in zip(err, err[1:])), err


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_single_frame_mode_only_changes_that_frame(name):
    frames = make_frames()
    imgs, mask = run(name, 4, mode="frame", frame=1)
    assert np.array_equal(imgs[0], frames[0]) and np.array_equal(imgs[2], frames[2])
    assert not np.array_equal(imgs[1], frames[1])
    assert mask[1].all() and not mask[0].any() and not mask[2].any()
    imgs_neg, _ = run(name, 4, mode="frame", frame=-2)                 # negative index = same frame
    assert all(np.array_equal(a, b) for a, b in zip(imgs, imgs_neg))


@pytest.mark.parametrize("name", DEGRADATIONS)
@pytest.mark.parametrize("frame", [None, 2])
def test_patch_mode_only_changes_pixels_inside_mask(name, frame):
    frames = make_frames()
    imgs, mask = run(name, 4, mode="patch", frame=frame, patch_center=(0.4, 0.6), patch_size=(0.5, 0.25))
    y0, y1, x0, x1 = patch_box((H, W), (0.4, 0.6), (0.5, 0.25))
    assert (y1 - y0, x1 - x0) == (24, 16) and mask.sum() == (S if frame is None else 1) * 24 * 16
    for i, (a, b) in enumerate(zip(imgs, frames)):
        changed = np.any(a != b, axis=-1)                                 # (H,W)
        assert not changed[~mask[i]].any()
        assert changed[mask[i]].mean() > 0.5 if mask[i].any() else not changed.any()
    # inside the patch the result equals the full-frame degradation (computed with full context).
    # low_light's gain is computed from the patch pixels, not the full frame, so compare it gain-off
    # (same darkening and noise draws); test_low_light_gain_from_degraded_frame_and_patch checks the gain.
    cfg = low_light_cfg(gain=False) if name == "low_light" else None
    imgs, _ = run(name, 4, mode="patch", frame=frame, patch_center=(0.4, 0.6), patch_size=(0.5, 0.25),
                  config=cfg)
    full, _ = run(name, 4, mode="all", config=cfg)
    for i in range(S):
        assert np.array_equal(imgs[i][mask[i]], full[i][mask[i]])


def test_patch_box_clipped_at_border():
    assert patch_box((H, W), (0.0, 1.0), 0.5) == (0, 12, 48, 64)        # quarter of the box survives
    with pytest.raises(ValueError):
        patch_box((H, W), (1.5, 0.5), 0.2)


def test_mixed_sizes_and_bad_args_rejected():
    frames = make_frames()
    with pytest.raises(ValueError):
        degrade_sequence(frames + make_frames(s=1, h=10), "jpeg", 1)
    with pytest.raises(ValueError):
        degrade_sequence([f.astype(np.float32) for f in frames], "jpeg", 1)
    with pytest.raises(ValueError):
        degrade_sequence(frames, "jpeg", 6)
    with pytest.raises(ValueError):
        degrade_sequence(frames, "fog", 1)
    with pytest.raises(ValueError):
        degrade_sequence(frames, "jpeg", 1, mode="frame")
    with pytest.raises(IndexError):
        degrade_sequence(frames, "jpeg", 1, mode="frame", frame=S)


def test_haze_depth_resized_to_image():
    small = [d[::2, ::2] for d in make_depths()]
    imgs, _ = degrade_sequence(make_frames(), "haze", 3, depths=small)
    assert imgs[0].shape == (H, W, 3)


def test_kernels_normalized_and_sized():
    for L, a in [(0.5, 0), (5, 0), (5, 37), (12.3, 90), (31, 145)]:
        k = motion_kernel(L, a)
        assert k.shape[0] % 2 == 1 and k.shape[0] >= L and np.isclose(k.sum(), 1)
    k = motion_kernel(6, 0)
    assert np.allclose(k.sum(1)[k.shape[0] // 2], 1)                      # horizontal at angle 0
    for r in [0.2, 1, 2.5, 7]:
        k = disk_kernel(r)
        assert np.isclose(k.sum(), 1) and np.allclose(k, k.T) and np.allclose(k, k[::-1])


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def test_condition_names():
    assert condition_name("dynamic", "motion_blur", 3) == "dynamic__motion_blur_3"
    assert condition_name("dynamic", "motion_blur", 0) == "dynamic"
    assert parse_condition("dynamic__poisson_gaussian_noise_5") == ("dynamic", "poisson_gaussian_noise", 5)
    assert parse_condition("dynamic") == ("dynamic", None, 0)
