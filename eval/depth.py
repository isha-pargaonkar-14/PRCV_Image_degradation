"""Depth metrics. Predictions are up to scale, so they're aligned to GT before scoring."""
import numpy as np


def align_depth(pred, gt, mask, mode="median"):
    """
    mode="median": one scale for the whole sequence (keeps multi-view consistency - default)
    mode="scale_shift": least-squares scale + shift for the whole sequence
    """
    p, g = pred[mask], gt[mask]
    if mode == "median":
        return pred * (np.median(g) / np.median(p))
    if mode == "scale_shift":
        A = np.stack([p, np.ones_like(p)], 1)
        a, b = np.linalg.lstsq(A, g, rcond=None)[0]
        return pred * a + b
    raise ValueError(mode)


def depth_metrics(pred, gt, mode="median", max_depth=None):
    """pred, gt: (N, H, W) at the same resolution. gt == 0 means invalid."""
    mask = (gt > 0) & np.isfinite(pred) & (pred > 0)
    if max_depth is not None:
        mask &= gt < max_depth
    if mask.sum() == 0:
        return {"AbsRel": np.nan, "delta<1.25": np.nan, "RMSE": np.nan, "valid_frac": 0.0}
    pa = align_depth(pred, gt, mask, mode)
    p, g = pa[mask], gt[mask]
    ratio = np.maximum(p / g, g / p)
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "delta<1.25": float(np.mean(ratio < 1.25)),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "valid_frac": float(mask.mean()),
    }


def per_frame_abs_rel(pred, gt, mode="median"):
    """AbsRel per frame (after sequence-level alignment) - shows which frames a degradation hurts."""
    mask = (gt > 0) & (pred > 0)
    pa = align_depth(pred, gt, mask, mode)
    out = []
    for i in range(len(gt)):
        m = mask[i]
        out.append(float(np.mean(np.abs(pa[i][m] - gt[i][m]) / gt[i][m])) if m.any() else np.nan)
    return np.array(out)
