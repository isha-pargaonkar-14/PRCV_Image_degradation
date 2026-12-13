"""Point-cloud metrics against the laser scan: accuracy, completeness, Chamfer distance."""
import numpy as np
from scipy.spatial import cKDTree


def transform_points(P, M):
    return P @ M[:3, :3].T + M[:3, 3]


def filter_by_confidence(points, conf, keep_percent=50.0, max_points=300_000, seed=0):
    """points (N, H, W, 3), conf (N, H, W) -> (M, 3) keeping the top `keep_percent`% most confident."""
    P = points.reshape(-1, 3).astype(np.float64)
    c = conf.reshape(-1)
    ok = np.isfinite(P).all(1)
    P, c = P[ok], c[ok]
    P = P[c >= np.percentile(c, 100 - keep_percent)]
    if len(P) > max_points:
        P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
    return P


def geometry_metrics(pred_pts, gt_pts, threshold=None):
    """
    pred_pts, gt_pts: (M, 3), (K, 3) in the SAME frame and units.
    Accuracy: mean distance pred -> nearest GT (lower = fewer floaters/errors).
    Completeness: mean distance GT -> nearest pred (lower = more of the scene covered).
    Chamfer: mean of the two. With a threshold, also precision/recall/F-score.
    """
    d_acc, _ = cKDTree(gt_pts).query(pred_pts, workers=-1)
    d_comp, _ = cKDTree(pred_pts).query(gt_pts, workers=-1)
    out = {
        "Accuracy": float(d_acc.mean()),
        "Completeness": float(d_comp.mean()),
        "Chamfer": float((d_acc.mean() + d_comp.mean()) / 2),
    }
    if threshold is not None:
        prec, rec = float(np.mean(d_acc < threshold)), float(np.mean(d_comp < threshold))
        out.update({"Precision": prec, "Recall": rec,
                    "F-score": 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0})
    return out
