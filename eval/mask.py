"""
Motion-mask metrics: predicted dynamic mask vs. GT dynamic mask, per frame and per sequence.

Usage:
    from eval.mask import mask_metrics
    per_frame, per_seq = mask_metrics(dynamic_score, gt_dynamic, valid=gt_valid, thresh=0.5)

Inputs are (S, H, W) at VGGT's resolution. `pred` is either a float dynamic score (binarised as
score > thresh, the same rule eval/run_realx3d_eval.py uses for --dyn_thresh) or a bool mask (used
as is). `valid` (optional, bool) excludes pixels with no GT (invalid depth, occlusions, ...).

Metrics (dynamic = positive class; counts over valid pixels only):
    iou       = TP / (TP + FP + FN)     undefined if GT and prediction are both empty
    fpr       = FP / (FP + TN)          fraction of GT-static pixels predicted dynamic;
                                        undefined if there are no GT-static pixels
    miss_rate = FN / (TP + FN)          fraction of GT-dynamic pixels predicted static;
                                        undefined if there are no GT-dynamic pixels
Undefined values are NaN, never 0. Per sequence we report both the pooled value (counts summed
over all frames) and *_frame_mean (mean over the frames where the metric is defined), plus
n_frames_<metric> = how many frames that mean is over.

Threshold-free metrics (float scores only; binary masks have no ranking):
    from eval.mask import ranking_metrics, RankPool
    ap, auroc = ranking_metrics(scores, labels)          # 1-D arrays of valid pixels
    ap        average precision, dynamic = positive class: sum over distinct score thresholds (high to
              low) of (recall_k - recall_{k-1}) * precision_k (step-wise, no interpolation; the same
              definition as sklearn.metrics.average_precision_score). Chance level = GT-dynamic fraction.
    auroc     area under the ROC curve (FPR vs TPR), trapezoids over the distinct thresholds, so tied
              scores count 1/2 (= Mann-Whitney U / (n_pos * n_neg)). Chance level = 0.5.
    Both NaN when undefined: AP needs a GT-dynamic pixel, AUROC needs both classes.
    rank_inputs(...) picks the valid, finite pixels of one sequence and subsamples them uniformly
    (seeded) above max_pixels; RankPool keeps a fixed-fraction uniform sample of every sequence for
    the pooled AP / AUROC, so memory grows with pool_frac, not with the number of sequences.
"""
import numpy as np

METRICS = ("iou", "fpr", "miss_rate")
COUNTS = ("n_valid", "n_gt_dyn", "n_gt_static", "n_pred_dyn", "tp", "fp", "fn", "tn")


def binarize(pred, thresh=0.5):
    """(S, H, W) score or bool -> (S, H, W) bool. Scores are dynamic where score > thresh."""
    pred = np.asarray(pred)
    if pred.dtype == bool:
        return pred
    return pred > thresh


def _ratio(num, den):
    """Elementwise num / den with NaN where den == 0 (works on scalars and arrays)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def confusion_counts(pred, gt, valid=None, thresh=0.5):
    """Per-frame confusion counts. pred (S,H,W) score/bool, gt (S,H,W) bool, valid (S,H,W) bool.
    Returns {name: (S,) int64} for every name in COUNTS."""
    p = binarize(pred, thresh)
    g = np.asarray(gt).astype(bool)
    if p.shape != g.shape:
        raise ValueError(f"pred {p.shape} and gt {g.shape} must have the same (S, H, W) shape")
    v = np.ones_like(g) if valid is None else np.asarray(valid).astype(bool)
    if v.shape != g.shape:
        raise ValueError(f"valid {v.shape} must match gt {g.shape}")
    if g.ndim == 2:                              # a single (H, W) frame -> (1, H, W)
        p, g, v = p[None], g[None], v[None]

    def count(m):                                # (S, H, W) bool -> (S,)
        return (m & v).reshape(len(m), -1).sum(1).astype(np.int64)

    tp, fp, fn, tn = count(p & g), count(p & ~g), count(~p & g), count(~p & ~g)
    return {"n_valid": tp + fp + fn + tn, "n_gt_dyn": tp + fn, "n_gt_static": fp + tn,
            "n_pred_dyn": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_counts(c):
    """{count: array} -> {iou, fpr, miss_rate}: arrays (or scalars) with NaN where undefined."""
    return {"iou": _ratio(c["tp"], c["tp"] + c["fp"] + c["fn"]),
            "fpr": _ratio(c["fp"], c["fp"] + c["tn"]),
            "miss_rate": _ratio(c["fn"], c["tp"] + c["fn"])}


def mask_metrics(pred, gt, valid=None, thresh=0.5):
    """
    pred (S,H,W) dynamic score or bool mask, gt (S,H,W) bool GT-dynamic, valid (S,H,W) bool or None.
    Returns (per_frame, per_sequence):
        per_frame    : {name: (S,) array} for COUNTS (int) and METRICS (float, NaN = undefined)
        per_sequence : {name: float/int}  pooled COUNTS and METRICS, plus <metric>_frame_mean and
                       n_frames_<metric> for each metric
    """
    return summarize_counts(confusion_counts(pred, gt, valid, thresh))


def summarize_counts(c):
    """Per-frame counts {name: (S,) int} (confusion_counts, or one column of threshold_counts) ->
    (per_frame, per_sequence) exactly as mask_metrics returns them."""
    c = {k: np.asarray(v, np.int64) for k, v in c.items()}
    per_frame = {**c, **metrics_from_counts(c)}

    pooled = {k: int(v.sum()) for k, v in c.items()}
    per_seq = {"n_frames": int(len(c["tp"])), **pooled,
               **{k: float(v) for k, v in metrics_from_counts(pooled).items()}}
    for m in METRICS:
        vals = per_frame[m]
        ok = np.isfinite(vals)
        per_seq[f"{m}_frame_mean"] = float(vals[ok].mean()) if ok.any() else float("nan")
        per_seq[f"n_frames_{m}"] = int(ok.sum())
    return per_frame, per_seq


def threshold_counts(score, gt, valid, thresholds):
    """Confusion counts of `score > t` for many thresholds at once, per frame, in one pass.

    score (S,H,W) float, gt / valid (S,H,W) bool, thresholds (K,) increasing.
    Returns {name: (S, K) int64} for every name in COUNTS; column k equals
    confusion_counts(score, gt, valid, thresholds[k]) (NaN scores count as static, like binarize)."""
    t = np.asarray(thresholds, np.float64)
    if t.ndim != 1 or np.any(np.diff(t) <= 0):
        raise ValueError("thresholds must be 1-D and strictly increasing")
    score, g = np.asarray(score), np.asarray(gt, bool)
    v = np.ones_like(g) if valid is None else np.asarray(valid, bool)
    S, K = len(score), len(t)
    out = {k: np.zeros((S, K), np.int64) for k in ("tp", "fp", "n_gt_dyn", "n_gt_static")}
    for i in range(S):                                    # one frame at a time: small temporaries
        s_i = score[i].astype(np.float64)
        for cls, m in (("dyn", g[i] & v[i]), ("static", ~g[i] & v[i])):
            x = s_i[m]
            idx = np.searchsorted(t, x, side="left")      # = number of thresholds strictly below x
            idx[np.isnan(x)] = 0                          # NaN > t is False for every t
            b = np.bincount(idx, minlength=K + 1)
            above = b[::-1].cumsum()[::-1]                # above[j] = #pixels with idx >= j
            out["tp" if cls == "dyn" else "fp"][i] = above[1:]    # score > t[k]  <=>  idx >= k + 1
            out["n_gt_" + cls][i] = len(x)
    tp, fp = out["tp"], out["fp"]
    fn, tn = out["n_gt_dyn"] - tp, out["n_gt_static"] - fp
    return {"n_valid": out["n_gt_dyn"] + out["n_gt_static"], "n_gt_dyn": out["n_gt_dyn"],
            "n_gt_static": out["n_gt_static"], "n_pred_dyn": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ----------------------------------------------------------------------------- threshold-free metrics
RANK_METRICS = ("ap", "auroc")


def _ranking_counts(scores, labels):
    """-> (tps, fps): cumulative positives / negatives above each distinct score, high to low."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels, bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} differ")
    order = np.argsort(-scores.astype(np.float64), kind="mergesort")
    s, y = scores[order], labels[order]
    del order
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]      # last index of each run of equal scores
    tps = np.cumsum(y, dtype=np.int64)[last]
    fps = (last + 1) - tps
    return tps, fps


def average_precision(scores, labels):
    """AP of dynamic (label True) vs static over 1-D scores; NaN without positives. See module doc."""
    if len(np.asarray(scores).ravel()) == 0:
        return float("nan")
    tps, fps = _ranking_counts(scores, labels)
    n_pos = tps[-1]
    if n_pos == 0:
        return float("nan")
    precision = tps / (tps + fps)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def auroc(scores, labels):
    """Area under the ROC curve; ties count 1/2; NaN unless both classes are present."""
    if len(np.asarray(scores).ravel()) == 0:
        return float("nan")
    tps, fps = _ranking_counts(scores, labels)
    n_pos, n_neg = tps[-1], fps[-1]
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def ranking_metrics(scores, labels):
    """-> (ap, auroc) for 1-D scores / bool labels."""
    return average_precision(scores, labels), auroc(scores, labels)


def rank_inputs(score, gt, valid=None, max_pixels=None, rng=None):
    """(S,H,W) float score, gt, valid -> (scores float32 1-D, labels bool 1-D, n_valid, sampled).

    Keeps valid pixels with a finite score. If more than max_pixels remain, keeps a uniform random
    subset of about max_pixels (Bernoulli, rng = np.random.default_rng(0) unless given)."""
    score = np.asarray(score)
    keep = np.isfinite(score)
    if valid is not None:
        keep &= np.asarray(valid, bool)
    n = int(keep.sum())
    sampled = bool(max_pixels is not None and n > max_pixels)
    if sampled:
        rng = rng if rng is not None else np.random.default_rng(0)
        idx = np.flatnonzero(keep)
        idx = idx[rng.random(len(idx)) < max_pixels / n]
        return (score.reshape(-1)[idx].astype(np.float32), np.asarray(gt, bool).reshape(-1)[idx], n, True)
    return score[keep].astype(np.float32), np.asarray(gt, bool)[keep], n, False


class RankPool:
    """Uniform sample of pixels across many sequences, for pooled AP / AUROC in bounded memory.

        pool = RankPool(frac=0.02, seed=0)
        pool.add(scores_1d, labels_1d, group=("train", False))    # once per sequence (all valid pixels)
        pool.metrics()                                            # -> (ap, auroc, n) over every group
        pool.metrics(lambda g: g[0] == "train")                   # ... over the selected groups

    Each pixel is kept with probability frac (independently of its sequence), so the sample is an
    unbiased, pixel-weighted subsample of the pooled set, like the pooled counts in mask_metrics.
    """

    def __init__(self, frac=0.02, seed=0):
        if not 0 < frac <= 1:
            raise ValueError(f"pool frac must be in (0, 1], got {frac}")
        self.frac = float(frac)
        self.rng = np.random.default_rng(seed)
        self.parts = []                                          # [(group, scores f32, labels bool)]

    def add(self, scores, labels, group=None):
        scores = np.asarray(scores, np.float32).ravel()
        labels = np.asarray(labels, bool).ravel()
        if self.frac < 1:
            keep = self.rng.random(len(scores)) < self.frac
            scores, labels = scores[keep], labels[keep]
        self.parts.append((group, scores.copy(), labels.copy()))   # copies: never keep views of big arrays

    @property
    def n(self):
        return sum(len(s) for _, s, _ in self.parts)

    @property
    def nbytes(self):
        return sum(s.nbytes + y.nbytes for _, s, y in self.parts)

    def metrics(self, select=None):
        parts = [(s, y) for g, s, y in self.parts if select is None or select(g)]
        if not parts:
            return float("nan"), float("nan"), 0
        s = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        ap, au = ranking_metrics(s, y)
        return ap, au, int(len(s))
