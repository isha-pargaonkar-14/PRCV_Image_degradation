"""
Degradation score: per-pixel P(degraded) from the image cues (degscore/cues.py), fitted on train-partition
pixels whose label is known (degraded capture / region = 1, clean capture / region = 0; degscore/data.py).

Combinations (--combine):
    logreg   logistic regression on the standardised cues, class-balanced, L2 (Newton / IRLS, numpy only)
    rule     no learning beyond the clean pixels' distribution: each cue -> the fraction of CLEAN training
             pixels strictly below it (so 0.99 = more extreme than 99 % of clean pixels; ties are not extreme),
             score = max over cues. Every cue is
             oriented higher = more degraded (cues.py), so the max is meaningful.

Variants (cue ablations): "full" (every cue, --combine), "rule" (every cue, rule), "-<cue>" (all but one),
"only_<cue>" (one cue, logreg). A fitted model file holds every variant:
    <cache_root>/results/degscore_model.json
    {"version": 1, "default": "full", "window": 15, "variants": {name: {"combine", "cues", ...params}},
     "tau": {variant: {spec: threshold}}, "fit": {...training summary}}
"""
import json
import os

import numpy as np

from degscore.cues import CUES

MODEL_FILE = "degscore_model.json"
VERSION = 1
N_QUANTILES = 1001


def variant_names(cues=CUES):
    return ["full", "rule"] + [f"-{c}" for c in cues] + [f"only_{c}" for c in cues]


def variant_spec(name, cues=CUES, combine="logreg"):
    """-> (combine, cue list) of a variant name."""
    if name == "full":
        return combine, list(cues)
    if name == "rule":
        return "rule", list(cues)
    if name.startswith("-") and name[1:] in cues:
        return combine, [c for c in cues if c != name[1:]]
    if name.startswith("only_") and name[5:] in cues:
        return "logreg", [name[5:]]
    raise ValueError(f"unknown variant {name!r}")


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def fit_logreg(X, y, l2=1e-3, n_iter=50, tol=1e-8):
    """Class-balanced L2 logistic regression by Newton steps. X (n, k) standardised, y (n,) bool.
    -> (w (k,), b)."""
    n, k = X.shape
    y = y.astype(np.float64)
    pos = max(y.sum(), 1.0)
    neg = max(n - y.sum(), 1.0)
    sw = np.where(y > 0, n / (2 * pos), n / (2 * neg))
    A = np.c_[X.astype(np.float64), np.ones(n)]
    theta = np.zeros(k + 1)
    reg = np.r_[np.full(k, l2), 0.0] * n
    for _ in range(n_iter):
        p = sigmoid(A @ theta)
        g = A.T @ (sw * (p - y)) + reg * theta
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + np.diag(reg + 1e-9)
        step = np.linalg.solve(H, g)
        theta -= step
        if np.abs(step).max() < tol:
            break
    return theta[:k], float(theta[k])


class DegradationScorer:
    """One fitted variant. score(cues) -> (S,H,W) float32 in [0,1]."""

    def __init__(self, combine, cues, params):
        self.combine, self.cues, self.params = combine, list(cues), params

    # ---- fitting ----
    @classmethod
    def fit(cls, feats, y, combine, cues, l2=1e-3):
        """feats {cue: (n,) float}, y (n,) bool."""
        X = np.stack([np.asarray(feats[c], np.float64) for c in cues], 1)
        ok = np.isfinite(X).all(1)
        X, y = X[ok], np.asarray(y, bool)[ok]
        if combine == "logreg":
            mu, sd = X.mean(0), X.std(0) + 1e-8
            w, b = fit_logreg((X - mu) / sd, y, l2=l2)
            params = {"mean": mu.tolist(), "std": sd.tolist(), "w": w.tolist(), "b": b}
        elif combine == "rule":
            clean = X[~y]
            if not len(clean):
                raise ValueError("rule combination needs clean (label 0) pixels")
            q = np.linspace(0, 1, N_QUANTILES)
            params = {"quantiles": np.quantile(clean, q, axis=0).T.tolist()}
        else:
            raise ValueError(f"unknown combine {combine!r}")
        return cls(combine, cues, params)

    # ---- scoring ----
    def score_features(self, X):
        """X (n, k) in self.cues order -> (n,) float32."""
        X = np.asarray(X, np.float64)
        if self.combine == "logreg":
            Z = (X - np.asarray(self.params["mean"])) / np.asarray(self.params["std"])
            return sigmoid(Z @ np.asarray(self.params["w"]) + self.params["b"]).astype(np.float32)
        # fraction of clean pixels strictly below x (step function on the stored quantiles): a value tied with
        # the clean pixels (e.g. a cue that is 0 on almost every clean pixel) is not "extreme"
        cdf = [np.searchsorted(np.asarray(qs), X[:, j], side="left") / (N_QUANTILES - 1)
               for j, qs in enumerate(self.params["quantiles"])]
        return np.clip(np.max(np.stack(cdf, 1), 1), 0, 1).astype(np.float32)

    def score(self, cues):
        """cues {cue: (S,H,W)} -> (S,H,W) float32; NaN cues give NaN."""
        missing = [c for c in self.cues if c not in cues]
        if missing:
            raise KeyError(f"cue file lacks {missing}")
        shape = np.shape(cues[self.cues[0]])
        X = np.stack([np.asarray(cues[c], np.float32).ravel() for c in self.cues], 1)
        out = np.full(len(X), np.nan, np.float32)
        ok = np.isfinite(X).all(1)
        out[ok] = self.score_features(X[ok])
        return out.reshape(shape)

    def to_dict(self):
        return {"combine": self.combine, "cues": self.cues, **self.params}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        return cls(d.pop("combine"), d.pop("cues"), d)


# ----------------------------------------------------------------------------- model file
def model_path(cache_root):
    return os.path.join(cache_root, "results", MODEL_FILE)


def save_model(cache_root, variants, window, fit_info, tau=None, default="full"):
    p = model_path(cache_root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    doc = {"version": VERSION, "default": default, "window": window,
           "variants": {k: v.to_dict() for k, v in variants.items()}, "tau": tau or {}, "fit": fit_info}
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    return p


def load_model(cache_root):
    p = model_path(cache_root)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no fitted degradation score {p} (python -m scripts.fit_degscore)")
    with open(p) as fh:
        doc = json.load(fh)
    doc["scorers"] = {k: DegradationScorer.from_dict(v) for k, v in doc["variants"].items()}
    return doc


def save_tau(cache_root, tau):
    """Merge tuned thresholds {variant: {spec: t}} into the model file."""
    p = model_path(cache_root)
    with open(p) as fh:
        doc = json.load(fh)
    for v, d in tau.items():
        doc.setdefault("tau", {}).setdefault(v, {}).update(d)
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    return p
