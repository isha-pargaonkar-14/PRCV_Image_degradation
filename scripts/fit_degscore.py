"""
Fit the degradation score (degscore/scorer.py) on TRAIN-partition pixels, then tune the correction threshold tau
of each motion-mask spec. Held-out scenes and unseen degradation types (smoke, haze) are never read. No GPU.

1. Fit: up to --pixels_per_class pixels of each label per labelled sequence (degscore/data.py: degraded
   capture / region = 1, clean = 0; clean Sintel / TUM are negatives too, so moving content is not learned as
   "degraded"), then every variant (scorer.variant_names: full, rule, -<cue>, only_<cue>). In-sample AUROC per
   variant -> results/degscore_fit.csv.
2. Tune (--specs, default vggt4d:dyn_mask_stage1 easi3r:dynamic_mask_easi3r): for each tau of a grid, pooled
   over the train sequences,
       static_fpr       flagged / pixels on degraded STATIC sequences (RealX3D degraded captures + synthetic
                        whole-sequence / frame / patch), every flagged pixel being a false positive
       sintel_miss      1 - flagged GT-dynamic / GT-dynamic pixels on Sintel (clean + degraded), GT from
                        data/sintel_masks.py (--epe_thresh)
   after correct_mask(mask, deg, tau). tau = the one with the largest static_fpr reduction whose sintel_miss
   rises by at most --miss_budget over the uncorrected mask (tau = 1 = no correction if none qualifies, or if
   there are no Sintel sequences: then the result is marked unconstrained and a warning printed). Every
   variant gets its own tau (needed for the ablations) -> model file "tau"; the curves -> results/degscore_tau.csv.
   Without Sintel GT there is no check against real motion, so tau must also leave at most --clean_budget of
   CLEAN training pixels above it (clean_above column): a variant that cannot tell degraded from clean pixels
   (constant score) then removes nothing instead of every flag.

Usage (from repo root, after run/cache_degscore.py):
    python -m scripts.fit_degscore --paths configs/paths_isha.yaml
    python -m scripts.fit_degscore --paths configs/paths_isha.yaml --combine rule --miss_budget 0.01
    python -m scripts.fit_degscore --paths configs/paths_isha.yaml --skip_fit        # re-tune only
Output: <cache_root>/results/degscore_model.json, degscore_fit.csv, degscore_tau.csv
"""
import argparse
import os
import sys
import types

import numpy as np
import yaml

from degscore.cues import CUES, DEFAULT_WINDOW
from degscore.data import DATASETS, item_labels, labelled_sequences, load_cues, sample_pixels
from degscore.scorer import DegradationScorer, load_model, save_model, save_tau, variant_names, variant_spec

DEFAULT_SPECS = ("vggt4d:dyn_mask_stage1", "easi3r:dynamic_mask_easi3r")
TAU_GRID = tuple(np.round(np.r_[np.linspace(0.05, 0.95, 19), 0.98, 0.99, 0.995, 1.0], 3))   # rule: near 1
STATIC_SOURCES = ("realx3d", "synthetic_static")
N_BINS = 1000


# ----------------------------------------------------------------------------- fit
def collect_pixels(cache_root, items, n, seed):
    rng = np.random.default_rng(seed)
    feats, labels, used = {}, [], 0
    for it in items:
        cues = load_cues(it["path"])
        if not cues:
            continue
        try:
            lab = item_labels(it, next(iter(cues.values())).shape)
        except (FileNotFoundError, ValueError) as e:
            print(f"  {it['dataset']} {it['name']}: {e}")
            continue
        f, y = sample_pixels(cues, lab, n, rng)
        for c in CUES:
            feats.setdefault(c, []).append(f.get(c, np.full(len(y), np.nan, np.float32)))
        labels.append(y)
        used += 1
    if not labels:
        return None, None, 0
    return {c: np.concatenate(v) for c, v in feats.items()}, np.concatenate(labels), used


def fit_variants(feats, y, combine, cues, l2):
    from eval.mask import auroc
    variants, rows = {}, []
    present = [c for c in cues if np.isfinite(feats[c]).any()]
    for name in variant_names(present):
        comb, cs = variant_spec(name, present, combine)
        ok = np.isfinite(np.stack([feats[c] for c in cs], 1)).all(1)
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            continue
        s = DegradationScorer.fit({c: feats[c][ok] for c in cs}, y[ok], comb, cs, l2=l2)
        variants[name] = s
        score = s.score_features(np.stack([feats[c][ok] for c in cs], 1))
        rows.append({"variant": name, "combine": comb, "cues": " ".join(cs), "n_pixels": int(ok.sum()),
                     "frac_degraded": float(y[ok].mean()), "train_auroc": auroc(score, y[ok]),
                     **({f"w_{c}": w for c, w in zip(cs, s.params["w"])} if comb == "logreg" else {})})
    return variants, rows


# ----------------------------------------------------------------------------- tune
def spec_cache(cache_root, model, item):
    return os.path.join(cache_root, model, item["dataset"], item["name"] + ".npz")


def sintel_gt(cfg, path, shape, epe_thresh, no_occlusions):
    from eval.run_mask_eval import gt_for_cache
    a = types.SimpleNamespace(epe_thresh=epe_thresh, no_occlusions=no_occlusions, score_key="dyn_mask_stage1")
    with np.load(path, allow_pickle=False) as z:
        return gt_for_cache(z, "sintel", cfg, a, shape=shape)


class Curves:
    """Histograms of the degradation score over flagged pixels -> pooled counts after correction at any tau."""

    def __init__(self):
        self.static_flag = np.zeros(N_BINS + 1)
        self.static_n = 0
        self.dyn_flag = np.zeros(N_BINS + 1)
        self.dyn_n = 0
        self.clean = np.zeros(N_BINS + 2)
        self.n_static = self.n_sintel = 0

    @staticmethod
    def hist(deg):
        b = np.clip((np.nan_to_num(np.ravel(deg), nan=-1.0) * N_BINS).astype(int), -1, N_BINS)
        return np.bincount(b + 1, minlength=N_BINS + 2)[:N_BINS + 2]

    def kept(self, h, tau):
        """flagged pixels with deg <= tau (NaN deg = kept)."""
        k = int(np.floor(tau * N_BINS + 1e-9))
        return h[:k + 2].sum() if tau < 1 else h.sum()

    def add_static(self, flag, deg):
        self.static_flag = self._acc(self.static_flag, self.hist(deg[flag]))
        self.static_n += flag.size
        self.n_static += 1

    def add_clean(self, deg):
        self.clean = self._acc(self.clean, self.hist(deg))

    def add_dynamic(self, flag, deg, dyn, valid):
        sel = flag & dyn & valid
        self.dyn_flag = self._acc(self.dyn_flag, self.hist(deg[sel]))
        self.dyn_n += int((dyn & valid).sum())
        self.n_sintel += 1

    @staticmethod
    def _acc(a, h):
        if len(a) != len(h):
            a = np.zeros(len(h))
        return a + h

    def rows(self, grid):
        out = []
        for t in grid:
            fpr = self.kept(self.static_flag, t) / self.static_n if self.static_n else np.nan
            miss = 1 - self.kept(self.dyn_flag, t) / self.dyn_n if self.dyn_n else np.nan
            n_clean = self.clean[1:].sum()                  # NaN scores (bin 0) are never removed
            above = 1 - self.kept(self.clean, t) / self.clean.sum() if n_clean else np.nan
            out.append({"tau": float(t), "static_fpr": float(fpr), "sintel_miss": float(miss),
                        "clean_above": float(above)})
        return out


def choose_tau(rows, budget, clean_budget):
    base = rows[-1]                                     # tau = 1: the uncorrected mask
    if not np.isfinite(base["static_fpr"]):
        return 1.0, "no static sequences"
    if np.isfinite(base["sintel_miss"]):
        ok = [r for r in rows if r["sintel_miss"] - base["sintel_miss"] <= budget + 1e-12]
        note = "miss budget"
    else:
        ok = [r for r in rows if np.isfinite(r["clean_above"]) and r["clean_above"] <= clean_budget + 1e-12]
        note = "no Sintel GT: clean-pixel budget only"
    ok = ok or [base]
    best = min(ok, key=lambda r: (r["static_fpr"], -r["tau"]))
    return best["tau"], note


def tune(cfg, items, model_doc, specs, args):
    from scripts.degradation_study import Spec, load_thresholds
    root = cfg["cache_root"]
    th = load_thresholds(root)
    scorers = model_doc["scorers"]
    curves = {(v, s): Curves() for v in scorers for s in specs}
    for text in specs:
        spec = Spec(text, cfg, th)
        if spec.skip:
            print(f"  spec {spec.name}: skipped ({spec.skip})")
            continue
        n = 0
        for it in items:
            is_static = it["source"] in STATIC_SOURCES and it["label"] != 0
            is_sintel = it["dataset"] == "sintel"
            if it["label"] == 0 and not is_sintel:          # clean captures: the clean-pixel budget
                cues = load_cues(it["path"])
                for v, sc in scorers.items():
                    try:
                        curves[(v, text)].add_clean(sc.score(cues))
                    except KeyError:
                        pass
                continue
            if not (is_static or is_sintel):
                continue
            p = spec_cache(root, spec.model, it)
            if not os.path.exists(p):
                continue
            try:
                _, flag = spec.load(p)
                if flag is None:
                    print(f"  spec {spec.name}: no threshold; not tuned")
                    break
                cues = load_cues(it["path"])
                gt = sintel_gt(cfg, p, flag.shape, args.epe_thresh, args.no_occlusions) if is_sintel else None
            except (KeyError, ValueError, FileNotFoundError) as e:
                print(f"  tune {spec.name} {it['dataset']}/{it['name']}: {e}")
                continue
            for v, sc in scorers.items():
                deg = sc.score(cues)
                if deg.shape != flag.shape:
                    print(f"  tune {spec.name} {it['name']}: cues {deg.shape} vs mask {flag.shape}")
                    break
                if is_static:
                    curves[(v, text)].add_static(flag, deg)
                else:
                    curves[(v, text)].add_dynamic(flag, deg, gt[0], gt[1])
            n += 1
        print(f"  spec {text}: {n} train sequences")
    tau, rows = {}, []
    for (v, s), c in curves.items():
        if not c.n_static:
            continue
        r = c.rows(TAU_GRID)
        t, note = choose_tau(r, args.miss_budget, args.clean_budget)
        tau.setdefault(v, {})[s] = t
        base = r[-1]
        chosen = next(x for x in r if x["tau"] == t)
        for x in r:
            rows.append({"variant": v, "spec": s, **x, "chosen": x["tau"] == t, "n_static_seqs": c.n_static,
                         "n_sintel_seqs": c.n_sintel})
        if v == "full":
            print(f"  {s:32s} tau={t:.2f} ({note}): static FPR {base['static_fpr']:.4f} -> "
                  f"{chosen['static_fpr']:.4f}, Sintel miss {base['sintel_miss']:.4f} -> {chosen['sintel_miss']:.4f}")
        if note.startswith("no Sintel") and v == "full":
            print(f"  WARNING {s}: no Sintel sequences with GT in the train partition, tau is not checked "
                  f"against real motion (only --clean_budget {args.clean_budget})")
    return tau, rows


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Fit the degradation score and tune the correction threshold.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--combine", default="logreg", choices=("logreg", "rule"), help="the 'full' variant")
    ap.add_argument("--pixels_per_class", type=int, default=2000, help="per sequence and label")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS))
    ap.add_argument("--miss_budget", type=float, default=0.02, help="max rise of the Sintel miss rate")
    ap.add_argument("--clean_budget", type=float, default=0.05,
                    help="without Sintel GT: max fraction of clean pixels scoring above tau")
    ap.add_argument("--epe_thresh", type=float, default=None, help="sintel GT (default data.sintel_masks)")
    ap.add_argument("--no_occlusions", action="store_true")
    ap.add_argument("--skip_fit", action="store_true", help="keep the fitted model, re-tune tau")
    ap.add_argument("--skip_tune", action="store_true")
    return ap


def main(argv=None):
    from scripts.degradation_study import write_csv
    args = build_parser().parse_args(argv)
    if args.epe_thresh is None:
        from data.sintel_masks import DEFAULT_EPE_THRESH
        args.epe_thresh = DEFAULT_EPE_THRESH
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    root = cfg["cache_root"]
    items = labelled_sequences(root, args.datasets, partitions=("train",), include_unseen=False)
    by = {}
    for it in items:
        by[it["source"]] = by.get(it["source"], 0) + 1
    print(f"train sequences with cues: {len(items)} {by or ''}")
    if not items:
        print("  none: run python -m run.cache_degscore first (and freeze the split)")
        return None
    res = os.path.join(root, "results")
    if not args.skip_fit:
        feats, y, used = collect_pixels(root, items, args.pixels_per_class, args.seed)
        if feats is None or len(np.unique(y)) < 2:
            print("  need both degraded and clean training pixels")
            return None
        variants, rows = fit_variants(feats, y, args.combine, CUES, args.l2)
        windows = set()
        for it in items[:50]:
            with np.load(it["path"], allow_pickle=False) as z:
                windows.add(int(z["window"]) if "window" in z.files else DEFAULT_WINDOW)
        fit_info = {"n_sequences": used, "n_pixels": int(len(y)), "frac_degraded": float(y.mean()),
                    "sources": by, "datasets": args.datasets, "pixels_per_class": args.pixels_per_class,
                    "seed": args.seed, "l2": args.l2, "combine": args.combine}
        p = save_model(root, variants, sorted(windows)[0], fit_info)
        write_csv(rows, os.path.join(res, "degscore_fit.csv"))
        print(f"  -> {p}")
        full = next((r for r in rows if r["variant"] == "full"), None)
        if full:
            print(f"  full ({full['combine']}): train AUROC {full['train_auroc']:.3f} on {full['n_pixels']} pixels")
    if args.skip_tune:
        return load_model(root)
    doc = load_model(root)
    tau, rows = tune(cfg, items, doc, args.specs, args)
    if rows:
        write_csv(rows, os.path.join(res, "degscore_tau.csv"))
        save_tau(root, tau)
    return load_model(root)


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
