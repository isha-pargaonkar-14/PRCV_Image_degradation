"""
Where the degradation cues live, which pixels are known to be degraded, and the mask correction.

Cue files (run/cache_degscore.py), one per cached sequence, on VGGT's grid:
    <cache_root>/degscore/<dataset>/<sequence>.npz     cue_<name> (S,H,W) float16, frame_names, source_cache,
                                                       window, cues_version
    dataset: realx3d | realx3d_synth | sintel | tum; <sequence> = the cache name of the source model.

Labelled sequences (labelled_sequences): pixel label 1 = degraded, 0 = clean, from how the frames were made:
    realx3d         <cond>__<scene>__train = real degraded capture (every pixel 1); __val = its clean capture (0).
                    The "dynamic" condition (real moving objects) is skipped.
    realx3d_synth   <scene>__static__<type>_<s>[__frame<k> | __patch]: whole-sequence mode = 1 everywhere;
                    frame / patch modes = the degraded region (degrade_mask.npz mask_vggt) only.
    sintel / tum    clean <scene> = 0; <scene>__dynamic__<type>_<s>[__mode] as above (data/degraded.py).
Each item carries source (realx3d | synthetic_static | dynamic_clean | dynamic_degraded), type (degradation
family; real conditions through scripts.confusion_degradation.REAL_TYPES), severity, mode, scene, partition
(configs/splits.yaml) and unseen (a held-out degradation type).

Correction: correct_mask(mask, deg, tau) un-flags the pixels whose degradation score is above tau, i.e. a
"moving" pixel the image cues explain as degradation is treated as static.
"""
import glob
import os

import numpy as np

CUE_DIR = "degscore"
CUE_PREFIX = "cue_"
CUES_VERSION = 1
DATASETS = ("realx3d", "realx3d_synth", "sintel", "tum")
SOURCES = ("realx3d", "synthetic_static", "dynamic_clean", "dynamic_degraded")


def cue_path(cache_root, dataset, name):
    return os.path.join(cache_root, CUE_DIR, dataset, name + ".npz")


def cue_files(cache_root, dataset):
    return sorted(glob.glob(os.path.join(cache_root, CUE_DIR, dataset, "*.npz")))


def load_cues(path):
    with np.load(path, allow_pickle=False) as z:
        return {k[len(CUE_PREFIX):]: z[k].astype(np.float32) for k in z.files if k.startswith(CUE_PREFIX)}


def split_dataset(dataset):
    """Dataset whose partition lists apply (the synthetic static scenes are RealX3D scenes)."""
    return "realx3d" if dataset == "realx3d_synth" else dataset


# ----------------------------------------------------------------------------- labels
def parse_item(cache_root, dataset, name):
    """-> label item dict, or None for a sequence without a degradation label (RealX3D 'dynamic')."""
    from data.degraded import condition_dir, split_sequence_name
    from data.splits import is_unseen_degradation, partition
    item = {"dataset": dataset, "name": name, "path": cue_path(cache_root, dataset, name), "region_file": None}
    if dataset == "realx3d":
        from data.static_synth import NOT_STATIC
        from scripts.confusion_degradation import REAL_TYPES
        parts = name.split("__")
        if len(parts) != 3:
            return None
        cond, scene, split = parts
        if cond in NOT_STATIC or cond not in REAL_TYPES:
            return None
        typ, sev = REAL_TYPES[cond]
        deg = split == "train"
        item.update(source="realx3d", condition=cond if deg else f"{cond}_clean", scene=scene, mode="all",
                    type=typ if deg else "clean", severity=sev if deg else 0, label=1 if deg else 0,
                    unseen=bool(deg and is_unseen_degradation("realx3d", cond)))
    elif dataset == "realx3d_synth":
        from data import static_synth as ss
        scene, cond = ss.split_sequence_name(name)
        try:
            c = ss.parse_static_condition(cond)
        except ValueError:
            return None
        item.update(source="synthetic_static", condition=cond, scene=scene, mode=c["mode"], type=c["type"],
                    severity=c["severity"], label=1, unseen=is_unseen_degradation("synthetic", c["type"]))
        if c["mode"] != "all":
            item.update(label="region", region_file=os.path.join(condition_dir(cache_root, dataset, scene, cond),
                                                                  "degrade_mask.npz"))
    elif dataset in ("sintel", "tum"):
        from degrade import condition_mode, parse_condition, parse_mode_suffix
        if "__" not in name:
            item.update(source="dynamic_clean", condition="", scene=name, mode="all", type="clean", severity=0,
                        label=0, unseen=False)
        else:
            scene, cond = split_sequence_name(name)
            _, typ, sev = parse_condition(cond)
            mode, _ = parse_mode_suffix(condition_mode(cond))
            item.update(source="dynamic_degraded", condition=cond, scene=scene, mode=mode, type=typ, severity=sev,
                        label=1, unseen=is_unseen_degradation("synthetic", typ))
            if mode != "all":
                item.update(label="region", region_file=os.path.join(
                    condition_dir(cache_root, dataset, scene, cond), "degrade_mask.npz"))
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    item["partition"] = partition(split_dataset(dataset), item["scene"])
    return item


def labelled_sequences(cache_root, datasets=DATASETS, partitions=("train",), include_unseen=False):
    """Every cue file with a known label, filtered by partition and (unless include_unseen) seen types."""
    out = []
    for ds in datasets:
        for p in cue_files(cache_root, ds):
            it = parse_item(cache_root, ds, os.path.splitext(os.path.basename(p))[0])
            if it is None or (partitions and it["partition"] not in partitions):
                continue
            if it["unseen"] and not include_unseen:
                continue
            out.append(it)
    return out


def item_labels(item, shape):
    """(S,H,W) bool degraded-pixel labels of an item."""
    if item["label"] == "region":
        with np.load(item["region_file"], allow_pickle=False) as z:
            m = z["mask_vggt"].astype(bool)
        if m.shape != tuple(shape):
            raise ValueError(f"{item['region_file']}: mask_vggt {m.shape} vs cues {tuple(shape)}")
        return m
    return np.full(shape, bool(item["label"]))


def sample_pixels(cues, labels, n, rng):
    """Seeded subsample of up to n pixels per label class -> ({cue: (m,)}, (m,) bool)."""
    flat = labels.ravel()
    idx = []
    for cls in (False, True):
        where = np.flatnonzero(flat == cls)
        if len(where):
            idx.append(where if len(where) <= n else rng.choice(where, n, replace=False))
    idx = np.concatenate(idx) if idx else np.zeros(0, int)
    return {c: v.ravel()[idx] for c, v in cues.items()}, flat[idx]


# ----------------------------------------------------------------------------- correction
def correct_mask(mask, deg, tau):
    """Motion mask with the pixels explained by degradation (deg > tau) removed. NaN deg keeps the pixel."""
    mask = np.asarray(mask).astype(bool)
    if deg.shape != mask.shape:
        raise ValueError(f"degradation score {deg.shape} vs mask {mask.shape}")
    return mask & ~(np.nan_to_num(deg, nan=-np.inf) > tau)


def sequence_score(cache_root, dataset, name, scorer):
    """(S,H,W) degradation score of one cached sequence with a fitted DegradationScorer."""
    p = cue_path(cache_root, dataset, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no cue file {p} (python -m run.cache_degscore)")
    return scorer.score(load_cues(p))
