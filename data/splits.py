"""
Fixed held-out split (configs/splits.yaml).

    from data.splits import partition, use_for_tuning
    partition("sintel", "alley_2")                              # -> "train"
    partition("realx3d", "Chocolate")                           # -> "train" | "heldout" (listed, else hash rule)
    use_for_tuning("realx3d", "Chocolate", condition="smoke")   # False: unseen degradation type
    use_for_tuning("realx3d", "Chocolate", condition="lowlight", synthetic="haze")  # False

Freeze the RealX3D assignment (run once where the data lives, paste the output into configs/splits.yaml):
    python -m data.splits --paths configs/paths_<name>.yaml
"""
import argparse
import hashlib
import os
import re

import yaml

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "configs", "splits.yaml")
PARTITIONS = ("train", "heldout")
_cache = {}


def load_splits(path=None):
    path = path or DEFAULT_PATH
    if path not in _cache:
        with open(path) as fh:
            cfg = yaml.safe_load(fh)
        for ds, v in cfg.items():
            if isinstance(v, dict) and "train" in v:
                both = set(v.get("train") or []) & set(v.get("heldout") or [])
                if both:
                    raise ValueError(f"{path}: {ds} scenes in both partitions: {sorted(both)}")
        _cache[path] = cfg
    return _cache[path]


def family(dataset, scene):
    """Scenes of one family share a partition. Sintel: 'alley_2' -> 'alley'; TUM / RealX3D: the scene."""
    if dataset == "sintel":
        return re.sub(r"_\d+$", "", scene)
    return scene


def _hash_unit(text):
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def partition(dataset, scene, cfg=None):
    """'train' or 'heldout' for a scene. Explicit lists win; otherwise a stable hash of the family."""
    cfg = cfg or load_splits()
    lists = cfg.get(dataset) or {}
    for p in PARTITIONS:
        if scene in (lists.get(p) or []):
            return p
    frac = float(cfg.get("heldout_fraction", 0.3))
    return "heldout" if _hash_unit(f"{dataset}:{family(dataset, scene)}") < frac else "train"


def is_unseen_degradation(kind, name, cfg=None):
    """kind: 'realx3d' (a RealX3D condition) or 'synthetic' (a degrade/ op name)."""
    cfg = cfg or load_splits()
    return name in ((cfg.get("unseen_degradations") or {}).get(kind) or [])


def use_for_tuning(dataset, scene, condition=None, synthetic=None, cfg=None):
    """True only for train-partition scenes whose degradation (real condition or synthetic op) is seen."""
    cfg = cfg or load_splits()
    if partition(dataset, scene, cfg) != "train":
        return False
    if dataset == "realx3d" and condition and is_unseen_degradation("realx3d", condition, cfg):
        return False
    if synthetic and is_unseen_degradation("synthetic", synthetic, cfg):
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Print the frozen partition for every scene found on disk.")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--res", default="data_4")
    args = ap.parse_args()
    with open(args.paths) as fh:
        paths = yaml.safe_load(fh)
    cfg = load_splits(args.splits)

    found = {}
    if paths.get("realx3d_root"):
        from data.realx3d import scenes_by_condition
        found["realx3d"] = sorted(scenes_by_condition(paths["realx3d_root"], args.res))
    if paths.get("sintel_root"):
        from data.sintel import list_scenes
        found["sintel"] = list_scenes(paths["sintel_root"])
    if paths.get("tum_root"):
        from data.tum import list_scenes
        found["tum"] = list_scenes(paths["tum_root"])

    for ds, scenes in found.items():
        parts = {p: [s for s in scenes if partition(ds, s, cfg) == p] for p in PARTITIONS}
        print(f"{ds}:   # {len(parts['train'])} train / {len(parts['heldout'])} heldout")
        for p in PARTITIONS:
            print(f"  {p}: [{', '.join(parts[p])}]")
        print()


if __name__ == "__main__":
    main()
