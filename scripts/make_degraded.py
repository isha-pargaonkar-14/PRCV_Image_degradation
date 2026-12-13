"""
Write degraded copies of the Sintel / TUM sequences (exactly the frames of the clean VGGT caches), one folder
per (sequence, condition), for the degraded-dynamic caches (VGGT, VGGT4D, Easi3R).

Usage (from repo root):
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --dry_run        # jobs + disk estimate
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml                  # default grid
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --conditions dynamic__haze_3
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --types low_light --severities 2 4 \
        --mode patch --patch_center 0.5 0.3 --patch_size 0.25 0.25
    python -m scripts.make_degraded --list_conditions                                   # one per line (SLURM)
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --cleanup --dry_run   # what could go
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --delete_frames_for dynamic__haze_3
    python -m scripts.make_degraded --paths configs/paths_<name>.yaml --conditions dynamic__haze_3 --regenerate
    mkdir -p logs && sbatch --array=0-14 run/make_degraded_array.sbatch configs/paths_<name>.yaml

Grid (all configurable): --types motion_blur defocus_blur low_light haze jpeg, --severities 1 3 5,
--mode all -> 15 conditions. gaussian_noise is not in the default grid (low_light's sensor noise + gain already
covers it) but stays selectable (--types ... gaussian_noise, or --conditions dynamic__gaussian_noise_3). condition = degrade.condition_name("dynamic", type, severity,
degrade.mode_suffix(mode, frame)): "dynamic__haze_3"; frame mode "dynamic__haze_3__frame10"; patch mode
"dynamic__haze_3__patch" (every frame) or "dynamic__haze_3__patch_frame10". --conditions takes names
instead of the grid (the mode is read from the suffix; patch geometry from --patch_center / --patch_size).

Frames: each sequence is loaded with the usual loader and subsampling flags (same names and defaults as
run/cache_vggt_dynamic.py) and checked against frame_names / frame_indices of the clean reference cache
<cache_root>/<--ref_model>/<dataset>/<scene>.npz. A missing cache or any difference skips the sequence with a
PROBLEM line (--no_ref_check: use the loader's frames as they are).

Degradation: degrade.degrade_sequence on the native-resolution uint8 frames (before VGGT preprocessing), seed
--seed (0) for every sequence, per_frame from configs/degradations.yaml unless --per_frame. haze uses the GT
depth of the same frames (data.sintel / data.tum load_gt_depth; 0 / non-finite = invalid -> farthest).

Output (data/degraded.py layout):
    <cache_root>/degraded/<dataset>/<scene>/<condition>/<frame_name>.png   degraded frames, native resolution
    .../<condition>/degrade_mask.npz   frame / patch modes: mask (S,H,W) bool at native resolution, mask_vggt
                                       (S,H',W') bool at VGGT's resolution (vggt_like_resize), frame_names
    .../<condition>/params.json        everything needed to reproduce the folder (below); written last
    <cache_root>/degraded/conditions/<condition>.json   the condition's parameters (same for every sequence)
params.json: condition, base, type, severity, mode, frame, patch_center / patch_size / patch_box (patch),
    seed, per_frame, params (degrade.severity_params), degradations_config (+ sha1), haze_depth ("gt" or
    null), dataset, scene, frame_names, frame_indices, native_wh, ref_cache, created, git_commit, pixel_sha1
    ({frame_name: sha1 of the uint8 RGB pixels}); after a cleanup also frames_deleted (time) + frames_deleted_models.
Each folder is written to a temporary sibling and renamed into place, so concurrent array tasks (e.g. the
VGGT and Easi3R arrays both calling this for the same condition) never see half-written frames. Existing
folders (params.json present) are skipped unless --overwrite.

Deleting frames (--delete_frames_for CONDITION ... or --cleanup = every condition of the grid / --conditions):
once the caches of every --models model (default vggt vggt4d easi3r) exist for EVERY sequence of --datasets /
--scenes (<cache_root>/<model>/<dataset>/<scene>__<condition>.npz, with the folder's frame_names), the
condition's PNGs are deleted; otherwise nothing of that condition is deleted and the missing caches are listed.
params.json and degrade_mask.npz stay (the Week 4 degradation score reads the region masks), and params.json
gets frames_deleted. The frames can be regenerated EXACTLY: the degradation is a pure function of the clean
frames, the condition's parameters and the seed (all in params.json, plus the degradations config's sha1), so
--regenerate (or --overwrite) rewrites the same pixels and checks them against pixel_sha1 (a mismatch, e.g. after
an edit of configs/degradations.yaml, is reported). Without --regenerate, folders whose frames were deleted are
skipped (their caches are complete), and the caching scripts skip sequences whose cache already exists, so
re-running an array task after a cleanup is a no-op. --dry_run with these flags only reports.

--dry_run prints the jobs (array tasks per model, sequences, cache files) and a disk estimate: PNG size
measured by degrading the first frame of the first sequence of each dataset at each type's highest severity
(an upper bound; nominal bytes/pixel without data). Caches of degraded conditions are lite by default
(run/lite_cache.py); their size is measured on the existing clean caches of each model: the compressed size of
the fields a lite cache keeps (depth / depth_conf halved for float16), averaged over up to 8 caches; nominal
bytes per pixel without clean caches. --full_caches estimates full caches (--no_lite) instead: mean size of the
clean caches. The PNGs are only needed until every model is cached (--cleanup), so the estimate gives the peak
and what stays after a cleanup.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml

from data.degraded import (CLEAN_CONDITION, MASK_FILE, PARAMS_FILE, cache_files, condition_dir, read_params,
                           sequence_name)
from data.tum import DEFAULT_NUM_FRAMES as TUM_NUM_FRAMES, DEFAULT_STRIDE as TUM_STRIDE

DATASETS = ("sintel", "tum")
DEFAULT_TYPES = ("motion_blur", "defocus_blur", "low_light", "haze", "jpeg")   # + gaussian_noise on request
DEFAULT_SEVERITIES = (1, 3, 5)
MODELS = ("vggt", "vggt4d", "easi3r")
CONDITIONS_DIR = "conditions"

# --- nominal sizes, only for --dry_run without data / caches ----------------------------------------------
NOMINAL = {"sintel": {"n_scenes": 23, "n_frames": 30, "wh": (1024, 436)},     # MPI-Sintel training, final
           "tum": {"n_scenes": 6, "n_frames": TUM_NUM_FRAMES, "wh": (640, 480)}}
# PNG bytes per pixel of a degraded natural frame (raw RGB = 3): noise does not compress, blur does
NOMINAL_PNG_BPP = {"motion_blur": 1.3, "defocus_blur": 1.3, "haze": 1.4, "low_light": 2.7,
                   "gaussian_noise": 2.8, "poisson_gaussian_noise": 2.7, "jpeg": 1.8}
# compressed cache bytes per VGGT pixel per frame (raw: vggt 21 B = depth + conf + f16 points + conf + RGB;
# vggt4d ~27 B with scores, masks, per-layer stats and terms; easi3r 21 B = 3 f32 scores + 4 f16 terms + mask)
NOMINAL_CACHE_BPP = {"vggt": 18.0, "vggt4d": 23.0, "easi3r": 17.0}
# lite caches (run/lite_cache.py): vggt 4 B raw (f16 depth + conf); vggt4d + f16 score, uint8 RGB, masks, token
# terms; easi3r without dynamic_score_raw (2 f32 scores + 4 f16 terms + mask)
NOMINAL_LITE_CACHE_BPP = {"vggt": 3.5, "vggt4d": 8.0, "easi3r": 13.5}
LITE_SAMPLE = 8            # clean caches measured per (model, dataset) for the lite estimate


# ----------------------------------------------------------------------------- conditions
def grid_conditions(args):
    """-> list of dicts {condition, type, severity, mode, frame} for --conditions or the grid."""
    from degrade import DEGRADATIONS, condition_name, mode_suffix, parse_condition, parse_mode_suffix
    from degrade.pipeline import condition_mode
    out = []
    if args.conditions:
        for c in args.conditions:
            base, name, sev = parse_condition(c)
            if base != CLEAN_CONDITION or name not in DEGRADATIONS or sev < 1:
                raise ValueError(f"{c!r} is not a degraded dynamic condition (dynamic__<type>_<severity>[__<mode>])")
            mode, frame = parse_mode_suffix(condition_mode(c))
            if condition_name(base, name, sev, mode_suffix(mode, frame)) != c:
                raise ValueError(f"{c!r} is not in canonical form")
            out.append({"condition": c, "type": name, "severity": sev, "mode": mode, "frame": frame})
        return out
    for name in args.types:
        if name not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {name!r}; choose from {DEGRADATIONS}")
        for sev in args.severities:
            if not 1 <= sev <= 5:
                raise ValueError(f"severity {sev} outside 1..5")
            frame = args.frame
            suffix = mode_suffix(args.mode, frame)
            out.append({"condition": condition_name(CLEAN_CONDITION, name, sev, suffix), "type": name,
                        "severity": sev, "mode": args.mode, "frame": frame})
    return out


def condition_record(c, args, config_path):
    """The condition's parameters (identical for every sequence)."""
    from degrade import default_per_frame, severity_params
    rec = {"condition": c["condition"], "base": CLEAN_CONDITION, "type": c["type"], "severity": c["severity"],
           "mode": c["mode"], "frame": c["frame"], "seed": args.seed,
           "per_frame": default_per_frame(c["type"], config_path) if args.per_frame is None else args.per_frame,
           "params": severity_params(c["type"], c["severity"], config_path),
           "degradations_config": repo_relative(config_path), "degradations_config_sha1": file_sha1(config_path),
           "haze_depth": "gt" if c["type"] == "haze" else None}
    if c["mode"] == "patch":
        rec.update(patch_center=list(args.patch_center), patch_size=list(args.patch_size))
    return jsonable(rec)


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_relative(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, REPO) if path.startswith(REPO + os.sep) else path


def file_sha1(path):
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=REPO).stdout.strip()
    except Exception:
        return None


# ----------------------------------------------------------------------------- sequences
def reference_frames(path):
    """Light read of a clean cache: {frame_names, frame_indices or None, condition}."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no clean reference cache {path}: cache VGGT on the clean sequence first "
                                "(the degraded frames must be its frames), or pass --no_ref_check")
    with np.load(path, allow_pickle=False) as z:
        return {"frame_names": [str(n) for n in z["frame_names"]],
                "frame_indices": np.asarray(z["frame_indices"]) if "frame_indices" in z.files else None,
                "condition": str(z["condition"]) if "condition" in z.files else CLEAN_CONDITION}


def load_clean(dataset, cfg, scene, args):
    """Clean sequence with the caching scripts' loader + flags, checked against the reference cache."""
    from run.cache_vggt_dynamic import load_dataset_sequence
    seq = load_dataset_sequence(dataset, cfg[f"{dataset}_root"], scene, args)
    ref = None
    if not args.no_ref_check:
        from run.cache_easi3r import check_frames
        ref = os.path.join(cfg["cache_root"], args.ref_model, dataset, seq.scene + ".npz")
        check_frames(seq, reference_frames(ref), ref)
    return seq, ref


def read_images(paths):
    from PIL import Image
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert("RGB")))
    return out


def read_depths(dataset, seq):
    """GT depth (H,W) float32 per frame, 0 = invalid (for haze)."""
    if dataset == "sintel":
        from data.sintel import load_gt_depth
    else:
        from data.tum import load_gt_depth
    missing = [n for n, p in zip(seq.frame_names, seq.depth_paths) if p is None]
    if missing:
        raise FileNotFoundError(f"{seq.scene}: no GT depth for {len(missing)} frames (first {missing[0]}); "
                                "haze needs it")
    return [load_gt_depth(p) for p in seq.depth_paths]


def degrade_one(images, c, depths, args, config_path):
    from degrade import degrade_sequence
    return degrade_sequence(images, c["type"], c["severity"], mode=c["mode"], seed=args.seed,
                            depths=depths if c["type"] == "haze" else None, frame=c["frame"],
                            patch_center=tuple(args.patch_center), patch_size=tuple(args.patch_size),
                            per_frame=args.per_frame, config=config_path)


def mask_vggt(mask, native_wh):
    """(S,H,W) bool at native resolution -> (S,H',W') bool at VGGT's (vggt_like_resize, nearest)."""
    from eval.run_realx3d_eval import vggt_like_resize
    from run.cache_easi3r import vggt_hw
    hw = vggt_hw(native_wh)
    return np.stack([vggt_like_resize(m.astype(np.uint8), hw) > 0 for m in mask])


def pixel_sha1(img):
    """sha1 of a frame's uint8 RGB pixels (independent of the PNG encoder)."""
    a = np.ascontiguousarray(np.asarray(img, np.uint8))
    return hashlib.sha1(str(a.shape).encode() + a.tobytes()).hexdigest()


def write_folder(target, frames, mask, seq, dataset, rec, ref, native_wh):
    """Write PNGs (+ mask) + params.json into a temporary sibling, then rename it to target."""
    from PIL import Image
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    tmp = f"{target}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        for name, img in zip(seq.frame_names, frames):
            Image.fromarray(img).save(os.path.join(tmp, name + ".png"))
        params = dict(rec)
        if rec["mode"] != "all":
            np.savez_compressed(os.path.join(tmp, MASK_FILE), mask=mask, mask_vggt=mask_vggt(mask, native_wh),
                                frame_names=np.array(seq.frame_names))
            params["mask_file"] = MASK_FILE
            if rec["mode"] == "patch":
                from degrade import patch_box
                params["patch_box"] = list(patch_box(mask.shape[1:], rec["patch_center"], rec["patch_size"]))
        params.update(dataset=dataset, scene=seq.scene, frame_names=list(seq.frame_names),
                      frame_indices=[int(i) for i in seq.frame_indices], native_wh=list(native_wh),
                      ref_cache=ref, created=datetime.datetime.now().isoformat(timespec="seconds"),
                      git_commit=git_commit(),
                      pixel_sha1={n: pixel_sha1(img) for n, img in zip(seq.frame_names, frames)})
        with open(os.path.join(tmp, PARAMS_FILE), "w") as fh:
            json.dump(jsonable(params), fh, indent=2)
        if os.path.exists(target):                     # --overwrite: replace the old folder
            shutil.rmtree(target)
        try:
            os.rename(tmp, target)
        except OSError:                                # another task finished it first: keep theirs
            if not os.path.exists(os.path.join(target, PARAMS_FILE)):
                raise
            return False
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def write_condition_record(cache_root, rec):
    d = os.path.join(cache_root, "degraded", CONDITIONS_DIR)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, rec["condition"] + ".json")
    tmp = f"{p}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=2)
    os.replace(tmp, p)


# ----------------------------------------------------------------------------- folder status + cleanup
def folder_state(target):
    """-> ("missing" | "complete" | "deleted", params or None)."""
    try:
        params = read_params(target)
    except (FileNotFoundError, ValueError):
        return "missing", None
    return ("deleted" if params.get("frames_deleted") else "complete"), params


def check_regenerated(target, old):
    """After regenerating a folder whose frames were deleted: same pixels as before? -> list of mismatches."""
    if not old or not old.get("pixel_sha1"):
        return []
    new = read_params(target).get("pixel_sha1", {})
    return [n for n, h in old["pixel_sha1"].items() if new.get(n) != h]


def write_params(target, params):
    p = os.path.join(target, PARAMS_FILE)
    tmp = f"{p}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(jsonable(params), fh, indent=2)
    os.replace(tmp, p)


def cache_ok(path, frame_names):
    """A cache exists, is readable and has the degraded folder's frames."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return [str(n) for n in z["frame_names"]] == list(frame_names)
    except Exception:
        return False


def cleanup_blockers(cfg, args, condition, jobs):
    """-> (folders [(dataset, scene, dir, params)], blockers [str]) for one condition."""
    folders, blockers = [], []
    for ds, scene in jobs:
        d = condition_dir(cfg["cache_root"], ds, scene, condition)
        state, params = folder_state(d)
        if state == "missing":
            blockers.append(f"{ds}/{scene}: no degraded folder")
            continue
        for m in args.models:
            cp = os.path.join(cfg["cache_root"], m, ds, sequence_name(scene, condition) + ".npz")
            if not cache_ok(cp, params["frame_names"]):
                blockers.append(f"{ds}/{scene}: no {m} cache with these frames ({cp})")
        folders.append((ds, scene, d, params))
    return folders, blockers


def delete_frames(cfg, args, conds):
    """--delete_frames_for / --cleanup: per condition, delete the PNGs only if every model is cached for every
    sequence. Returns {condition: {"deleted": n_png, "bytes": b, "blockers": [...], "already": n_folders}}."""
    jobs, missing = list_jobs(cfg, args)
    out = {}
    verb = "would delete" if args.dry_run else "deleted"
    for c in conds:
        name = c["condition"]
        folders, blockers = cleanup_blockers(cfg, args, name, jobs)
        blockers = [f"{ds}: dataset root not readable, cannot list its sequences" for ds in missing] + blockers
        if not jobs:
            blockers.append("no sequences")
        res = {"deleted": 0, "bytes": 0, "blockers": blockers, "already": 0}
        out[name] = res
        if blockers:
            print(f"{name:34s} KEPT: {len(blockers)} problem(s), first: {blockers[0]}")
            continue
        for ds, scene, d, params in folders:
            pngs = [os.path.join(d, n + ".png") for n in params["frame_names"]]
            pngs = [p for p in pngs if os.path.exists(p)]
            if params.get("frames_deleted") and not pngs:
                res["already"] += 1
                continue
            res["bytes"] += sum(os.path.getsize(p) for p in pngs)
            res["deleted"] += len(pngs)
            if args.dry_run:
                continue
            params = dict(params, frames_deleted=params.get("frames_deleted")
                          or datetime.datetime.now().isoformat(timespec="seconds"),
                          frames_deleted_models=list(args.models))
            write_params(d, params)                     # first mark, then delete: a crash leaves "deleted"
            for p in pngs:
                os.remove(p)
        print(f"{name:34s} {verb} {res['deleted']} PNGs ({human(res['bytes'])}) of {len(folders)} sequences"
              + (f", {res['already']} already deleted" if res["already"] else ""))
    total = sum(r["bytes"] for r in out.values())
    print(f"\n{verb} {human(total)}; {sum(bool(r['blockers']) for r in out.values())} condition(s) kept. "
          "Regenerate exactly with --conditions <c> --regenerate (same seed / parameters, see params.json)")
    return out


# ----------------------------------------------------------------------------- plan + estimate
def list_jobs(cfg, args):
    """-> [(dataset, scene)], or None for a dataset whose root is not readable (estimate uses nominal)."""
    from run.cache_vggt_dynamic import list_dataset_scenes
    jobs, missing = [], []
    for ds in args.datasets:
        root = cfg.get(f"{ds}_root")
        try:
            scenes = list_dataset_scenes(ds, root, args) if root else None
        except OSError:
            scenes = None
        if not scenes:
            missing.append(ds)
            continue
        jobs += [(ds, s) for s in scenes if args.scenes is None or s in args.scenes]
    return jobs, missing


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0


def vggt_pixels(wh):
    from run.cache_easi3r import vggt_hw
    h, w = vggt_hw(wh)
    return h * w


def measured_png_bpp(dataset, cfg, scene, conds, args, config_path):
    """{type: PNG bytes per pixel} from degrading the first frame of one sequence at each type's highest
    severity in conds (an upper bound for its lower severities: more blur / less noise compresses better)."""
    import io
    from PIL import Image
    seq, _ = load_clean(dataset, cfg, scene, argparse.Namespace(**{**vars(args), "no_ref_check": True}))
    img = read_images(seq.image_paths[:1])
    top = {}
    for c in conds:
        top[c["type"]] = max(top.get(c["type"], 0), c["severity"])
    out = {}
    for name, sev in top.items():
        depth = None
        if name == "haze":
            seq1 = argparse.Namespace(scene=seq.scene, frame_names=seq.frame_names[:1], depth_paths=seq.depth_paths[:1])
            depth = read_depths(dataset, seq1)
        cc = {"type": name, "severity": sev, "mode": "all", "frame": None}
        frames, _ = degrade_one(img, cc, depth, args, config_path)
        buf = io.BytesIO()
        Image.fromarray(frames[0]).save(buf, format="PNG")
        out[name] = buf.tell() / (img[0].shape[0] * img[0].shape[1])
    return out, (seq.width, seq.height), len(seq)


def clean_cache_bytes(cache_root, model, dataset):
    """Mean size of the existing clean caches (None if there are none)."""
    files = cache_files(cache_root, model, dataset)
    return float(np.mean([os.path.getsize(f) for f in files])) if files else None


def lite_bytes_of(path, model):
    """Compressed size of the fields a lite cache of `model` keeps, in an existing (full) cache; float16
    depth / depth_conf counted at half their stored float32 size."""
    import zipfile
    from run.lite_cache import FLOAT16_FIELDS, keeps
    gt_meta = {"gt_c2w", "gt_K", "gt_wh", "frame_names", "frame_indices", "condition", "scene", "split",
               "dataset", "pass_name", "gt_K_per_frame", "timestamps", "stride", "max_dt", "runtime_s",
               "cache_version"}
    total = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            field = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            if model == "easi3r":                 # Easi3R lite drops only dynamic_score_raw
                kept = field != "dynamic_score_raw"
            else:
                kept = keeps(model, field) or field in gt_meta
            if kept:
                half = field in FLOAT16_FIELDS and info.file_size > 1024
                total += info.compress_size / (2 if half else 1)
    return float(total)


def lite_cache_bytes(cache_root, model, dataset):
    """Mean lite size measured on up to LITE_SAMPLE clean caches (None if there are none / unreadable)."""
    files = cache_files(cache_root, model, dataset)[:LITE_SAMPLE]
    sizes = []
    for f in files:
        try:
            sizes.append(lite_bytes_of(f, model))
        except Exception:
            continue
    return float(np.mean(sizes)) if sizes else None


def plan(cfg, args, conds, config_path):
    """Print the jobs and the disk estimate; returns the estimate dict (for tests)."""
    jobs, missing = list_jobs(cfg, args)
    cache_root = cfg.get("cache_root", "")
    n_cond = len(conds)
    print(f"{n_cond} conditions: {' '.join(c['condition'] for c in conds)}")
    lite = not args.full_caches
    models = list(args.models)
    est = {"n_conditions": n_cond, "datasets": {}, "png_bytes": 0.0, "cache_bytes": {m: 0.0 for m in models},
           "lite": lite}
    for ds in args.datasets:
        scenes = [s for d, s in jobs if d == ds]
        nominal = ds in missing
        if nominal:
            n_seq, n_frames, wh = NOMINAL[ds]["n_scenes"], NOMINAL[ds]["n_frames"], NOMINAL[ds]["wh"]
            bpp, src = {c["type"]: NOMINAL_PNG_BPP[c["type"]] for c in conds}, "nominal (no data)"
        else:
            n_seq = len(scenes)
            try:
                bpp, wh, n_frames = measured_png_bpp(ds, cfg, scenes[0], conds, args, config_path)
                src = f"measured on {scenes[0]}"
            except Exception as e:                  # e.g. no GT depth for haze: fall back, say why
                n_frames, wh = NOMINAL[ds]["n_frames"], NOMINAL[ds]["wh"]
                bpp, src = {c["type"]: NOMINAL_PNG_BPP[c["type"]] for c in conds}, f"nominal ({e})"
        px = wh[0] * wh[1]
        png = sum(bpp[c["type"]] * px * n_frames * n_seq for c in conds)
        d = {"n_sequences": n_seq, "n_frames": n_frames, "wh": wh, "png_bytes": png, "png_source": src,
             "cache_bytes": {}}
        for m in models:
            if lite:
                per = lite_cache_bytes(cache_root, m, ds) if cache_root else None
                csrc, nominal_bpp = "lite fields of clean caches", NOMINAL_LITE_CACHE_BPP[m]
            else:
                per = clean_cache_bytes(cache_root, m, ds) if cache_root else None
                csrc, nominal_bpp = "mean of clean caches", NOMINAL_CACHE_BPP[m]
            if per is None:
                per, csrc = nominal_bpp * vggt_pixels(wh) * n_frames, "nominal"
            d["cache_bytes"][m] = (per * n_seq * n_cond, csrc)
            est["cache_bytes"][m] += per * n_seq * n_cond
        est["png_bytes"] += png
        est["datasets"][ds] = d
        print(f"{ds:6s} {n_seq:3d} sequences x {n_frames} frames ({wh[0]}x{wh[1]}): "
              f"{n_seq * n_cond} degraded sequences, {n_seq * n_cond * n_frames} PNGs, "
              f"{human(png)} [{src}]" + ("  (no data found: nominal scene count)" if nominal else ""))
    n_seq_all = sum(d["n_sequences"] for d in est["datasets"].values())
    est["n_sequences_per_model"] = n_seq_all * n_cond
    est["array_tasks"] = {"degrade": n_cond, **{m: n_cond for m in models}}
    est["total_jobs"] = n_cond * (1 + len(models))
    print(f"\njobs: {n_cond} array tasks per model (one condition each) x {len(models)} models "
          f"({', '.join(models)}) = {n_cond * len(models)} GPU tasks, + {n_cond} CPU degrade tasks "
          f"= {est['total_jobs']} tasks; {n_seq_all * n_cond} sequences per model, "
          f"{n_seq_all * n_cond * len(models)} cache files in total")
    print(f"disk: degraded PNGs {human(est['png_bytes'])}  (deletable once every model is cached: --cleanup)")
    for m in models:
        srcs = {d["cache_bytes"][m][1] for d in est["datasets"].values()}
        print(f"      {m:7s} {'lite' if lite else 'full'} caches {human(est['cache_bytes'][m])}  "
              f"[{', '.join(sorted(srcs))}]")
    est["cache_total_bytes"] = sum(est["cache_bytes"].values())
    est["total_bytes"] = est["png_bytes"] + est["cache_total_bytes"]
    print(f"      total {human(est['total_bytes'])} at the peak, {human(est['cache_total_bytes'])} after --cleanup"
          + ("" if lite else "  (full caches: --full_caches)"))
    return est


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Degraded copies of the Sintel / TUM sequences.")
    ap.add_argument("--paths", help="configs/paths_<name>.yaml (cache_root, sintel_root, tum_root)")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--scenes", nargs="*", default=None, help="restrict to these scene ids")
    ap.add_argument("--types", nargs="+", default=list(DEFAULT_TYPES), help="degrade.DEGRADATIONS names")
    ap.add_argument("--severities", nargs="+", type=int, default=list(DEFAULT_SEVERITIES))
    ap.add_argument("--mode", default="all", choices=("all", "frame", "patch"))
    ap.add_argument("--frame", type=int, default=None, help="frame index (mode frame: required; patch: one frame)")
    ap.add_argument("--patch_center", nargs=2, type=float, default=[0.5, 0.5], metavar=("CY", "CX"))
    ap.add_argument("--patch_size", nargs=2, type=float, default=[0.25, 0.25], metavar=("H", "W"))
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="condition names instead of the grid, e.g. dynamic__haze_3 dynamic__jpeg_5__frame10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per_frame", default=None, type=lambda s: {"true": True, "false": False}[s.lower()],
                    help="true / false: override the config's per_frame (default: config)")
    ap.add_argument("--degrade_config", default=None, help="degradations yaml (default configs/degradations.yaml)")
    ap.add_argument("--ref_model", default="vggt", help="frames must equal <cache_root>/<ref_model>/<dataset>/<scene>.npz")
    ap.add_argument("--no_ref_check", action="store_true", help="don't compare with the clean cache's frames")
    # subsampling: same flags + defaults as run/cache_vggt_dynamic.py
    ap.add_argument("--max_frames", type=int, default=30)
    ap.add_argument("--sintel_pass", default="final")
    ap.add_argument("--tum_num_frames", type=int, default=TUM_NUM_FRAMES)
    ap.add_argument("--tum_stride", type=int, default=TUM_STRIDE)
    ap.add_argument("--tum_start", type=int, default=0)
    ap.add_argument("--tum_max_dt", type=float, default=0.02)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--regenerate", action="store_true",
                    help="rewrite folders whose frames a cleanup deleted (same pixels: checked against pixel_sha1)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS,
                    help="models the cleanup waits for and the estimate counts (default all three)")
    ap.add_argument("--full_caches", action="store_true",
                    help="estimate full caches (caching scripts' --no_lite) instead of lite ones")
    ap.add_argument("--delete_frames_for", nargs="+", default=None, metavar="CONDITION",
                    help="delete these conditions' PNGs once every --models cache exists for every sequence")
    ap.add_argument("--cleanup", action="store_true",
                    help="--delete_frames_for every condition of the grid / --conditions")
    ap.add_argument("--dry_run", action="store_true", help="print jobs + disk estimate (or what a cleanup "
                                                           "would delete), write nothing")
    ap.add_argument("--list_conditions", action="store_true", help="print the condition names, one per line")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mode == "frame" and args.frame is None and not args.conditions:
        raise SystemExit("--mode frame needs --frame <index>")
    from degrade.pipeline import DEFAULT_CONFIG
    config_path = os.path.abspath(args.degrade_config or DEFAULT_CONFIG)
    conds = grid_conditions(args)
    if args.list_conditions:
        print("\n".join(c["condition"] for c in conds))
        return conds
    if not args.paths:
        raise SystemExit("--paths is required")
    with open(args.paths) as fh:
        cfg = yaml.safe_load(fh)
    if args.delete_frames_for or args.cleanup:
        if args.delete_frames_for:
            conds = grid_conditions(argparse.Namespace(**{**vars(args), "conditions": args.delete_frames_for}))
        return delete_frames(cfg, args, conds)
    if args.dry_run:
        return plan(cfg, args, conds, config_path)

    from run.cache_vggt_dynamic import list_dataset_scenes
    records = {c["condition"]: condition_record(c, args, config_path) for c in conds}
    for rec in records.values():
        write_condition_record(cfg["cache_root"], rec)
    n_done = n_skip = n_bad = n_deleted = 0
    for ds in args.datasets:
        if not cfg.get(f"{ds}_root"):
            raise KeyError(f"{args.paths} has no '{ds}_root'")
        for scene in list_dataset_scenes(ds, cfg[f"{ds}_root"], args):
            if args.scenes is not None and scene not in args.scenes:
                continue
            todo, old = [], {}
            for c in conds:
                state, params = folder_state(condition_dir(cfg["cache_root"], ds, scene, c["condition"]))
                if state == "deleted":
                    old[c["condition"]] = params
                if args.overwrite or state == "missing" or (state == "deleted" and args.regenerate):
                    todo.append(c)
                elif state == "deleted":
                    n_deleted += 1
            n_skip += len(conds) - len(todo)
            if not todo:
                continue
            try:
                seq, ref = load_clean(ds, cfg, scene, args)
                images = read_images(seq.image_paths)
                depths = read_depths(ds, seq) if any(c["type"] == "haze" for c in todo) else None
            except Exception as e:
                n_bad += len(todo)
                print(f"{ds:6s} {scene:22s} PROBLEM: {e}")
                continue
            for c in todo:
                frames, mask = degrade_one(images, c, depths, args, config_path)
                target = condition_dir(cfg["cache_root"], ds, scene, c["condition"])
                write_folder(target, frames, mask, seq, ds, records[c["condition"]], ref, (seq.width, seq.height))
                n_done += 1
                print(f"{ds:6s} {scene:22s} {c['condition']:34s} {len(frames):3d} frames -> {target}")
                bad = check_regenerated(target, old.get(c["condition"]))
                if bad:
                    n_bad += 1
                    print(f"{ds:6s} {scene:22s} PROBLEM: regenerated {len(bad)} frame(s) differ from the deleted "
                          f"ones (first {bad[0]}): degradations config / code changed since; caches made from "
                          "the old frames no longer match these")
    print(f"\n{n_done} written, {n_skip} already there"
          + (f" ({n_deleted} with frames deleted by a cleanup: --regenerate to rewrite them)" if n_deleted else "")
          + f", {n_bad} failed")
    if n_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
