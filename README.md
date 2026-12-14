# When Geometry Breaks: Disentangling Motion and Degradation

Github repo link: https://github.com/isha-pargaonkar-14/PRCV_Image_degradation

CS 5330 Pattern Recognition and Computer Vision (Northeastern University, Fall 2026), Group 6:
Preeta Chatterjee (motion study, geometric score, fusion and degradation-aware threshold) and 
Isha Pargaonkar (degradation study, degradation score and mask correction).

Training-free 4D extensions of VGGT (VGGT4D, Easi3R) detect moving regions from inconsistent attention.
We test whether image degradation (blur, haze, low light, noise, JPEG, real smoke) is mistaken for motion,
whether it hides real motion, and whether either failure can be fixed: a per-pixel degradation score that
removes degradation-explained motion flags, and a fixed-scale attention + geometric-consistency fusion with a
degradation-aware threshold. Data: RealX3D (static scenes, real and synthetic degradations), MPI Sintel and
TUM RGB-D (dynamic scenes).

| Folder | Contents |
|---|---|
| `data/`, `degrade/` | dataset loaders, held-out splits, synthetic degradations |
| `run/` | caching scripts (VGGT, VGGT4D, Easi3R, corrected VGGT4D) and the SLURM pipeline |
| `eval/` | pose / depth / mask metrics, geometric score, fusion, degradation-aware threshold |
| `degscore/` | degradation cues, labels and score |
| `scripts/` | studies, threshold tuning, figures, and the demo (`scripts/demo.py`) |
| `configs/` | degradation parameters (`degradations.yaml`) and the frozen train / held-out split (`splits.yaml`) |
| `tests/` | unit tests on synthetic fixtures (no GPU or data needed) |
| `results/isha/` | degradation study outputs (Isha): RealX3D pose / depth / mask CSVs, degradation score fit (`degscore_model.json`), corrected VGGT4D results on the dynamic scenes |
| `results/preeta/` | motion study outputs (Preeta): mask evaluation (Easi3R / VGGT4D on Sintel), motion analysis, GT alignment, layer study, fusion, degradation vs. motion and the degradation-aware threshold; figures in `results/preeta/figures/` |
| `analysis/` | degradation study analysis (Isha): degradation study, confusion, layer study, failure cases, final evaluation |

The commands below write to `<cache_root>/results/` and `<cache_root>/analysis/`; the `results/isha/`,
`results/preeta/` and `analysis/` folders in this repository are copies of those from our runs, so every reported number can be
checked without a GPU. The sections are named after the project weeks: Week 2 = the degradation and motion
studies (report Q1-Q2), Week 3 = degradation mistaken for / hiding motion and the layer study (Q2-Q3),
Week 4 = degradation score, mask correction, fusion and degradation-aware threshold (Q4-Q6).

## Demo
`scripts/demo.py` runs both parts of the project on a few precomputed sequences, on a laptop CPU, in about a
minute: no GPU, no PyTorch. Our methods are training-free; the only fitted parts are small JSON files (a fixed
score scale, thresholds, a logistic regression, the degradation score) that ship inside the downloads. The
networks (VGGT4D, Easi3R) ran on a GPU when the caches were made; the demo starts from their saved outputs and
runs everything after them: the derived motion scores, the fusion, the thresholds, the degradation score and the
mask correction, through the same functions the evaluations use.

- **Part A (motion study)**, Sintel `temple_2` (held-out scene, moving camera), clean and motion blur 3. Four motion
  scores (VGGT4D attention with a fixed train-fitted scale `vggt4d_global`, the `geometric` reprojection score, and
  the fusions `fused_rule_mean`, `fused_lr_deg`), each thresholded at the tuned fixed threshold and at the
  degradation-aware adaptive threshold t0·g(d). Figure: frames × (image, GT motion, degradation score, each mask
  coloured true positive / false positive / missed); table: IoU, miss rate, FPR, AP, AUROC per score, clean vs
  degraded, fixed vs adaptive. It shows that geometry finds the small movers attention misses (on this scene attention
  nearly fails; geometry ranks motion best (highest AP), but at the tuned thresholds the fusion gives the best mask
  (highest IoU), since geometry also flags much of the distant background; this matches the held-out averages,
  IoU 0.449 fusion, 0.370 geometric, 0.311 attention), and that under blur the scores shrink and the adaptive threshold recovers the motion at the cost of extra
  false positives (each statement is checked against the numbers of the run and marked if it does not hold).
- **Part B (degradation study)**, RealX3D `Hinoki` with real smoke (held-out scene; smoke is an **unseen**,
  haze-like degradation type, the dark channel's best case). Isha's final settings (variant `only_dark_channel`,
  its tuned tau) remove the false motion VGGT4D and Easi3R flag on a static scene (reported: VGGT4D 9.2 % ->
  0.06 %, Easi3R 17.0 % -> 0 %; the demo checks it reproduces these), and VGGT4D re-run with the corrected mask
  (`vggt4d_da`) vs its own (`vggt4d_rerun`): the masks change, the poses and depth barely do.

**Download** both archives from
[OneDrive](https://northeastern-my.sharepoint.com/:f:/g/personal/chatterjee_pre_northeastern_edu/IgCHqoJfEYzUTbrIsjpYgElUAYvt7ZEIu_mF7gLEqzA-UsU?e=ScsEne)
(`demo_assets.tar.gz`, `hinoki_demo.tar.gz`) and extract them into `demo_data/` at the repo root:
```bash
mkdir demo_data
tar -xzf demo_assets.tar.gz -C demo_data      # -> demo_data/demo_assets/{cache,results}
tar -xzf hinoki_demo.tar.gz -C demo_data      # -> demo_data/hinoki_demo/cache
```
(`tar` is built into Windows 10 and later, in PowerShell or cmd.) Do not move anything inside: `demo_assets/results`
sits next to `cache/`, and the demo links it in at run time (`demo_out/_cache_root`: links, or a directory
junction on Windows, or a copy, plus a copy of `results/`), so the downloaded files are never modified.

**Install and run** (Python 3.10+, from the repo root; CPU-only requirements, no torch):
```bash
python -m venv .venv-demo
```
```bash
source .venv-demo/bin/activate               # Windows: .venv-demo\Scripts\activate
```
```bash
pip install -r requirements-demo.txt         # numpy, scipy, matplotlib, pyyaml
```
```bash
python -m scripts.demo --data demo_data --out demo_out
```
`--parts A` or `--parts B` runs one part, `--frames N` sets the figure columns (default 3). Expected runtime:
about a minute on a laptop CPU (most of it the geometric score of Part A), under 2 GB of RAM. Outputs in
`demo_out/`:

| file | content |
|---|---|
| `part_a_sintel.md` | Part A: what each score is, the metrics table, the four findings checked on the run |
| `part_a_clean.png`, `part_a_motion_blur_3.png` | frames × rows: image, GT motion, degradation score, each score's mask (fixed / adaptive) |
| `part_a_metrics.csv` | IoU, miss rate, FPR, AP, AUROC, mean score on moving pixels, per score / condition / threshold |
| `part_b_hinoki.md` | Part B: FPR before / after the correction (checked against the reported numbers), rerun vs da masks and pose / depth rows |
| `part_b_hinoki.png` | smoke image, clean-capture image, degradation map, VGGT4D and Easi3R masks before / after |
| `part_b_rerun_vs_da.png` | the masks VGGT4D's stage 2 used: its own vs the corrected one |
| `part_b_fpr.csv` | the FPR numbers |

**Full mode (GPU, not run by the demo)**: the commands that produce these caches and JSON files from the
datasets (configs/paths_<name>.yaml as in [Setup](#setup); `run/pipeline.sh` runs all of them as SLURM jobs).
Sintel (Preeta; the fits need every Sintel train scene, not only temple_2):
```bash
python -m run.cache_vggt4d --paths <cfg> --dataset sintel                                  # VGGT4D caches (GPU)
python -m scripts.make_degraded --paths <cfg> --conditions dynamic__motion_blur_3          # degraded frames
python -m run.cache_vggt4d_degraded --paths <cfg> --condition dynamic__motion_blur_3       # (GPU)
python -m data.sintel_masks --paths <cfg> --model vggt4d                                   # GT motion masks
python -m run.cache_degscore --paths <cfg> --datasets sintel && python -m scripts.fit_degscore --paths <cfg>
python -m eval.fusion --paths <cfg> --model vggt4d --include_degraded    # fits the scale, sigma, fusion
python -m scripts.tune_mask_threshold --paths <cfg> --model vggt4d --score_key vggt4d_global   # and geometric, fused_rule_mean, fused_lr_deg
python -m eval.adaptive_threshold --paths <cfg> --model vggt4d --score_key vggt4d_global       # same keys
python -m eval.run_mask_eval --paths <cfg> --model vggt4d --score_key vggt4d_global --condition dynamic__motion_blur_3 --adaptive_threshold
```
RealX3D Hinoki (Isha; `cache_vggt4d_corrected` needs `degscore_model.json` in `<cache_root>/results/`):
```bash
python -m run.cache_vggt4d --paths <cfg> --dataset realx3d --conditions smoke --scenes Hinoki --split train   # and --split val
python -m run.cache_degscore --paths <cfg> --datasets realx3d --scenes Hinoki
python -m run.cache_vggt4d_corrected --paths <cfg> --datasets realx3d --scenes Hinoki --variant=only_dark_channel
python -m eval.run_realx3d_eval --paths <cfg> --model vggt4d_rerun                                           # and --model vggt4d_da
```

**Model weights and the code we build on**:
- VGGT-1B weights: [facebook/VGGT-1B on Hugging Face](https://huggingface.co/facebook/VGGT-1B); code:
  [facebookresearch/vggt](https://github.com/facebookresearch/vggt)
- VGGT4D (training-free motion masks from VGGT's attention): [3DAgentWorld/VGGT4D](https://github.com/3DAgentWorld/VGGT4D)
  (commit under [External code versions](#external-code-versions)); it runs on a VGGT-1B checkpoint, set as
  `vggt4d_ckpt` in the paths config (ours: `ckpts/model_tracker_fixed_e20.pt`, see `run/cache_vggt4d.py`)
- Easi3R: [Inception3D/Easi3R](https://github.com/Inception3D/Easi3R), on DUSt3R
  ([naver/dust3r](https://github.com/naver/dust3r)) with the ViT-Large 512 DPT checkpoint
  [DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth)

## Setup
1. conda create -n prcv python=3.10 -y && conda activate prcv
2. Install PyTorch for your CUDA version (pytorch.org)
3. pip install -r requirements.txt
4. VGGT: git clone https://github.com/facebookresearch/vggt.git ../vggt && pip install -e ../vggt
5. VGGT4D and Easi3R: clone next to this repo (../VGGT4D, ../Easi3R); Easi3R install steps: see
   [Easi3R (motion-mask baseline)](#easi3r-motion-mask-baseline)
6. Create `configs/paths_<yourname>.yaml` (git-ignored) with your paths:
   ```yaml
   realx3d_root: /path/to/RealX3D
   sintel_root:  /path/to/MPI-Sintel          # contains training/
   tum_root:     /path/to/TUM-RGBD            # contains rgbd_dataset_freiburg3_*/
   cache_root:   /path/to/cache               # all caches, results and figures are written here
   vggt4d_root:  ../VGGT4D
   vggt4d_ckpt:  /path/to/VGGT4D/ckpts/model_tracker_fixed_e20.pt
   easi3r_root:  ../Easi3R                    # optional, this is the default
   ```

## Running everything (all weeks, one command)
The pipeline targets Northeastern's Explorer SLURM cluster. `$WORK/env.sh` is your own environment setup
script (not in the repository; override with `ENV_SETUP`), and `configs/paths_isha.yaml` stands for your own
paths config.

`run/pipeline.sh` submits every run of Weeks 1-4 (RealX3D, Sintel and TUM; VGGT, VGGT4D and Easi3R) as SLURM
jobs with dependencies. Run it from the repo root on a login node:
```
source $WORK/env.sh
python -m run.pipeline_check --paths configs/paths_isha.yaml      # what exists already, plus blocking problems
bash run/pipeline.sh configs/paths_isha.yaml --dry-run            # print the sbatch commands
bash run/pipeline.sh configs/paths_isha.yaml                      # submit (~22 jobs, most of them arrays)
squeue --me                                                       # logs: logs/pipe_<step>_<job>_<task>.out
```
- **Dependencies:** a step starts once the steps it needs have ended. It still starts if one of them failed;
  the analysis steps use whatever exists and say what is missing.
- **Rerunning:** every step skips outputs that already exist, so after fixing a failure you can submit again,
  either everything or only some steps (`--only "fit_degscore corrected"`, `--skip ...`).
- **Config:** it needs `sintel_root` and `tum_root` as well as the RealX3D / VGGT4D keys, because Week 4 fits on
  Sintel / TUM caches under the same `cache_root`.
- **Environment:** every step uses `source $WORK/env.sh` (override with `ENV_SETUP`; `EASI3R_ENV` sets a
  separate Easi3R env).
- **Partitions:** `courses-gpu` / `gpu:v100-sxm2:1` for GPU jobs and `short` for CPU jobs (override with
  `GPU_PARTITION`, `GPU_GRES`, `CPU_PARTITION`). At most `GPU_MAX`=4 tasks of an array run at once.
- **Where things are defined:** the step bodies are in `run/pipeline_steps.sh`, and the dependency graph is at
  the top of `run/pipeline.sh`.

### Faster: `--pool` (6 GPUs instead of 2)
The QOS counts every array task as a job (`courses-gpu`: 2 running; `gpu`: 4 running, 8 submitted), so the
arrays above run ~2 GPUs at a time. With `--pool`, the GPU steps are instead run by 6 long-lived workers (4 on
`gpu` at 8 h, 2 on `courses-gpu` at 24 h; `POOL_SLOTS` changes this). Each worker repeatedly takes the next
unit (one task of a GPU step) whose prerequisites are finished, and queues its own successor so the slot keeps
going past its time limit. The CPU steps wait on small held "gate" jobs that the workers release once a GPU step
is finished. Running tasks from an earlier submission are adopted rather than started twice.
```
bash run/pipeline.sh configs/paths_isha.yaml --pool --dry-run
bash run/pipeline.sh configs/paths_isha.yaml --pool
bash run/pool_worker.sh --status logs/pool_<time>     # per step: ok / failed / running / left, + gates
```
- Logs: workers write to `logs/pipe_worker_<job>.out`, and each unit to `logs/pool_<time>/units_log/<step>.<task>.log`.
- A failed unit counts as finished (as with `afterany`). To rerun it, delete
  `logs/pool_<time>/done/<step>.<task>`; if no worker is left, submit one with
  `sbatch $(cat logs/pool_<time>/sbatch_courses-gpu-1) run/pool_worker.sbatch $PWD/logs/pool_<time> courses-gpu-1`.
- Because the scripts write their cache files atomically (`run/npz_io.py`), a worker killed at its time limit
  cannot leave a half-written file behind.

## External code versions
- vggt: a288dd0f14786c93483e45524328726ab7b1b4ce
- VGGT4D: c7af95a43686380fe57e766544ce0ac7a387c128
- Easi3R: 146a77d  (checkpoint: `DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth`; SAM2 `sam2.1_hiera_large.pt` only
  with `--sam2_refine`). Each Easi3R cache also stores the commit it was made with (`easi3r_commit`).

Environments the reported results were produced with (Explorer cluster, Tesla V100-SXM2-32GB GPUs):

| Who / what | Python | PyTorch | numpy |
|---|---|---|---|
| Isha: VGGT / VGGT4D caches, real + synthetic RealX3D Easi3R, corrected VGGT4D, all evaluation | 3.11.18 | 2.7.1+cu118 | 1.26.4 |
| Preeta: Sintel / TUM Easi3R caches (clean and degraded) | 3.10 | 2.5.1+cu121 | 1.26.4 |

The two PyTorch versions differ; Easi3R loads the DUSt3R checkpoint under both (torch >= 2.6 needs the
`argparse.Namespace` allowlist in `run/easi3r_model.py`), and the difference is not expected to change results.

## Cache format (one .npz per sequence)
`<cache_root>/<model>/<dataset>/<sequence>.npz`, with `<model>` in `vggt | vggt4d | easi3r` and `<sequence>`
= `<condition>__<scene>__<split>` for RealX3D (split `train` = degraded capture, `val` = clean reference of
the same views) or `<scene>` for Sintel / TUM (`<scene>__<condition>` for a synthetic degraded condition, see
[Degraded dynamic sequences](#degraded-dynamic-sequences-week-3)). S frames (20-30, subsampled), H x W = model
resolution.

| field | shape / type | in |
|---|---|---|
| `extrinsic` | (S,3,4) w2c, OpenCV | all |
| `intrinsic` | (S,3,3) at model resolution | vggt, vggt4d |
| `depth`, `depth_conf` | (S,H,W) f32 | vggt, vggt4d |
| `world_points` / `world_points_conf` | (S,H,W,3) f16 / (S,H,W) | vggt, vggt4d |
| `images` | (S,3,H,W) uint8 | all |
| `gt_c2w`, `gt_K`, `gt_wh` | (S,4,4) OpenCV (RealX3D: laser frame, metres), (3,3), (2,) on-disk res | all |
| `frame_names`, `condition`, `scene`, `split`, `dataset`, `runtime_s`, `cache_version` | metadata | all |
| `extrinsic_stage1`, `cam2world` | poses before / after VGGT4D's mask refinement | vggt4d |
| `dynamic_score` | (S,H,W) f16, VGGT4D's normalised dynamic map (main signal) | vggt4d |
| `dyn_score_token`, `dyn_map_raw` | (S,h_tok,w_tok) after / before clustering | vggt4d |
| `dyn_threshold`, `dyn_mask_stage1`, `dyn_mask_refined` | multi-Otsu threshold, (S,H,W) uint8 masks | vggt4d |
| `layer_{qq,kk,qk}_{mean,std}` | (S,24,h_tok,w_tok) f16, raw per-global-layer attention stats (v2) | vggt4d |
| `term_{mean1,var1,mean2,mean3,var3}` | (S,h_tok,w_tok) f32, VGGT4D's five terms before min-max (v2) | vggt4d |
| `dynamic_score*`, `easi3r_term_*`, `dynamic_mask_easi3r`, ... | see [Easi3R caching](#caching-1) | easi3r |

Sintel / TUM extras: `frame_indices`; Sintel `pass_name`, `gt_K_per_frame`; TUM `timestamps`, `stride`,
`max_dt`. Full docstrings: `run/cache_vggt.py`, `run/cache_vggt_dynamic.py`, `run/cache_vggt4d.py`,
`run/cache_easi3r.py`.

### Per-layer attention statistics (VGGT4D cache v2)
VGGT4D's dynamic score uses fixed layer bands (q.q mean over layers 3-7 and 17-21, q.q spatial std over
18-19, k.k mean and q.k spatial std at layer 0). `run/vggt4d_layers.py` computes the same statistics for
every one of the 24 global layers separately, raw (no min-max), with VGGT4D's source window
(+-2, 4, 6 frames), so the Week 3 layer-wise study can see which layers respond to motion vs degradation.
`tests/test_vggt4d_layers.py` checks them against a copy of VGGT4D's own code. Version-1 caches are
recomputed automatically; to refresh everything:
```
mkdir -p logs && sbatch run/cache_vggt4d_layers.sbatch     # 9 RealX3D conditions x 2 captures + Sintel + TUM
```
(`--no_layer_stats` skips them.)

## Held-out split
`configs/splits.yaml`, read through `data/splits.py` (`partition(dataset, scene)` -> `train | heldout`,
`use_for_tuning(...)`). Split by scene (by scene family for Sintel), never by sequence, so the clean and
degraded captures of a scene are always together. Sintel: 16 train / 7 held-out (cave, market, temple);
TUM: 4 / 2 (walking_rpy, sitting_xyz). RealX3D: 10 train / 8 held-out scenes, frozen in `configs/splits.yaml`
(held out: BlueHawaii, Chocolate, GearWorks, Hinoki, MilkCookie, Popcorn, Sculpture, Ujikintoki). Unseen degradation type (never used for tuning): RealX3D
`smoke` + synthetic `haze`.

## Signal check (clean vs degraded, static scenes)
```
python scripts/signal_check_all.py --paths configs/paths_isha.yaml        # table, train-partition scenes
python scripts/signal_check.py --paths configs/paths_isha.yaml --scene <scene>     --entries lowlight:val lowlight:train                                   # figure for one scene
```
Writes `<cache_root>/analysis/signal_check_{all,by_condition}.csv`: score shift, fraction above the clean
capture's 90th percentile, VGGT4D mask rates (all false positives on static scenes) and, with v2 caches,
per-layer effect sizes (degraded - clean) / std_clean.

## Degradation study on static scenes (Week 2)
Real RealX3D degradations, plus synthetic degradations of the clean RealX3D captures (every pixel stays
GT-static, and the clean cache of the same frames is the severity-0 reference). Names and layout:
`data/static_synth.py`. Conditions are `static__<type>_<severity>[__<mode>]`. There are three studies:
- `sweep`: 6 types x severities 1-5 on the whole sequence (30 conditions)
- `temporal`: severities 3 and 5 on frame 10 only (`__frame10`, 12 conditions)
- `patch`: severities 3 and 5 in a centre patch covering 1/16 of the image, on every frame (`__patch`, 12 conditions)

Each scene uses one clean (val) capture: the first condition in `SOURCE_PRIORITY` that has the scene and a
clean VGGT4D cache. The synthetic frames and caches live in their own dataset folder (`realx3d_synth`), so
nothing that globs `<cache_root>/<model>/realx3d/` sees them.
```
# 0. clean captures cached (VGGT + VGGT4D: run/cache_realx3d_array.sbatch); Easi3R on both RealX3D captures:
sbatch run/cache_easi3r.sbatch configs/paths_isha.yaml --dataset realx3d --split train
sbatch run/cache_easi3r.sbatch configs/paths_isha.yaml --dataset realx3d --split val
# 1. degraded frames + caches, one condition per array task (54 conditions), per model
N=$(python -m scripts.make_degraded_static --list_conditions --studies sweep temporal patch | wc -l)
mkdir -p logs
for M in vggt4d vggt easi3r; do
  sbatch --array=0-$((N-1))%4 -J ss_$M run/cache_static_synth_array.sbatch configs/paths_isha.yaml $M
done
# 2. pose / depth / geometry tables (real captures and synthetic)
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt4d
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt   --dataset realx3d_synth
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt4d --dataset realx3d_synth
# 3. the study (CPU): every section, train-partition scenes
python -m scripts.degradation_study --paths configs/paths_isha.yaml
```
Step 1 can also run without SLURM: `python -m scripts.make_degraded_static --paths ... --studies sweep`,
then `python -m run.cache_static_synth --paths ... --model vggt4d --studies sweep`. Both accept `--dry_run`.
Haze uses the laser-scan GT depth, resized to the image.

`scripts/degradation_study.py` writes `<cache_root>/analysis/degradation_study/`:

| section | question | main columns |
|---|---|---|
| `real_geometry` | effect of each real degradation on pose / depth / geometry | `delta`, `rel_change`, `frac_worse` (degraded - clean capture of the same views) |
| `real_masks` | false-positive rate of the VGGT4D / Easi3R masks on static scenes, per real degradation | `fpr_clean`, `fpr_deg`, `delta_fpr`, `shift_auroc` |
| `sweep` | how the FPR and pose / depth / geometry change with severity | per (type, severity), severity 0 = clean; `figures/sweep_*.png` |
| `temporal` | does one bad frame make false motion only on that frame, or spill over? | `fpr_frame`, `fpr_others`, `spill_fpr_others`, `all_fpr_*` (same severity on every frame); `temporal_pose.csv` (camera error of the bad frame) |
| `patch` | do false positives land on the degraded patch? | `fpr_in` / `fpr_out`, `iou_fp_patch` (vs the clean baseline `iou_fp_patch_ref`), `frac_fp_in_patch` (chance = `patch_frac`), `patch_auroc` |

Mask specs (`--specs model:score_key[@threshold]`): the binary masks (`dyn_mask_stage1`, `dyn_mask_refined`,
`dynamic_mask_easi3r`) are used as they are. Float scores (`dynamic_score`, `easi3r_global`,
`dynamic_score_unnorm`, ...) are thresholded at `@t`, or else at the tuned value in
`results/thresholds.json`. Without either, a float score only gets the threshold-free `shift_auroc` /
`patch_auroc` (P(degraded pixel scores above clean), 0.5 = no effect). Tests:
`python -m pytest tests/test_static_synth.py -q`.

## Degradation mistaken for motion, layer-wise study, failure cases (Week 3)
All three scripts run on the CPU and read the caches and the Week 2 study's CSVs. Run
`scripts.degradation_study` first.
```
python -m scripts.confusion_degradation --paths configs/paths_isha.yaml    # degraded static regions -> motion
python -m scripts.layer_study           --paths configs/paths_isha.yaml    # which layers respond to degradation
python -m scripts.failure_cases         --paths configs/paths_isha.yaml    # qualitative figures
```
| Script | Question | Output (`<cache_root>/analysis/...`) |
|---|---|---|
| `confusion_degradation` | How often are degraded static pixels labelled as motion, per type and severity, on real RealX3D and synthetic scenes? One table across all studies, with a `region` column (`all`, `degraded_frame` / `other_frames`, `patch` / `outside_patch`). Real conditions are mapped to degradation families (`lowlight` -> `low_light`, `motion_strong` -> `motion_blur` with severity `strong`, `smoke` -> `haze`). | `confusion/degradation_as_motion.csv` (+ `_scenes.csv`), `figures/degradation_as_motion_<spec>.png` |
| `layer_study` | Which attention cues respond to degradation? Compares each per-layer VGGT4D statistic (`layer_*`, cache v2), VGGT4D's raw `term_*` and Easi3R's `easi3r_term_*` between a degraded cache and its clean reference. Columns: `effect` (standardised mean shift), `shift_auroc` / `shift_strength`, `in_vggt4d_band` (one of the layers VGGT4D's score uses). For the frame and patch studies: `loc_auroc` (does the cue mark where the degradation is?) and `effect_in` / `effect_out`. | `layer_study/layer_{effects,summary,ranking}.csv`, `figures/layers_<source>_<model>.png` |
| `failure_cases` | The worst cases per spec and study (ranked by `delta_fpr`; frame study by the bad frame, patch study inside the patch). Each case shows the clean and degraded image, both masks (false positives in orange, degraded region outlined) and the score. | `failure_cases/<spec>/*.png`, `failure_cases/failure_cases.csv` |

The motion side of the layer study (Preeta) can write the same `layer_effects.csv` columns, with a motion contrast
(GT-dynamic vs static tokens) instead of degraded vs clean, so the two tables can be joined on
(model, field, layer). Tests: `python -m pytest tests/test_week3_degradation.py -q`.

## Degradation-aware masking (Week 4)
A per-pixel degradation score built from image cues removes motion-mask pixels that are explained by
degradation. The corrected masks are then fed back into VGGT4D's masked attention. Freeze the RealX3D split
first (`python -m data.splits`): fitting and tuning read only train-partition scenes, and the final numbers
come from the held-out ones.
```
python -m run.cache_degscore         --paths configs/paths_isha.yaml       # 1. cues for every cache (CPU, --shard/--n_shards)
python -m scripts.fit_degscore       --paths configs/paths_isha.yaml       # 2. fit the score + tune tau (CPU)
sbatch --array=0-3 run/cache_vggt4d_corrected.sbatch configs/paths_isha.yaml   # 3. VGGT4D stage 2, corrected vs own mask (GPU)
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt4d_rerun [--dataset realx3d_synth]   # 4. evaluate
python -m eval.run_realx3d_eval --paths configs/paths_isha.yaml --model vggt4d_da    [--dataset realx3d_synth]
python -m eval.run_dynamic_eval --paths configs/paths_isha.yaml --model vggt4d_da    [--condition dynamic__haze_3]   # same for vggt4d_rerun
python -m scripts.final_degradation_eval --paths configs/paths_isha.yaml   # 5. held-out tables + cue ablations
```
- **Cues** (`degscore/cues.py`): computed at VGGT's grid from the `images` / `depth_conf` of the VGGT4D (else
  VGGT) cache. Each is oriented so that higher = more degraded.

  | Cue | Measures |
  |---|---|
  | `blur` | −log Laplacian variance |
  | `dark_channel` | haze |
  | `darkness` | low light |
  | `clipping` | exposure |
  | `noise` | Immerkær σ |
  | `vggt_conf` | −log VGGT confidence |

  Written to `<cache_root>/degscore/<dataset>/<sequence>.npz`.
- **Labels** (`degscore/data.py`): a pixel's label comes from how its frames were made.
  - Degraded: RealX3D degraded captures, synthetic whole-sequence conditions, and the degraded region of
    frame / patch conditions.
  - Clean: RealX3D clean captures and clean Sintel / TUM, so motion is not learned as degradation.
- **Score** (`degscore/scorer.py`, `scripts/fit_degscore.py`): a class-balanced logistic regression on the
  standardised cues (`full`), plus a learning-free `rule` variant (the maximum over cues of each cue's
  percentile among clean pixels). Ablations: `-<cue>` drops one cue, `only_<cue>` keeps one. Every variant is
  fitted and saved to `results/degscore_model.json`; the fit report is `results/degscore_fit.csv`.
- **Correction**: `correct_mask(M, d, tau) = M & (d <= tau)`. `tau` is tuned for each variant and each mask
  spec, pooled over train sequences. It is the value with the lowest FPR on degraded static scenes whose Sintel
  miss rate (GT-dynamic pixels lost) rises by at most `--miss_budget` (0.02). Without Sintel ground truth,
  `tau` may also leave at most `--clean_budget` (5 %) of clean pixels above it. This stops a variant that cannot
  tell degraded from clean pixels from wiping every flag. The curves are written to `results/degscore_tau.csv`.
- **Feedback** (`run/cache_vggt4d_corrected.py`): VGGT4D's masked stage 2 is rerun on the cached `images`,
  once with the corrected mask (`vggt4d_da`) and once with its own stage-1 mask (`vggt4d_rerun`), so both
  runs get identical inputs. The output uses the same fields as `cache_vggt4d.py`, so the evaluation scripts
  read it with `--model vggt4d_da`. To feed in other masks (for example the fused ones), use
  `--mask_dir <dir>` (`<dir>/<dataset>/<sequence>.npz`, field `mask`) with `--tag fused`. For an ablation, use
  `--variant=-blur --tag da_noblur --no_baseline`. The pipeline's `corrected` step uses `only_dark_channel`
  (override with `DA_VARIANT=<variant>`), chosen on train data from `results/degscore_tau.csv`: it is the only
  variant that lowers the static FPR within the miss budget (VGGT4D 5.1 % -> 4.3 %, Easi3R 19.0 % -> 12.9 %,
  Sintel miss +1 point at most). The `full` score's tuned `tau` removes nothing: whole-frame degradations make
  real motion score as degraded as false motion, so every lower `tau` loses real motion faster than false flags.
- **Final evaluation** (`scripts/final_degradation_eval.py`, held-out by default, unseen types in their own
  `unseen` column). Output goes to `<cache_root>/analysis/final_degradation/`:

  | Section | What it measures | Output |
  |---|---|---|
  | `score` | AUROC of each variant, degraded vs clean pixels, by type and severity | `score_auroc.csv`, `figures/ablation_auroc.png` |
  | `masks` | static FPR, Sintel IoU and miss rate, before → after correction | `masks*.csv` |
  | `downstream` | paired pose / depth / geometry, `vggt4d_<tag>` vs `vggt4d_rerun` | `downstream*.csv` |
- **For the fusion step (Preeta):** `sequence_score(cache_root, dataset, name, load_model(cache_root)["scorers"]["full"])`
  returns the (S,H,W) degradation score of any cached sequence.
- Tests: `python -m pytest tests/test_degscore.py -q`.

## Dynamic-scene datasets (Sintel, TUM RGB-D)

Loaders: `data/sintel.py`, `data/tum.py` (same interface as `data/realx3d.py`: a sequence dataclass with
`image_paths`, `c2w` (N,4,4) camera-to-world in OpenCV axes, `K` (3,3) at on-disk resolution,
`frame_names`, `depth_paths`, plus `load_gt_depth`). Shared subsampling lives in `data/subsample.py`.

### Paths config keys
Add these to your `configs/paths_<name>.yaml` (next to `realx3d_root` / `cache_root`):
```yaml
realx3d_root: /path/to/RealX3D
sintel_root:  /path/to/MPI-Sintel          # contains training/
tum_root:     /path/to/TUM-RGBD            # contains rgbd_dataset_freiburg3_*/
cache_root:   /path/to/cache
```

### Expected layout
```
<sintel_root>/training/final/<scene>/frame_0001.png      # MPI-Sintel-complete.zip
<sintel_root>/training/camdata_left/<scene>/frame_0001.cam   # MPI-Sintel-depth-training-*.zip,
<sintel_root>/training/depth/<scene>/frame_0001.dpt          #   unzipped into the same root

<tum_root>/rgbd_dataset_freiburg3_{walking_static,walking_xyz,walking_halfsphere,walking_rpy,
                                   sitting_static,sitting_xyz}/
    rgb/  depth/  rgb.txt  depth.txt  groundtruth.txt    # each .tgz unpacked as-is
```
Scene ids: Sintel uses the folder name (`alley_2`); TUM uses `fr3_<name>` (`fr3_walking_xyz`).

### Conventions
- Sintel: `.cam` extrinsics are world-to-camera (OpenCV axes) and are inverted to c2w; `.dpt` depth is
  in Sintel scene units, 0 / non-finite = invalid. Intrinsics are per frame (`Ks`); `K` is frame 0's.
- TUM: rgb, depth and groundtruth are associated by nearest timestamp, one-to-one, within
  `max_dt` (default 0.02 s); groundtruth `tx ty tz qx qy qz qw` is already c2w in OpenCV axes;
  depth PNG / 5000 = metres; `K` is the fr3 calibration (535.4, 539.2, 320.1, 247.6).
- Subsampling: Sintel takes 30 evenly spaced frames (same rule as RealX3D). TUM takes a contiguous
  window of 30 associated frames at stride 10, about 10 s of the 30 Hz video (`--tum_start` picks where
  it begins). Every fr3 sequence we use is several hundred frames long, so the window always gets
  all 30 frames. Stride 10 is the project default for every TUM cache (VGGT, VGGT4D, Easi3R); it is
  defined once in `data/tum.py` (`DEFAULT_STRIDE`). `--tum_stride` / `--tum_num_frames` still override
  it, but caches of different models must then use the same flags. A warning is printed for any
  sequence with fewer than 20 frames.

### Check the GT conventions (once, after downloading)
Run this once after downloading Sintel / TUM, and before trusting any Sintel or TUM results. It warps frame i
into frame j (offsets 1, 3, 5) using GT depth, intrinsics and poses, and compares the photometric error under
four readings of the poses: current, inverted, OpenGL axes, and both. It also tries depth scaled by 0.2, 0.5,
2 and 5, reads Sintel depth as distance along the ray instead of z (`depth ray`), and for TUM it prints the
rgb / depth / groundtruth timestamp gaps.
```
python -m scripts.check_dynamic_gt_alignment --paths configs/paths_<name>.yaml
python -m scripts.check_dynamic_gt_alignment --paths configs/paths_<name>.yaml --sintel_pass clean --ratio 2
```
Every sequence should print `PASS`, which means `current` has the lowest error by at least `--ratio`
(default 1.5x). A `WARN` means a loader convention (or the data layout) is wrong: look at the figures in
`<cache_root>/figures/gt_alignment/<dataset>/` before going further. All numbers go to
`<cache_root>/results/gt_alignment.csv`. Sintel excludes GT-dynamic pixels (`data/sintel_masks.py`). TUM
has no motion masks, so it is scored with the median error. Defaults: Sintel `alley_2 market_2 temple_2`,
TUM `fr3_walking_xyz fr3_sitting_xyz`. The exit code is 1 on any WARN.

### Caching
```
python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --datasets sintel tum --dry_run
python -m run.cache_vggt_dynamic --paths configs/paths_<name>.yaml --datasets sintel tum
mkdir -p logs && sbatch run/cache_sintel.sbatch configs/paths_<name>.yaml
mkdir -p logs && sbatch run/cache_tum.sbatch configs/paths_<name>.yaml        # TUM stride 10 (default)
```
The SLURM scripts need `CONDA_MODULE` exported (e.g. `anaconda3/<version>`); `PRCV_ENV` defaults to
`$WORK/envs/prcv`. Output: `<cache_root>/vggt/{sintel,tum}/<scene>.npz`, with the same fields as the
RealX3D cache plus `dataset`, `frame_indices`, and for Sintel
`pass_name`, `gt_K_per_frame`; for TUM `timestamps`, `stride`, `max_dt`.
`condition` is `"dynamic"` for both (the dataset is in `dataset`), so `eval/run_realx3d_eval.py`'s
`is_static_scene` marks them as non-static. Degraded variants use `dynamic__<degradation>_<severity>`
([Degraded dynamic sequences](#degraded-dynamic-sequences-week-3)).

### Evaluation (pose, depth, static vs dynamic pixels)
The Sintel / TUM counterpart of `eval/run_realx3d_eval.py`, for the Week 2 motion study:
```
python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt
python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt4d --datasets sintel
python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --datasets tum --max_depth 5
```
Reads `<cache_root>/<model>/{sintel,tum}/*.npz` and writes `<cache_root>/results/dynamic_<dataset>_<model>.csv`,
one row per sequence.
- Pose: `eval.pose.pose_metrics` on `w2c_to_c2w(extrinsic)` vs `gt_c2w` (ATE, RPE, RRA@15, RTA@15, AUC@30,
  `sim3_scale`). For `--model vggt4d`, `stage1_*` columns score `extrinsic_stage1` (poses before VGGT4D's mask).
- Depth: GT from `data.sintel` / `data.tum` for the cached `frame_names` (looked up by name, so the
  subsampling flags don't need repeating), resized with `vggt_like_resize`, then `eval.depth.depth_metrics`
  with one median scale per sequence: `depth_AbsRel`, `depth_delta<1.25`, `depth_RMSE`, `depth_valid_frac`.
- `--max_depth`: GT pixels at or beyond the cap are dropped from the scale fit and the metrics. Defaults:
  **Sintel 70** (scene units, not metres; drops the very far sky, as in the MonST3R-style video-depth protocol)
  and **TUM 10 m** (about the Kinect's useful range). One `--max_depth` value applies to every dataset in
  `--datasets`, so override one dataset at a time. Use `--max_depth 0` for no cap. The CSV records the cap.
- Motion breakdown (Sintel only): GT dynamic masks from `<cache_root>/gt_masks/sintel/<scene>.npz` if its
  frames and resolution match the cache (`gt_mask_source=gt_masks_npz`), else computed with
  `data/sintel_masks.py` (`computed`; `--epe_thresh`, `--no_occlusions` as in `run_mask_eval`).
  `dyn_frac` is the fraction of GT-labelled pixels that are dynamic. `depth_{static,dynamic}_{AbsRel,delta<1.25,n}`
  use the same median scale as `depth_AbsRel`. Pixels without a GT motion label (occluded, last frame of a
  scene) count in neither split.
- Degenerate poses: `gt_path_length` (sum of GT camera-centre steps over the cached frames), `gt_rot_total_deg`,
  `ate_rel` = ATE / gt_path_length (`stage1_ate_rel` for VGGT4D), and `pose_degenerate` = path below
  `--min_path_length` (default 0.1 GT units for Sintel and TUM) or total rotation below `--min_rot_deg`
  (default 0 = off, so a camera that only translates is not flagged). A nearly still camera makes the Sim(3)
  alignment of camera centres ill-posed (ATE ~ 0, AUC@30 ~ 1 or ~ 0.5): leave those out of pose statistics.
- Static-pixel depth scale (Sintel): `depth_staticfit_{AbsRel,static_AbsRel,dynamic_AbsRel}` (+ `delta<1.25`)
  use the median scale fitted on GT-static pixels only, so a character filling half the frame can't pull the
  scale; `depth_scale_all`, `depth_scale_staticfit`, `depth_scale_ratio` = staticfit / all.
- The newer columns above come after all older ones (only `partition` / `unseen_type` stay last).
- Problems are reported in `status` (`ok`, or `<block>: <reason>` for pose / stage1 / depth / motion /
  pose_path / staticfit), and the other blocks still run. An unreadable cache gets a `FAILED: ...` row.
- Held-out split: every row ends with `partition` and `unseen_type`, as in `run_mask_eval` (below).
- Tests: `python -m pytest tests/test_run_dynamic_eval.py -q`

### Motion analysis (Week 2: dynamic content vs pose / depth / masks)
```
python -m data.sintel_masks --paths configs/paths_<name>.yaml --model vggt      # GT masks + motion_stats_sintel.csv
python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt  # (and --model vggt4d)
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --dataset sintel
python -m scripts.motion_analysis --paths configs/paths_<name>.yaml
```
- `data/sintel_masks.py` also saves a **co-moving** mask (`comoving` in `gt_masks/sintel/<scene>.npz`): GT-dynamic
  pixels whose GT flow is below `--comoving_flow_thresh` (1 px) while the camera-only rigid flow is above
  `--comoving_rigid_thresh` (2 px), i.e. objects moving with the camera (native px, like `--epe_thresh`). Per
  scene it writes `<cache_root>/results/motion_stats_sintel.csv`: `dyn_frac`, `comoving_frac`, `comoving_of_dyn`,
  `largest_comp_frac` (largest 8-connected dynamic component / frame area, mean over frames; `_max` too).
- `scripts/motion_analysis.py` reads the `dynamic_*`, `masks_sintel_*` and motion-stats CSVs of every model it
  finds (`vggt`, `vggt4d`, `easi3r`; missing ones are skipped with a note) and writes
  `<cache_root>/results/motion_analysis.md` (+ `motion_analysis_scenes.csv`) and figures in
  `<cache_root>/figures/motion_analysis/`: Spearman ρ of dyn_frac / largest component / co-moving fraction vs
  ATE, RPE, depth AbsRel and mask IoU / miss rate (all scenes and per partition); paired static vs dynamic
  depth AbsRel and the gap vs dyn_frac; small / moderate / large bins (`--bin_thresholds`, default 0.1 0.3);
  TUM walking vs sitting and static vs moving camera, compared with the Sintel trend.
  `--mask_csv <model>=<file>` picks a non-default mask CSV. Pose-degenerate sequences are left out of all
  pose statistics and listed separately (`--min_path_length` / `--min_rot_deg` re-flag them without
  rerunning the eval); static vs dynamic depth is shown under both scale fits (all-pixel / static-pixel),
  mean and median (the overview leads with the median gap). Scenes with `depth_scale_ratio` outside
  `--scale_ratio_range` (default 0.5 2) are left out of every static-pixel-scale statistic (paired table, gap
  correlation, correlations, bin means) and listed separately. Bin tables / plots show `ate_rel` before `ATE`
  and count `n pose` / `n static-px` separately. comoving_frac correlations and bins are skipped (noted) when
  fewer than `--comoving_min_scenes` (3) scenes have `comoving_frac` > `--comoving_min_frac` (0.01).
- Tests: `python -m pytest tests/test_sintel_comoving.py tests/test_motion_analysis.py tests/test_dynamic_eval_path_staticfit.py -q`

### Which VGGT4D layers respond to motion (Week 3)
The motion-side counterpart of `scripts.layer_study`. It needs the clean VGGT4D v2 caches (`layer_*` fields) and
the Sintel GT masks (`python -m data.sintel_masks`, otherwise recomputed). Run `scripts.layer_study` first to get
the motion-vs-degradation comparison.
```
python -m scripts.layers_motion --paths configs/paths_<name>.yaml
```
- Tokens are labelled from the GT masks, using valid pixels only: a token is moving if most of its valid pixels
  are, and tokens with less than `--min_valid_frac` (0.5) valid pixels are dropped. For every (statistic, layer)
  the script reports AUROC, strength = |AUROC − 0.5|·2 and Cohen's d, per scene and pooled per partition.
  Layers are ranked on **train** scenes; heldout results are listed beside them and never used to select layers.
- Comparison: Isha's `analysis/layer_study/layer_summary.csv` (`shift_strength_mean`), or, failing that,
  `analysis/signal_check_all.csv` (`d_<pair>_<stat>_L<l>`). Each layer is classed `motion_only`,
  `degradation_only` or `both`. A response is "high" if it is in the top third of all layers and at least
  `--strength_floor` 0.2 (or `--d_floor` 0.3 for |d|); it is "low" otherwise (bottom third or below the floor).
- Output: `<cache_root>/results/layers_motion.md`, `layers_motion_{scenes,pooled,vs_degradation}.csv`,
  `<cache_root>/figures/layers_motion/{effect_vs_layer,motion_vs_degradation}.png`.
- Tests: `python -m pytest tests/test_layers_motion.py -q`

### Degraded dynamic sequences (Week 3)
Every Sintel / TUM sequence (exactly the frames of its clean VGGT cache) degraded with `degrade.degrade_sequence`,
then cached with VGGT, VGGT4D and Easi3R and evaluated like the clean caches.
```
python -m scripts.make_degraded --paths configs/paths_<name>.yaml --dry_run      # jobs + disk estimate
python -m scripts.make_degraded --paths configs/paths_<name>.yaml                # writes the degraded frames
N=$(python -m scripts.make_degraded --list_conditions | wc -l)                   # 15 for the default grid
mkdir -p logs
sbatch --array=0-$((N-1)) -J deg_vggt   run/cache_degraded_array.sbatch configs/paths_<name>.yaml vggt
sbatch --array=0-$((N-1)) -J deg_vggt4d run/cache_degraded_array.sbatch configs/paths_<name>.yaml vggt4d
sbatch --array=0-$((N-1)) -J deg_easi3r run/cache_degraded_array.sbatch configs/paths_<name>.yaml easi3r
python -m eval.run_dynamic_eval --paths configs/paths_<name>.yaml --model vggt --condition dynamic__haze_3
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --condition dynamic__haze_3
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global \
    --condition dynamic__haze_3
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global \
    --condition dynamic__haze_3
python -m scripts.make_degraded --paths configs/paths_<name>.yaml --cleanup --dry_run   # PNGs that could go
python -m scripts.make_degraded --paths configs/paths_<name>.yaml --cleanup             # once all 3 are cached
```
- Conditions: `degrade.condition_name("dynamic", type, severity)`, e.g. `dynamic__haze_3`. Default grid (all
  flags configurable): `--types motion_blur defocus_blur low_light haze jpeg`, `--severities 1 3 5`,
  `--mode all` = 15 conditions. `gaussian_noise` is no longer in the default grid (low_light's sensor noise and
  gain already cover it) but stays selectable (`--types ... gaussian_noise` or `--conditions dynamic__gaussian_noise_3`). Frame / patch modes add a suffix (`degrade.mode_suffix`):
  `dynamic__haze_3__frame10`, `dynamic__haze_3__patch` (patch on every frame), `dynamic__haze_3__patch_frame10`;
  `parse_condition` ignores it, so `unseen_type` still sees the op. `--conditions <names>` replaces the grid.
- Frames: loaded with the usual loader and flags, then checked against `frame_names` / `frame_indices` of
  `<cache_root>/vggt/<dataset>/<scene>.npz` (`--ref_model`; a missing cache or any difference = `PROBLEM`, exit 1).
  The degradation runs on the native-resolution frames, seed 0 for every sequence; haze uses the GT depth of the
  same frames.
- Output (`data/degraded.py`): `<cache_root>/degraded/<dataset>/<scene>/<condition>/<frame_name>.png`, plus
  `params.json` (type, severity, mode, seed, per_frame, the severity's parameters, config sha1, frames, git
  commit; written last, so its presence means the folder is complete) and, for frame / patch modes,
  `degrade_mask.npz` (`mask` (S,H,W) at native resolution, `mask_vggt` at VGGT's). The parameters of each condition
  also go to `<cache_root>/degraded/conditions/<condition>.json`. Folders are written to a temporary sibling and
  renamed, so concurrent array tasks are safe; existing folders are skipped unless `--overwrite`.
- Loading: `data.sintel.load_sequence(..., condition=c, degraded_root=<cache_root>/degraded/sintel)` (same in
  `data.tum`) gives the clean sequence (frames, GT poses, intrinsics, depth paths) with `image_paths` in the
  degraded folder and `name = <scene>__<condition>`. It raises if the folder was made for other frames.
- Caching: `--condition <c>` in `run/cache_vggt_dynamic.py`, `run/cache_easi3r.py` and
  `run/cache_vggt4d_degraded.py` (VGGT4D: Isha's `run/cache_vggt4d.py` functions in a loop over degraded
  sequences; her script still makes the clean caches) writes `<cache_root>/<model>/<dataset>/<scene>__<c>.npz`
  with `condition = c` and `degrade_params` (params.json as a string). Clean caches are unchanged.
  Easi3R checks frames against the clean VGGT cache, so it doesn't wait for the degraded one.
- Lite caches (`run/lite_cache.py`; default with `--condition`, `--no_lite` for full ones; clean caches are always
  full): only what the degraded evaluations read. Every model keeps the GT / frame fields; VGGT keeps `extrinsic`,
  `intrinsic`, `depth`, `depth_conf`; VGGT4D also `extrinsic_stage1`, `dynamic_score`, `dyn_score_token`,
  `dyn_threshold`, `dyn_mask_stage1` / `dyn_mask_refined`, the five `term_*` (`vggt4d_global`) and `images`
  (uint8: `run/cache_degscore.py` computes the degradation cues from the degraded pixels of the VGGT4D cache);
  Easi3R drops only `dynamic_score_raw` (`easi3r_term_*` for `easi3r_global`, `dynamic_score`,
  `dynamic_score_unnorm` and `dynamic_mask_easi3r` stay: the pipeline's mask eval, tuning and Week 4 read them).
  Dropped: `world_points(_conf)`, VGGT's `images`, `layer_*` per-layer stats, `dyn_map_raw`, `cam2world`.
  `depth` / `depth_conf` are float16 (readers cast to float32). Files carry `lite=True` and `lite_dropped`.
  VGGT4D still computes the layer stats (the `term_*` need them) and counts a lite file as current, a full
  one too; `--no_lite` recomputes over a lite file. `scripts/mask_figures.py --condition <c>` takes images from
  the degraded caches, else the degraded PNGs, else the clean cache (marked "CLEAN images").
- Frame cleanup: `make_degraded --delete_frames_for <c> ...` (or `--cleanup` for the whole grid / `--conditions`)
  deletes a condition's PNGs only once caches of every `--models` model (default all three) exist for every
  sequence of `--datasets` / `--scenes` with the folder's frames; otherwise nothing of that condition goes and the
  missing caches are listed (`--dry_run` only reports). `params.json` (+ `frames_deleted`) and `degrade_mask.npz`
  stay. The frames can be regenerated exactly: the degradation is a function of the clean frames, the condition's
  parameters and the seed, all in `params.json` (with the degradations config's sha1), and `pixel_sha1` records
  each frame's pixels; `--conditions <c> --regenerate` rewrites them and reports any frame that differs (e.g.
  after editing `configs/degradations.yaml`). Without `--regenerate` deleted folders are skipped, and the caching
  scripts skip sequences whose cache exists, so a re-run array task is a no-op after a cleanup.
- SLURM: `run/cache_degraded_array.sbatch <config> <model>` runs one condition per array task (line
  `SLURM_ARRAY_TASK_ID + 1` of `--list_conditions`; `DEGRADE_GRID` env = grid flags, `DATASETS` env, default
  `sintel tum`): makes that condition's frames if missing, then caches both datasets; existing caches are skipped
  and no model is loaded when nothing is left. `run/make_degraded_array.sbatch` makes only the frames (CPU).
- Evaluation: `--condition <c>` in `run_dynamic_eval`, `run_mask_eval` and `tune_mask_threshold` reads only the
  `<scene>__<c>.npz` caches and writes the usual CSV names to `<cache_root>/results/<c>/`. Without `--condition`
  only the clean caches (no `__` in the name) are read, so degraded caches in the same folder never mix into clean
  results, the easi3r_global scale fit, `data/sintel_masks.py` or threshold tuning. Thresholds stay the clean
  ones: `tune_mask_threshold --condition` tunes nothing and evaluates at both clean thresholds of
  `threshold_tuning.json` (`--rule` defaults to the clean run's), writing `masks_..._tuned.csv` and
  `threshold_summary.csv` (+ `condition`, `threshold_source=clean`) to `results/<c>/`; `run_mask_eval --condition`
  reads the clean threshold of the model and `--score_key` from `results/thresholds.json` (an error if there is
  none, unless the field is a binary mask; `--dyn_thresh` overrides it; rows get `threshold_source`). A derived
  score's scale must already be fitted on the clean caches.
- `--dry_run` prints the jobs and a disk estimate (PNG size measured on the first frame of each dataset at each
  type's highest severity; lite cache size = compressed size of the kept fields of up to 8 existing clean caches,
  depth / conf halved for float16, else nominal; `--full_caches` estimates `--no_lite` caches). Default grid on the
  full data (23 Sintel + 6 TUM sequences): 15 conditions x 29 = 435 degraded sequences per model, 13,050 PNGs;
  15 array tasks per model, 45 GPU tasks for the three models (+ 15 optional CPU tasks for the frames). Nominal
  disk (no data, run `--dry_run` for measured numbers): ~8.6 GB PNGs (until `--cleanup`), ~5.7 / 13 / 22 GB of
  lite VGGT / VGGT4D / Easi3R caches (~41 GB; full caches would be ~29 / 38 / 28 GB).
- Tests: `python -m pytest tests/test_degraded_dynamic.py tests/test_degraded_lite.py -q` (fake Sintel / TUM, fake
  VGGT, VGGT4D v2 and Easi3R).

### Degradation vs motion on the dynamic scenes (Week 3)
```
python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --list_commands   # missing eval CSVs
python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --run_missing     # runs them, then reports
```
- Each degraded condition vs the clean results of the same model on the same (paired) scenes, in both directions:
  motion missed (miss rate on GT-moving pixels, IoU, AP, AUROC) and degradation mistaken for motion (FPR on
  GT-static pixels; the static Sintel scenes `mountain_1`, `sleeping_1`, `sleeping_2` on their own). Masks:
  `vggt4d_global` and `easi3r_global` at their clean `results/thresholds.json` thresholds (never re-tuned). Pose /
  depth (`vggt`, `vggt4d`; Sintel + TUM): `ate_rel`, `RPE_rot_deg` (pose-degenerate scenes skipped),
  `depth_AbsRel` and Sintel's static / dynamic-pixel AbsRel. Train and heldout separately; `haze` flagged unseen.
- Frame / patch conditions (if any): new false positives and misses inside vs outside the degraded region
  (`degrade_mask.npz`), IoU of the new false positives with the region, read from the caches.
- Output: `<cache_root>/results/degradation_motion.md`, `degradation_motion_{masks,geometry,regions}[_scenes].csv`,
  `<cache_root>/figures/degradation_motion/` (severity curves and type x severity heatmaps per model and metric).
- Tests: `python -m pytest tests/test_degradation_motion.py -q`.

## Motion-mask evaluation
GT dynamic masks for Sintel (`data/sintel_masks.py`): a pixel is dynamic when GT optical flow and the
rigid flow from GT depth + GT poses differ by more than `--epe_thresh` px (native resolution, default
1.0), resized to VGGT's resolution with `vggt_like_resize`. Occluded / invalid-flow pixels, invalid depth
and the last frame of each scene (no forward flow) are marked invalid and ignored. RealX3D scenes are
static, so every pixel is GT-static (only the false-positive rate is defined).

Needs `<sintel_root>/training/{flow,occlusions,invalid}/<scene>/` from MPI-Sintel-complete.zip.
```
python -m data.sintel_masks --paths configs/paths_<name>.yaml --model vggt        # optional: inspect GT masks
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --dataset sintel
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --dataset realx3d
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --score_key dynamic_score_unnorm --dyn_thresh 0.1
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --score_key dynamic_mask_easi3r
```
Reads `--score_key` (default `dynamic_score`) (S,H,W) from `<cache_root>/<model>/<dataset>/*.npz`. A float
score is dynamic where score > `--dyn_thresh` (default 0.5). A binary mask is used as is and the threshold
is ignored: a bool field such as `dynamic_mask_easi3r`, or a 0/1 integer field such as VGGT4D's uint8
`dyn_mask_stage1` / `dyn_mask_refined`. Writes
`<cache_root>/results/masks_<dataset>_<model>[__<score_key>][__t<dyn_thresh>].csv`: the suffixes appear only
for a non-default score key / threshold (no `__t` for binary masks), so the default name is unchanged and
runs don't overwrite each other. Columns `score_key` and `dyn_thresh` (NaN for binary masks) record both. One row per frame
(`level=frame`) and per sequence (`level=sequence`): IoU, FPR (GT-static pixels flagged dynamic), miss rate
(GT-dynamic pixels predicted static), pooled over frames and as `*_frame_mean`. Undefined values (e.g. miss
rate on a frame with no GT motion) are NaN, never 0.

Held-out split ([Held-out split](#held-out-split)): every row of both eval CSVs ends with
`partition` (`train` | `heldout`, `data.splits.partition(dataset, scene)`) and `unseen_type` (True for an
unseen degradation type: RealX3D `smoke`, or a synthetic `haze` variant such as `dynamic__haze_3`).
Choose thresholds and other settings on rows with `partition == train` and `unseen_type == False`
(the same rows `data.splits.use_for_tuning` accepts). Report `heldout` rows as the held-out results, and
`unseen_type` rows separately. Tests: `python -m pytest tests/test_split_columns.py -q`.

### Threshold-free metrics (AP, AUROC)
For float scores, every sequence row also has `ap` (average precision, dynamic = positive class; chance
level = the GT-dynamic fraction) and `auroc` (chance level 0.5), computed on the sequence's valid GT pixels
(`eval/mask.py` `ranking_metrics`, numpy only; ties count 1/2, same definitions as scikit-learn). They are
NaN for binary masks, for frame rows, and when undefined (AP needs GT-dynamic pixels, AUROC both classes,
so a RealX3D static scene has neither). Pooled values go to a separate file,
`<cache_root>/results/pooled_<per-scene csv name>`. It has one `level=pooled` row over all sequences
(`partition=all`), then one per `(partition, unseen_type)`. Counts are summed and IoU / FPR / miss rate
recomputed; AP / AUROC come from a uniform sample of `--pool_frac` (default 0.02) of every sequence's
valid pixels. Memory: sequences are loaded one at a time and freed. A sequence's own AP / AUROC use
a seeded uniform subsample above `--rank_max_pixels` (4M; `n_rank_pixels`, `rank_sampled` say what was
used). The pooled sample of all of Sintel is ~3M pixels (~15 MB). Measured peak at Sintel size
(50 x 224 x 518 per sequence): ~170 MB traced, ~250 MB RSS, the same for 2 or 8 sequences.
`--no_rank` skips both.

### Derived scores (`--score_key easi3r_global | vggt4d_global | vggt4d_unnorm`)
Computed from the raw terms stored in the caches (`eval/mask_scores.py`), selectable anywhere a stored
field is (`run_mask_eval`, `tune_mask_threshold`, `mask_figures`, and their `--condition` runs on lite
degraded caches, which keep the terms):
- `easi3r_global` (Easi3R caches v3): Easi3R's product `(1 - a) * b * c * (1 - d)` of its four raw terms
  `a, b, c, d = cross_att_k_i_mean, _i_var, _j_mean, _j_var` (`run.easi3r_model.combine_terms`), but
  each term scaled by ONE fixed `(lo, hi)` instead of Easi3R's per-sequence min-max:
  `clip((term - lo) / (hi - lo), 0, 1)`. `(lo, hi)` are the `--scale_percentiles` of the term (default
  `1 99`, so a few outlier pixels cannot squash the scale; `0 100` = plain min / max, exact). Percentiles
  other than 0 / 100 come from a seeded uniform sample of up to 500k pixels per sequence and term. Values
  outside `(lo, hi)` are clipped to [0, 1]. The percentiles are taken over the sequences of
  `--scale_dataset` (default `sintel`) that `data.splits.use_for_tuning` accepts (train partition, seen
  degradation types), so held-out scenes never shape it. It is fitted on first use and saved to
  `<cache_root>/results/score_scales.json` (`{"<model>": {"easi3r_global": {scale, percentiles,
  sequences, ...}}}`), then reused by every run and dataset. Asking for other percentiles than the saved
  ones is an error; `--recompute_scale` refits (re-tune its threshold afterwards;
  `python -m eval.mask_scores --paths ... --model easi3r` fits / prints it).
- `vggt4d_global` (VGGT4D caches v2 or lite degraded, `term_*` from `run/cache_vggt4d.py`): the VGGT4D
  counterpart of `easi3r_global`. Each of the five terms is scaled by one fixed train-only `(lo, hi)` and
  clipped to [0, 1], exactly as above (same `--scale_percentiles` default `1 99`, sampling, train-partition
  rule, `--scale_dataset`, mismatch error and `--recompute_scale`), then combined with VGGT4D's formula
  `dyn = (1 - mean1) * (1 - var1) * mean2 * (1 - mean3) * var3`, with no per-frame min-max of the terms or of
  the product. Scaling and the product are at token resolution (where the terms and the fitted percentiles
  live); the result is upsampled to `(H, W)` like `vggt4d_unnorm`. The score is in [0, 1]. Its scale is
  saved in the same `score_scales.json` under `{"vggt4d": {"vggt4d_global": ...}}`, next to the `easi3r`
  entry, which it leaves alone (`python -m eval.mask_scores --paths ... --score_key vggt4d_global`
  fits / prints it). Fit it, and tune its threshold, on the clean caches before the `--condition` runs.
- `vggt4d_unnorm` (**deprecated**: use `vggt4d_global`; kept working only to reproduce earlier results).
  The raw terms on the real v2 caches are far outside [0, 1] (`term_mean1` 14-26, `term_mean2` 10-19,
  `term_var1` 0.5-3, `term_mean3` 0.7-11, `term_var3` 0.7-5). So `(1 - var1)` and `(1 - mean3)` change sign
  and the product's ordering is meaningless: tuned thresholds -9022 / -1067, train AUROC 0.51.
  What it computes: VGGT4D's combination
  (`extract_dyn_map`; `run/vggt4d_layers.py` `vggt4d_dyn_map`)
  `dyn = (1 - mean1) * (1 - var1) * mean2 * (1 - mean3) * var3` on the five RAW terms. It skips both
  VGGT4D's per-frame min-max of each term and its min-max of the product. The product is formed at token
  resolution and bilinearly upsampled (`align_corners=False`, as VGGT4D upsamples) to the cache's `(H, W)`.
  VGGT4D's KMeans clustering step is not applied (like Easi3R's `dynamic_score_raw`). Caution: the raw
  terms are attention dot products, not numbers in [0, 1], so `1 - term` can be negative and the ordering
  of the product is only meaningful where the factor signs are stable, which the real caches show they are
  not. Thresholds for it are on this raw scale.

### Fused motion score (Week 4: `--score_key fused_*`, `eval/fusion.py`)
One per-pixel motion score per model from its cues. Missing cues are skipped, and keys that need one are refused:

| Cue | vggt4d | easi3r | vggt |
|---|---|---|---|
| attention | `vggt4d_global` | `easi3r_global` | - |
| geometric (`eval/geometric_score.py`) | own cache | reference VGGT cache (`ref_model`) | own cache |
| depth confidence (log `depth_conf`) | own | reference VGGT | own |
| parallax = mean baseline to the k neighbours / median predicted depth, from the **predicted** poses (never GT) | own | reference VGGT | own |
| degradation (Isha's `degscore`, `sequence_score(..., scorers["full"])`) | optional | optional | optional |

- Attention and geometric are mapped to their CDF over the train pixels first, so the rules compare like with like.
- Rules (`fused_rule_*`):
  - `max`, `mean`, `product`
  - `conf`: geometric where VGGT's depth confidence is high, attention elsewhere. A sigmoid gate at the train
    median of log confidence, label-free.
  - `parallax`: geometric where the camera translates relative to scene depth, attention elsewhere. The gate's
    centre and width are picked on a train grid.
  - `parallax_conf`: both gates.
- `fused_lr`: a class-balanced L2 logistic regression (Isha's `degscore.scorer.fit_logreg`). Features: the
  cues, log parallax (per frame and per sequence), and their interactions with geometric / attention.
- `fused_lr_deg`: the same plus the degradation score and its interactions. It is fitted only when every
  train sequence has a `degscore/` cue file.
- `--include_degraded` (default off) also fits the regressions on the degraded conditions of train-partition
  scenes, seen types only (`use_for_tuning`; heldout and unseen-type caches are never opened), so
  `fused_lr_deg` has degradation to learn from. The fit records the conditions used.
- Fitting uses balanced pixels (seed 0) from the clean train-partition Sintel caches only. It is saved to
  `<cache_root>/results/fusion/<model>.json` (+ `<model>_coefficients.csv`) and reused for clean and degraded
  runs. If the attention scale or geometric sigma it was fitted with changes, reading it is an error: refit
  with `--recompute`, then re-tune the thresholds.

```bash
python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d          # fit / print (also on first use)
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_rule_parallax
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_lr --condition dynamic__haze_3
python -m scripts.fusion_compare --paths configs/paths_<name>.yaml --model vggt4d   # per-scene AP vs cues + oracle
python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --mask_scores vggt4d=fused_rule_parallax
```

`fusion_compare` writes per-scene AP / AUROC of attention, geometric and every fused key, plus the per-scene
oracle `max(attention, geometric)` and `gap_closed_ap_<key>` per partition. Output:
`results[/<condition>]/fusion_compare_sintel_<model>[_summary].csv`.

### Threshold tuning (`scripts/tune_mask_threshold.py`)
```
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global --rule max_iou
```
Chooses one threshold per `(model, score_key)` on Sintel sequences that `data.splits.use_for_tuning`
accepts. Held-out and unseen-type sequences never reach the selection: the candidate grid (`--n_thresh`
quantiles of the tuning scores), the objective and the constraint all come from tuning sequences.
Afterwards every sequence (train + held-out) is evaluated at the chosen threshold. Each sequence is
loaded once, and the counts at all candidates come from one pass (`eval/mask.py` `threshold_counts`).
Both rules are always reported; `--rule` (default `fpr_constrained`) picks the one saved to
`thresholds.json` and used for the `__tuned.csv`.
- `max_iou`: maximises the mean sequence IoU over tuning scenes with GT motion. Can be degenerate:
  flagging every pixel already scores a mean IoU of ~0.26 on Sintel's moving scenes, and on real Easi3R
  `easi3r_global` it picks threshold 0.0 (FPR 0.93-0.97).
- `fpr_constrained` (default): best mean IoU among thresholds whose static-scene FPR <= `--max_static_fpr`
  (0.1). Static scenes: the RealX3D caches of the model (`--static_datasets`, default `realx3d` if
  cached), plus Sintel sequences with at most `--static_max_dyn_frac` (0.001) GT-dynamic pixels. Static
  scenes count toward the FPR, not the IoU (their IoU is 0 whenever anything is flagged). If no
  threshold satisfies the constraint (e.g. no static scenes), `--rule fpr_constrained` stops with an
  error before writing anything; pass `--rule max_iou` or add static scenes.

Warnings: the saved threshold flags more than `--warn_flagged_frac` (0.8) of the valid pixels of the
tuning Sintel sequences, or its train mean IoU does not beat the all_dynamic baseline.

Writes to `<cache_root>/results/`:
- `thresholds.json`: `{"<model>": {"<score_key>": threshold}}`, merged (other models / keys are kept).
  `scripts/mask_figures.py` reads it.
- `threshold_tuning.json`: the saved `rule`, both rules with their train IoU / static FPR / flagged
  fraction, `all_dynamic_train_mean_iou`, the tuning and static sequences.
- `masks_<dataset>_<model>__<score_key>__tuned.csv`: per-frame + per-sequence rows at the tuned
  threshold, in `run_mask_eval`'s format.
- `threshold_summary.csv`: one row per `(model, score_key, dataset, partition, unseen_type, rule)` with
  threshold, `iou_mean`, pooled `iou` / `fpr` / `miss_rate`, `ap` / `auroc` (pooled sample), their
  sequence means, `static_fpr`, `flagged_frac` and `selected` (the rule is `--rule`). Each group also
  gets a `rule=all_dynamic` row: the trivial baseline that flags every valid pixel (`iou` = GT-dynamic
  fraction, `fpr` 1, `miss_rate` 0, `ap` = prevalence, `auroc` 0.5). Compare every IoU against it. A
  re-run replaces that `(model, score_key)`'s rows.
- `run_mask_eval` and the `__tuned.csv` rows carry the same baseline per row as `iou_all_dynamic`
  (`n_gt_dyn / n_valid`).

Tests: `python -m pytest tests/test_mask_metrics.py tests/test_tune_mask_threshold.py -q` (fake Easi3R
v3 and VGGT4D v2 caches).

### Degradation-aware threshold (Week 4: `eval/adaptive_threshold.py`, missed motion)
Week 3 found the motion scores shrink under degradation (motion blur 3: VGGT4D's miss rate doubles, AUROC
barely moves), so the clean threshold gets too strict. This is the counterpart of Isha's correction (which
removes false positives): a pixel is moving where `score > t0 · g(d)`.
- `t0` is the clean tuned threshold (`thresholds.json`). `d` is Isha's degradation score
  (`degscore.sequence_score`), per pixel, or its frame / sequence mean (`--deg_level`).
- `g` is decreasing with `g(0) = 1`: `exp` = `exp(−k·d)`, or `exp_hinge` = `exp(−k·max(0, d − d0))`.
- `k` (and `d0`) are fitted on train-partition Sintel only, clean + seen degraded types (no heldout scene,
  no haze; chosen from file names, so those caches are never opened). The fit minimises the pooled miss
  rate subject to static-scene FPR ≤ 0.1, with the static scenes counted clean and degraded. Counts are
  exact at every grid `k`. The fit goes to `results/thresholds_adaptive.json` per `(model, score_key)`,
  the grid curve to `results/adaptive_threshold/<model>__<key>_curve.csv`.
```bash
python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global
python -m eval.adaptive_threshold --paths configs/paths_<name>.yaml --model easi3r --score_key easi3r_global
python -m eval.fusion --paths configs/paths_<name>.yaml --model vggt4d --include_degraded     # fused_lr_deg
python -m scripts.tune_mask_threshold --paths configs/paths_<name>.yaml --model vggt4d --score_key fused_lr_deg
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model vggt4d --score_key vggt4d_global \
    --condition dynamic__motion_blur_3 --adaptive_threshold          # -> ...__t<t0>__adaptive.csv
python -m scripts.degradation_motion --paths configs/paths_<name>.yaml --adaptive_threshold --run_missing
python -m scripts.adaptive_threshold_compare --paths configs/paths_<name>.yaml --run_missing
```
- `degradation_motion --adaptive_threshold` adds a fixed-vs-adaptive section to `degradation_motion__adaptive.md`:
  miss / FPR / IoU per type and severity, train / heldout / static, the unseen type in its own table, and
  `recovered` = the share of degradation-caused misses won back. The rows go to
  `degradation_motion__adaptive_fixed_vs_adaptive.csv`.
- `adaptive_threshold_compare` lays out `vggt4d_global`, `fused_rule_mean`, `fused_lr_deg` and
  `easi3r_global` side by side, at the fixed and the adaptive threshold, in
  `results/adaptive_threshold_compare.{md,csv}`.

Tests: `python -m pytest tests/test_adaptive_threshold.py -q`.

### Tests (no GPU or data needed)
```
pip install pytest && python -m pytest tests -q
```
On Windows, set `PYTHONUTF8=1` first (`$env:PYTHONUTF8 = "1"` in PowerShell), since some reports contain
non-ASCII symbols. A few tests assume `/` path separators and fail only on Windows; the full suite passes on Linux.

## Easi3R (motion-mask baseline)

Second motion-mask baseline next to VGGT4D: Easi3R's training-free dynamic masks (cross-attention
statistics of DUSt3R), run on exactly the frames of the VGGT caches and saved at VGGT's resolution.
External repo, not vendored; it is not pip-installable, so `run/easi3r_model.py` puts the checkout on
`sys.path` (and `cd`s into it while it runs, because Easi3R uses repo-relative paths).

### Setup (same env as VGGT)
```bash
git clone https://github.com/Inception3D/Easi3R.git ../Easi3R
git -C ../Easi3R rev-parse HEAD                # record it under "External code versions" above
pip install -r ../Easi3R/requirements.txt
pip install -e ../Easi3R/third_party/sam2 --verbose   # needed even with SAM2 off: Easi3R imports it at load
(cd ../Easi3R/croco/models/curope && python setup.py build_ext --inplace)   # optional, faster RoPE
wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth \
     -P ../Easi3R/checkpoints/
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
     -P ../Easi3R/third_party/sam2/checkpoints/          # only for --sam2_refine
```
If Easi3R's requirements clash with the prcv env, install it in its own env, add this repo's
`requirements.txt` to it, and `export EASI3R_ENV=<that env>` for the SLURM script. A different checkout
location goes in the paths config as `easi3r_root: /path/to/Easi3R` (or `--easi3r_root`).
`--backbone monst3r` uses `checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth` instead
(fine-tuned on dynamic data, so no longer fully training-free).

### Caching
```
python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset sintel --dry_run   # no torch/GPU
python -m run.cache_easi3r --paths configs/paths_<name>.yaml --dataset sintel
mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset tum                  # stride 10
mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset realx3d               # train = degraded
mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset realx3d --split val   # val = clean
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --dataset sintel
python -m eval.run_mask_eval --paths configs/paths_<name>.yaml --model easi3r --dataset realx3d \
    --score_key dynamic_score_unnorm --dyn_thresh <one threshold per method, see Normalisation>
```
- Frames: each sequence is loaded with the normal loader and subsampling flags (same names and defaults
  as the VGGT scripts), then compared with `frame_names` / `frame_indices` of
  `<cache_root>/vggt/<dataset>/<sequence>.npz` (`--ref_model vggt4d` uses `<cache_root>/vggt4d/...` from
  `run/cache_vggt4d.py` instead; same names and frames). A missing cache or any
  difference stops the run; `--dry_run` lists every sequence with `frames OK` or the problem. If TUM was
  cached with non-default `--tum_*` flags, pass the same ones here.
- RealX3D: `--split train` (default) is the degraded capture and `--split val` the clean reference of the
  same views; cache both to compare Easi3R's false positives clean vs degraded. RealX3D's own `dynamic`
  condition gets cached too, but `run_mask_eval` has no GT for it and reports it as FAILED (it is not a
  static scene).
- What runs (Easi3R's `--use_atten_mask --n_iter 0` path): 512-px DUSt3R on `swinstride-5-noncyclic` pairs,
  two passes (the second with attention re-weighting from the first pass's masks), no global alignment, no
  optical flow, no SAM2 unless `--sam2_refine`. GT labels that Easi3R's loader would pick up are dropped.
- Output `<cache_root>/easi3r/<dataset>/<sequence>.npz` (same `<sequence>` names as the VGGT caches):
  `dynamic_score` (S,H,W) f32 in [0,1] (Easi3R's cluster-refined attention map, the one its mask
  thresholds; what `run_mask_eval` reads by default), `dynamic_score_raw` (the attention product before
  Easi3R's KMeans step), `dynamic_score_unnorm` (`dynamic_score_raw` before Easi3R's per-frame min-max), the four
  `easi3r_term_<name>` (S,H,W) float16 (Easi3R's attention terms before any scaling, see below),
  `score_fields` / `score_normalization` (the normalisation of each score field, see below),
  `dynamic_mask_easi3r` (S,H,W) bool (Easi3R's own final mask), `easi3r_threshold`,
  `sam2_refine` (False unless asked), `frame_names` (+ `frame_indices` where the VGGT cache has them),
  `condition` (copied from the VGGT cache), `scene`, `dataset`, `split`, `runtime_s`, `easi3r_commit`,
  `backbone`, `weights`, `scene_graph`, `n_pairs`, `easi3r_hw`, `native_wh`, `ref_model`.
- Resolution: Easi3R works on a 512-px-wide centre crop to multiples of 16 (Sintel 512x208, TUM 512x384;
  square images are cropped to 4:3). The crop is undone (cropped rows/cols are edge-padded, with a warning
  if more than 5% is cropped), the map is resized to the native image, then resized and cropped to VGGT's
  grid with `vggt_like_resize`'s rule: bilinear for the scores, `vggt_like_resize` itself (nearest) for the
  mask. EXIF-rotated images are refused (Easi3R applies EXIF orientation, VGGT doesn't).

### Normalisation and false positives on static frames
Easi3R builds its dynamic map as a product of four cross-attention statistics (mean and spread of the
attention a frame gives and receives across its pairs). Each of the four is min-max normalised once over
the whole sequence. The product is then **min-max normalised per frame**, and so is the cluster-refined map
derived from it. Per-frame min-max maps every frame's largest value to ~1 and its smallest to 0, whatever
their absolute size. A frame with no motion, or a whole static RealX3D scene, still gets a full [0,1] range.
Its weakest attention noise is stretched up to 1, so any fixed threshold below 1 flags pixels. The
false-positive rate on static frames is therefore above zero by construction, and it says more about the
normalisation than about Easi3R's motion cue. Easi3R's own binary mask has the same problem: its multi-Otsu
threshold is chosen on the per-frame-normalised map.

Each file records the normalisation of every score field (`score_fields`, `score_normalization`):

| field | normalisation | use it for |
|---|---|---|
| `dynamic_score` | `per_frame_minmax` | Easi3R as published (the map its mask thresholds) |
| `dynamic_score_raw` | `per_frame_minmax` | the same before Easi3R's KMeans step |
| `dynamic_score_unnorm` | `per_sequence_factors` | one threshold per method; static frames stay low |
| `easi3r_term_<name>` ×4 | `none` | building other normalisations offline (float16) |
| `easi3r_global` (derived, not stored) | one fixed train-only scale per term | one threshold across sequences and datasets ([Derived scores](#derived-scores---score_key-easi3r_global--vggt4d_global--vggt4d_unnorm)) |
| `dynamic_mask_easi3r` | (binary) | Easi3R's own decision; threshold ignored in eval |

`dynamic_score_unnorm` is the product before the per-frame step. It isn't completely raw: its four factors
are min-max normalised over the sequence, because "1 − mean attention" only makes sense on a [0,1] scale.
So it shares one scale across the frames of a sequence, but not across sequences. A fully static sequence
can still be stretched by those sequence-level factors; check that on RealX3D. Its values are small (a
product of four numbers in [0,1]), so pick its threshold on Sintel, e.g. by sweeping `--dyn_thresh`. Then
apply that one threshold everywhere with `--score_key dynamic_score_unnorm`. Do not reuse 0.5.

To try other normalisations without rerunning Easi3R on the GPU, each file also stores the four terms
before any scaling, as `easi3r_term_<name>` with `<name>` in `run.easi3r_model.TERMS`:
- `cross_att_k_i_mean`, `cross_att_k_i_var`: how much cross-attention each of the frame's tokens receives,
  as keys, from the other view's decoder when the frame is the second view of a pair. The attention is
  averaged over query tokens; mean and spread are taken over the frame's pairs;
- `cross_att_k_j_mean`, `cross_att_k_j_var`: the same when the frame is the first view.

Easi3R calls them `_var`, but `cross_att_k_i_var` and `cross_att_k_j_var` are standard deviations. Each term
is the average over Easi3R's 144 layer × head channels; they are attention-sized numbers (~1e-3) at VGGT's
resolution. Easi3R's per-sequence step is a global min-max over all 144 channels, and since that is affine
it commutes with the channel mean. So `combine_terms` on the stored terms reproduces `dynamic_score_unnorm`,
up to resampling and float16 rounding:
```python
import numpy as np
from run.easi3r_model import TERMS, combine_terms
z = np.load("<cache_root>/easi3r/sintel/alley_2.npz", allow_pickle=False)
terms = {t: z[f"easi3r_term_{t}"].astype(np.float32) for t in TERMS}
unnorm = combine_terms(terms)                                   # ~ z["dynamic_score_unnorm"]
fixed = combine_terms(terms, normalize=lambda x: np.clip(x / 4e-3, 0, 1))   # e.g. one fixed scale
```
`run/cache_easi3r.py` warns if a term overflows float16 or if more than 1% of its nonzero values fall
below float16's smallest normal number (6.1e-5), where precision drops.

Tests: `python -m pytest tests/test_cache_easi3r.py -q` (fake Easi3R, no GPU).

## Synthetic degradations (`degrade/`)

Dataset-agnostic: works on any list of uint8 `(H,W,3)` frames before VGGT preprocessing (Sintel, TUM,
RealX3D, ...). All parameters live in `configs/degradations.yaml` (5 values = severity 1..5; severity 0
is the identity). Blur sizes are fractions of the image's long side, so a severity means the same
blur after VGGT's resize to 518 px. Blur, low light, haze and Poisson-Gaussian noise are applied in
linear light; Gaussian noise and JPEG act on sRGB values.

| name | model | severity parameters (1 → 5) |
|---|---|---|
| `motion_blur` | linear kernel (anti-aliased line); angle ~ U[0,180) from the seed | length 0.01, 0.02, 0.035, 0.05, 0.07 × long side |
| `defocus_blur` | anti-aliased disk (pillbox) | radius 0.003, 0.006, 0.01, 0.015, 0.02 × long side |
| `low_light` | linear: `(exposure·x)^gamma`, Poisson shot noise + Gaussian read noise *after* darkening, then × one camera gain per sequence that restores the clean mean brightness (`gain: true`; amplifies the noise too) | exposure 0.5, 0.2, 0.08, 0.03, 0.012 (same sensor, less light); gamma 1; photons 1000; read σ 0.002 |
| `haze` | `I = J·t + A·(1−t)`, `t = exp(−beta·d)` | beta 0.3, 0.6, 1.0, 1.6, 2.4; airlight A = 0.8 (linear) |
| `gaussian_noise` | sRGB `x + N(0, σ²)` | σ 0.02, 0.04, 0.07, 0.10, 0.15 |
| `poisson_gaussian_noise` | linear `Poisson(x·photons)/photons + N(0, read σ²)` | photons 400 → 10, read σ 0.002 → 0.010 |
| `jpeg` | PIL round-trip (4:2:0) | quality 50, 30, 20, 10, 5 |

Low light: a real camera in the dark raises its gain (auto-exposure), so the frame is noisy, not black.
`low_light` models that: gain = `mean(x) / mean((exposure·x)^gamma)` over the clean pixels being degraded
(all degraded frames in `"all"` mode, the frame in `"frame"` mode, the patch pixels in `"patch"` mode),
one value for the whole sequence so brightness does not flicker. Brightness then stays roughly constant
(within ~6% in the tests) and higher severity means fewer photons: about 90 → 2 photons at a mid-grey pixel
(s1 → s5), so the noise std on a flat region goes ~6 → 64 (of 255), shadows are lifted by the clipped
read noise (less contrast) and the signal falls onto a few discrete photon-count levels. Only exposure
changes with severity; gamma is 1 because with gain on, gamma > 1 would only add contrast. `gain: false`
gives the old darkening-only model; the pre-gain values are kept in a comment in
`configs/degradations.yaml` (with `gain: false` they reproduce the old output exactly). The severities
still need to be compared against RealX3D's real low-light captures.

Haze depth `d`: with GT depth, `d = depth / p95(valid depth over the whole sequence)` (one scale per
sequence, so no flicker; invalid pixels = 0 / non-finite are treated as the farthest valid depth; depth
is resized with nearest-neighbour if its size differs). Without depth, the fallback is a vertical
gradient: `d = 1` on the top row falling linearly to `0.2` on the bottom row (far sky, near ground).

```python
from degrade import degrade_sequence, condition_name
imgs, mask = degrade_sequence(images, "motion_blur", 3, mode="all", seed=0)          # whole sequence
imgs, mask = degrade_sequence(images, "haze", 4, depths=depths)                     # GT depth for haze
imgs, mask = degrade_sequence(images, "low_light", 5, mode="frame", frame=10)       # one frame
imgs, mask = degrade_sequence(images, "defocus_blur", 5, mode="patch", frame=None,  # local patch
                              patch_center=(0.5, 0.3), patch_size=(0.25, 0.25))     # (cy,cx), (h,w) fractions
condition_name("dynamic", "motion_blur", 3)   # -> "dynamic__motion_blur_3" (cache `condition`)
```
- Returns a list of S uint8 `(H,W,3)` frames and a `(S,H,W)` bool mask: all True for `"all"`, True only on
  the chosen frame for `"frame"`, True inside the box on degraded frames for `"patch"` (all False on
  untouched frames). The mask marks the selected region even at severity 0.
- Patch mode degrades the full frame and pastes the box, so blur sees real context; pixels outside the
  mask are bit-identical to the input.
- Randomness (blur angle, noise) is reproducible from `seed`. `per_frame=True` gives frame i its own
  stream seeded by `(seed, i)`; `per_frame=False` shares one stream (seeded by `seed`) across frames.
  The default (`per_frame=None`) is each degradation's `per_frame` in `configs/degradations.yaml`:

  | `per_frame` default | degradations | why |
  |---|---|---|
  | `true` | `gaussian_noise`, `poisson_gaussian_noise`, `low_light` (its sensor noise) | real sensor noise changes every frame; a frozen noise field would look like static texture to the motion detector and bias the confusion analysis |
  | `false` | `motion_blur` (one blur direction per sequence); `defocus_blur`, `haze`, `jpeg` (no random draws) | |

  Passing `per_frame=True/False` explicitly overrides the config.

Visual check (rows = degradations, columns = severity 0..5, last row = patch-mode examples):
```
python -m scripts.degrade_grid --paths configs/paths_<name>.yaml --image path/to/frame.png
python -m scripts.degrade_grid --paths configs/paths_<name>.yaml --dataset sintel --scene alley_2 --frame 0
```
Output: `<cache_root>/figures/degrade_grid_<tag>.png`. Tests: `python -m pytest tests/test_degrade.py -q`.
