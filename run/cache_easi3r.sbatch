#!/bin/bash
#SBATCH --job-name=cache_easi3r
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=logs/cache_easi3r_%j.out
#SBATCH --error=logs/cache_easi3r_%j.err

# Submit from the repo root, passing your paths config, then the dataset (and optionally extra flags):
#   mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset sintel
#   mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset tum
#   mkdir -p logs && sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset realx3d
# The VGGT caches for those sequences must exist already (frames are matched against them).
# TUM uses the default window (30 frames at stride 10, as in the VGGT / VGGT4D caches); only pass
# --tum_stride / --tum_num_frames / --tum_start if the VGGT caches were made with the same values.
# Optional env overrides: CONDA_MODULE (module to load), PRCV_ENV (conda env path),
# EASI3R_ENV (a separate env for Easi3R, if you installed it in one; default: PRCV_ENV).

CONFIG=${1:?usage: sbatch run/cache_easi3r.sbatch configs/paths_<name>.yaml --dataset <sintel|tum|realx3d> [extra args]}
shift

source ~/.bashrc
module load "${CONDA_MODULE:?set CONDA_MODULE, e.g. export CONDA_MODULE=anaconda3/<version>}"
source activate "${EASI3R_ENV:-${PRCV_ENV:-$WORK/envs/prcv}}"

set -euo pipefail            # after .bashrc / activate, which often trip -u
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1   # as in Easi3R's README (KMeans / multi-Otsu run on the CPU)
nvidia-smi
python -m run.cache_easi3r --paths "$CONFIG" "$@"
