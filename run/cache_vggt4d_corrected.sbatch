#!/bin/bash
#SBATCH --job-name=vggt4d_da
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48GB
#SBATCH --time=08:00:00
#SBATCH --output=logs/vggt4d_da_%A_%a.out
#SBATCH --error=logs/vggt4d_da_%A_%a.err

# Week 4: VGGT4D stage 2 with degradation-corrected masks (vggt4d_da) and with its own mask (vggt4d_rerun).
# Needs results/degscore_model.json with a tuned tau (python -m scripts.fit_degscore) and the cue files
# (python -m run.cache_degscore). One dataset per array task by default:
#   mkdir -p logs
#   sbatch --array=0-3 run/cache_vggt4d_corrected.sbatch configs/paths_isha.yaml
#   sbatch --array=0-3 run/cache_vggt4d_corrected.sbatch configs/paths_isha.yaml --variant=-blur --tag da_noblur --no_baseline
# Extra args go to run/cache_vggt4d_corrected.py. Env: DATASETS (default "realx3d realx3d_synth sintel tum").

CONFIG=${1:?usage: sbatch --array=0-3 run/cache_vggt4d_corrected.sbatch configs/paths_<name>.yaml [extra args]}
shift

source ~/.bashrc
source $WORK/env.sh

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
read -r -a ALL <<< "${DATASETS:-realx3d realx3d_synth sintel tum}"
DS=${ALL[${SLURM_ARRAY_TASK_ID:-0}]:?array index past the last dataset}
echo "task ${SLURM_ARRAY_TASK_ID:-0}: $DS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m run.cache_vggt4d_corrected --paths "$CONFIG" --datasets "$DS" "$@"
echo "=== $DS done ==="
