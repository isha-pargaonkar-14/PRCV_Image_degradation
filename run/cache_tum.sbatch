#!/bin/bash
#SBATCH --job-name=cache_vggt_tum
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/cache_tum_%j.out
#SBATCH --error=logs/cache_tum_%j.err

# Submit from the repo root, passing your paths config (and optionally extra flags):
#   mkdir -p logs && sbatch run/cache_tum.sbatch configs/paths_<name>.yaml [--scenes ... --overwrite]
# Default TUM window: 30 contiguous frames at stride 10 (~10 s), the same frames as the VGGT4D and
# Easi3R caches. --tum_stride N overrides it, but then cache the other models with the same flag.
# Optional env overrides: CONDA_MODULE (module to load), PRCV_ENV (conda env path).

CONFIG=${1:?usage: sbatch run/cache_tum.sbatch configs/paths_<name>.yaml [extra args]}
shift

source ~/.bashrc
module load "${CONDA_MODULE:?set CONDA_MODULE, e.g. export CONDA_MODULE=anaconda3/<version>}"
source activate "${PRCV_ENV:-$WORK/envs/prcv}"

set -euo pipefail            # after .bashrc / activate, which often trip -u
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
python -m run.cache_vggt_dynamic --paths "$CONFIG" --datasets tum "$@"
