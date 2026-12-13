#!/bin/bash
#SBATCH --job-name=make_degraded
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/make_degraded_%A_%a.out
#SBATCH --error=logs/make_degraded_%A_%a.err

# One degraded condition per array task (CPU only): writes <cache_root>/degraded/<dataset>/<scene>/<condition>/
# for every Sintel / TUM sequence, skipping folders that already exist. Submit from the repo root:
#   N=$(python -m scripts.make_degraded --list_conditions $DEGRADE_GRID | wc -l)        # 15 for the default grid
#   mkdir -p logs && sbatch --array=0-$((N-1)) run/make_degraded_array.sbatch configs/paths_<name>.yaml [extra args]
# Optional: run/cache_degraded_array.sbatch also makes the frames of its condition if they are missing.
# The clean VGGT caches must exist (frames are checked against them).
# Env: DEGRADE_GRID = grid flags for scripts/make_degraded.py (e.g. "--types haze --severities 2 4"; default:
# the default grid), DATASETS (default "sintel tum"), CONDA_MODULE (module to load), PRCV_ENV (conda env path).

CONFIG=${1:?usage: sbatch --array=0-<N-1> run/make_degraded_array.sbatch configs/paths_<name>.yaml [extra args]}
shift

source ~/.bashrc
module load "${CONDA_MODULE:?set CONDA_MODULE, e.g. export CONDA_MODULE=anaconda3/<version>}"
source activate "${PRCV_ENV:-$WORK/envs/prcv}"

set -euo pipefail            # after .bashrc / activate, which often trip -u
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC2086  # DEGRADE_GRID / DATASETS are word lists
COND=$(python -m scripts.make_degraded --list_conditions ${DEGRADE_GRID:-} | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$COND" ]; then
    echo "array index $SLURM_ARRAY_TASK_ID is past the last condition"; exit 1
fi
echo "task $SLURM_ARRAY_TASK_ID: $COND"
# shellcheck disable=SC2086
python -m scripts.make_degraded --paths "$CONFIG" --datasets ${DATASETS:-sintel tum} --conditions "$COND" "$@"
