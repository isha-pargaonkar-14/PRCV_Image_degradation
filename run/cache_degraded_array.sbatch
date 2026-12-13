#!/bin/bash
#SBATCH --job-name=cache_degraded
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=logs/cache_degraded_%x_%A_%a.out
#SBATCH --error=logs/cache_degraded_%x_%A_%a.err

# One degraded condition per array task, for one model (vggt | vggt4d | easi3r), on Sintel + TUM:
#   1. scripts/make_degraded.py --conditions <condition>  (writes the degraded frames if missing; atomic, so
#      arrays of several models can run at the same time)
#   2. the model's caching script with --condition <condition>, which skips caches that already exist
#      (and loads no model if nothing is left to do).
# Submit from the repo root (task i = line i+1 of --list_conditions):
#   N=$(python -m scripts.make_degraded --list_conditions $DEGRADE_GRID | wc -l)        # 15 for the default grid
#   mkdir -p logs
#   sbatch --array=0-$((N-1)) -J deg_vggt   run/cache_degraded_array.sbatch configs/paths_<name>.yaml vggt
#   sbatch --array=0-$((N-1)) -J deg_vggt4d run/cache_degraded_array.sbatch configs/paths_<name>.yaml vggt4d
#   sbatch --array=0-$((N-1)) -J deg_easi3r run/cache_degraded_array.sbatch configs/paths_<name>.yaml easi3r
# Extra args after the model go to the caching script (e.g. --scenes alley_2 --overwrite).
# The clean VGGT caches must exist (frames are checked against them).
# Env: DEGRADE_GRID = grid flags for scripts/make_degraded.py (same value for every array of a study; default:
# the default grid), DATASETS (default "sintel tum"), CONDA_MODULE, PRCV_ENV (conda env path), EASI3R_ENV
# (a separate env for Easi3R, default PRCV_ENV).

CONFIG=${1:?usage: sbatch --array=0-<N-1> run/cache_degraded_array.sbatch configs/paths_<name>.yaml <vggt|vggt4d|easi3r> [extra args]}
MODEL=${2:?second argument: vggt, vggt4d or easi3r}
shift 2

source ~/.bashrc
module load "${CONDA_MODULE:?set CONDA_MODULE, e.g. export CONDA_MODULE=anaconda3/<version>}"
if [ "$MODEL" = easi3r ]; then
    source activate "${EASI3R_ENV:-${PRCV_ENV:-$WORK/envs/prcv}}"
else
    source activate "${PRCV_ENV:-$WORK/envs/prcv}"
fi

set -euo pipefail            # after .bashrc / activate, which often trip -u
cd "$SLURM_SUBMIT_DIR"
DS=${DATASETS:-sintel tum}
# shellcheck disable=SC2086  # DEGRADE_GRID / DS are word lists
COND=$(python -m scripts.make_degraded --list_conditions ${DEGRADE_GRID:-} | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$COND" ]; then
    echo "array index $SLURM_ARRAY_TASK_ID is past the last condition"; exit 1
fi
echo "task $SLURM_ARRAY_TASK_ID: $MODEL $COND"

# shellcheck disable=SC2086
python -m scripts.make_degraded --paths "$CONFIG" --datasets $DS --conditions "$COND"
nvidia-smi
case "$MODEL" in
    vggt)
        # shellcheck disable=SC2086
        python -m run.cache_vggt_dynamic --paths "$CONFIG" --datasets $DS --condition "$COND" "$@" ;;
    vggt4d)
        # shellcheck disable=SC2086
        python -m run.cache_vggt4d_degraded --paths "$CONFIG" --datasets $DS --condition "$COND" "$@" ;;
    easi3r)
        export OPENBLAS_NUM_THREADS=1   # as in Easi3R's README (KMeans / multi-Otsu run on the CPU)
        for ds in $DS; do
            python -m run.cache_easi3r --paths "$CONFIG" --dataset "$ds" --condition "$COND" "$@"
        done ;;
    *)
        echo "unknown model $MODEL (vggt | vggt4d | easi3r)"; exit 1 ;;
esac
