#!/bin/bash
#SBATCH --job-name=static_synth
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48GB
#SBATCH --time=03:00:00
#SBATCH --output=logs/static_synth_%x_%A_%a.out
#SBATCH --error=logs/static_synth_%x_%A_%a.err

# Week 2 synthetic static-scene study: one condition per array task, for one model (vggt | vggt4d | easi3r):
#   1. scripts/make_degraded_static.py --conditions <condition>   (degraded frames of every scene, if missing;
#      atomic, so the arrays of the three models can run at the same time)
#   2. run/cache_static_synth.py --model <model> --conditions <condition>   (skips existing caches)
# The clean captures must be cached first (frames are checked against them): VGGT + VGGT4D val by
# run/cache_realx3d_array.sbatch, Easi3R val by
#   sbatch run/cache_easi3r.sbatch configs/paths_isha.yaml --dataset realx3d --split val
# Submit from the repo root (task i = line i+1 of --list_conditions; STUDIES default "sweep temporal patch" = 54):
#   N=$(python -m scripts.make_degraded_static --list_conditions --studies sweep temporal patch | wc -l)
#   mkdir -p logs
#   sbatch --array=0-$((N-1))%4 -J ss_vggt4d run/cache_static_synth_array.sbatch configs/paths_isha.yaml vggt4d
#   sbatch --array=0-$((N-1))%4 -J ss_vggt   run/cache_static_synth_array.sbatch configs/paths_isha.yaml vggt
#   sbatch --array=0-$((N-1))%4 -J ss_easi3r run/cache_static_synth_array.sbatch configs/paths_isha.yaml easi3r
# Extra args after the model go to the caching script (e.g. --scenes Akikaze --overwrite).
# Env: STUDIES (same value for every array of a study), EASI3R_ENV (conda env for Easi3R, if separate).

CONFIG=${1:?usage: sbatch --array=0-<N-1> run/cache_static_synth_array.sbatch configs/paths_<name>.yaml <vggt|vggt4d|easi3r> [extra args]}
MODEL=${2:?second argument: vggt, vggt4d or easi3r}
shift 2

source ~/.bashrc
source $WORK/env.sh
if [ "$MODEL" = easi3r ] && [ -n "${EASI3R_ENV:-}" ]; then
    source activate "$EASI3R_ENV"
fi

set -euo pipefail            # after .bashrc / env, which often trip -u
cd "$SLURM_SUBMIT_DIR"
STUDIES=${STUDIES:-sweep temporal patch}
# shellcheck disable=SC2086  # STUDIES is a word list
COND=$(python -m scripts.make_degraded_static --list_conditions --studies $STUDIES | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$COND" ]; then
    echo "array index $SLURM_ARRAY_TASK_ID is past the last condition"; exit 1
fi
echo "task $SLURM_ARRAY_TASK_ID: $MODEL $COND"

python -m scripts.make_degraded_static --paths "$CONFIG" --conditions "$COND"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$MODEL" = easi3r ]; then
    export OPENBLAS_NUM_THREADS=1   # as in Easi3R's README
fi
python -m run.cache_static_synth --paths "$CONFIG" --model "$MODEL" --conditions "$COND" "$@"
echo "=== $MODEL $COND done ==="
