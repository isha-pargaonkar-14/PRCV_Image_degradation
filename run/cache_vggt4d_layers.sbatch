#!/bin/bash
#SBATCH --job-name=vggt4d_layers
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48GB
#SBATCH --time=03:00:00
#SBATCH --array=0-10%4
#SBATCH --output=logs/vggt4d_layers_%A_%a.out
#SBATCH --error=logs/vggt4d_layers_%A_%a.err

# Re-cache VGGT4D with the per-layer attention statistics (cache_version 2) for every RealX3D condition
# (both captures) plus Sintel and TUM. Version-1 caches are recomputed automatically; version-2 ones are
# skipped, so this is safe to resubmit. VGGT caches are untouched.
#   mkdir -p logs && sbatch run/cache_vggt4d_layers.sbatch                     # uses configs/paths_isha.yaml
#   mkdir -p logs && CFG=configs/paths_preeta.yaml sbatch run/cache_vggt4d_layers.sbatch

TASKS=(lowlight varyexp smoke motion_strong motion_mild defocus_strong defocus_mild reflection dynamic sintel tum)
TASK=${TASKS[$SLURM_ARRAY_TASK_ID]}
CFG=${CFG:-configs/paths_isha.yaml}

source ~/.bashrc
source $WORK/env.sh
echo "task $SLURM_ARRAY_TASK_ID -> $TASK ($CFG)"

if [ "$TASK" = "sintel" ] || [ "$TASK" = "tum" ]; then
    python -m run.cache_vggt4d --paths $CFG --dataset $TASK
else
    for SPLIT in train val; do
        python -m run.cache_vggt4d --paths $CFG --dataset realx3d --conditions $TASK --split $SPLIT
    done
fi
echo "=== $TASK done ==="
