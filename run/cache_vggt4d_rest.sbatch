#!/bin/bash
#SBATCH --job-name=vggt4d_rest
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --array=0-4%4
#SBATCH --output=logs/vggt4d_rest_%A_%a.out
#SBATCH --error=logs/vggt4d_rest_%A_%a.err

# VGGT4D only (VGGT is fully cached) for the remaining conditions, both splits.
CONDITIONS=(motion_mild defocus_strong defocus_mild reflection dynamic)
COND=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

source ~/.bashrc
source $WORK/env.sh
echo "task $SLURM_ARRAY_TASK_ID -> condition $COND"
for SPLIT in train val; do
    python -m run.cache_vggt4d --paths configs/paths_isha.yaml --dataset realx3d --conditions $COND --split $SPLIT
done
echo "=== $COND done ==="
