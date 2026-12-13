#!/bin/bash
#SBATCH --job-name=realx3d_arr
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48GB
#SBATCH --time=03:00:00
#SBATCH --array=0-8%4
#SBATCH --output=logs/realx3d_arr_%A_%a.out
#SBATCH --error=logs/realx3d_arr_%A_%a.err

# One array task per RealX3D condition; at most 4 at once so classmates can still get GPUs.
# Each task caches VGGT and VGGT4D for all scenes of its condition, both splits
# (train = degraded, val = clean). Already-cached sequences are skipped.

CONDITIONS=(lowlight varyexp smoke motion_strong motion_mild defocus_strong defocus_mild reflection dynamic)
COND=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

source ~/.bashrc
source $WORK/env.sh
echo "task $SLURM_ARRAY_TASK_ID -> condition $COND"
nvidia-smi --query-gpu=name,memory.total --format=csv

CFG=configs/paths_isha.yaml
for SPLIT in train val; do
    python -m run.cache_vggt   --paths $CFG --conditions $COND --split $SPLIT
    python -m run.cache_vggt4d --paths $CFG --dataset realx3d --conditions $COND --split $SPLIT
done
echo "=== $COND done ==="
