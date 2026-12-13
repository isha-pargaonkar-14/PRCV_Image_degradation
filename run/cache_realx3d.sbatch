#!/bin/bash
#SBATCH --job-name=cache_vggt
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=08:00:00
#SBATCH --output=logs/cache_%j.out
#SBATCH --error=logs/cache_%j.err

# Submit from the repo root:  mkdir -p logs && sbatch run/cache_realx3d.sbatch
# WORK and HF_HOME come from ~/.bashrc (set up in Part 1).

source ~/.bashrc
module load anaconda3/CHANGE_ME          # <- same version you used in Part 3
source activate $WORK/envs/prcv

cd $WORK/repo
nvidia-smi
python -m run.cache_vggt --paths configs/paths_isha.yaml
