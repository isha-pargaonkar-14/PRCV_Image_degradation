#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# One GPU worker of `run/pipeline.sh --pool` (partition / GPU / time / memory come from pipeline.sh, and the
# worker resubmits itself with the same options). Logic and file layout: run/pool_worker.sh.
#   sbatch [options] run/pool_worker.sbatch <pool_dir> <slot>
# Environment: ENV_SETUP (default "source $WORK/env.sh"), EASI3R_ENV (activated for Easi3R units).

POOL=${1:?usage: sbatch run/pool_worker.sbatch <pool_dir> <slot>}
SLOT=${2:?second argument: worker slot}

source ~/.bashrc
eval "${ENV_SETUP:-source $WORK/env.sh}"
cd "$SLURM_SUBMIT_DIR"
exec bash run/pool_worker.sh "$POOL" "$SLOT"
