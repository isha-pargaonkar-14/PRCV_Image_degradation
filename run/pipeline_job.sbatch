#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# One run/pipeline.sh step (partition / GPU / time / memory / array / dependencies come from pipeline.sh).
#   sbatch [options] run/pipeline_job.sbatch <step> <config>
# Environment: ENV_SETUP (a shell command; default "source $WORK/env.sh"), EASI3R_ENV (conda env activated for
# Easi3R steps, if Easi3R lives in its own env).

STEP=${1:?usage: sbatch run/pipeline_job.sbatch <step> <config>}
CONFIG=${2:?second argument: configs/paths_<name>.yaml}

source ~/.bashrc
eval "${ENV_SETUP:-source $WORK/env.sh}"
if [[ "$STEP" == *easi3r* ]] && [ -n "${EASI3R_ENV:-}" ]; then
    source activate "$EASI3R_ENV"
fi
cd "$SLURM_SUBMIT_DIR"
echo "step $STEP  task ${SLURM_ARRAY_TASK_ID:-}  node $(hostname)  $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
bash run/pipeline_steps.sh "$STEP" "$CONFIG"
