#!/bin/bash
# The body of every run/pipeline.sh step (run inside run/pipeline_job.sbatch; array index = SLURM_ARRAY_TASK_ID).
#   bash run/pipeline_steps.sh <step> <config>          e.g. bash run/pipeline_steps.sh signal_check configs/paths_isha.yaml
#   bash run/pipeline_steps.sh --list                   the step names
# Every step is safe to rerun: the scripts skip outputs that already exist. Analysis steps run each command
# even when an earlier one fails (try), report the failures and exit non-zero at the end.

set -uo pipefail
STEP=${1:?usage: run/pipeline_steps.sh <step> <config> | --list}
if [ "$STEP" = --list ]; then
    grep -oE '^    [a-z0-9_:|]+\)' "$0" | tr -d ' )' | tr '|' '\n'; exit 0
fi
CFG=${2:?second argument: configs/paths_<name>.yaml}
TASK=${SLURM_ARRAY_TASK_ID:-0}
REALX3D_CONDS=(lowlight varyexp smoke motion_strong motion_mild defocus_strong defocus_mild reflection dynamic)
DYN=(sintel tum)
FAILED=()

try() {                      # run, log, keep going
    echo "+ $*"
    "$@" || { echo "!! failed ($?): $*"; FAILED+=("$*"); }
}
finish() {
    if [ ${#FAILED[@]} -gt 0 ]; then
        echo "=== $STEP: ${#FAILED[@]} command(s) failed:"; printf '   %s\n' "${FAILED[@]}"; exit 1
    fi
    echo "=== $STEP done"
}
nth() { sed -n "$((TASK + 1))p"; }       # line TASK+1 of stdin
deg_conditions() { python -m scripts.make_degraded --list_conditions ${DEGRADE_GRID:-}; }
static_conditions() { python -m scripts.make_degraded_static --list_conditions --studies ${STUDIES:-sweep temporal patch}; }
# (model, score_key) pairs whose thresholds are tuned on clean Sintel and reused everywhere
TUNE_PAIRS=("vggt4d dynamic_score" "vggt4d vggt4d_unnorm" "easi3r easi3r_global" "easi3r dynamic_score_unnorm")

case "$STEP" in
    # ------------------------------------------------------------------ Week 1: caches
    realx3d_cache)              # array 0-8: VGGT + VGGT4D, one RealX3D condition, both captures
        C=${REALX3D_CONDS[$TASK]}
        for S in train val; do
            try python -m run.cache_vggt   --paths "$CFG" --conditions "$C" --split "$S"
            try python -m run.cache_vggt4d --paths "$CFG" --dataset realx3d --conditions "$C" --split "$S"
        done ;;
    dyn_vggt)                   # array 0-1: VGGT on clean Sintel / TUM
        try python -m run.cache_vggt_dynamic --paths "$CFG" --datasets "${DYN[$TASK]}" ;;
    dyn_vggt4d)                 # array 0-1: VGGT4D (v2, per-layer stats) on clean Sintel / TUM
        try python -m run.cache_vggt4d --paths "$CFG" --dataset "${DYN[$TASK]}" ;;
    easi3r)                     # array 0-3: Easi3R on sintel, tum, RealX3D degraded, RealX3D clean
        export OPENBLAS_NUM_THREADS=1
        case $TASK in
            0|1) try python -m run.cache_easi3r --paths "$CFG" --dataset "${DYN[$TASK]}" ;;
            2)   try python -m run.cache_easi3r --paths "$CFG" --dataset realx3d --split train ;;
            3)   try python -m run.cache_easi3r --paths "$CFG" --dataset realx3d --split val ;;
        esac ;;
    signal_check)
        try python scripts/signal_check_all.py --paths "$CFG" ;;
    splits)                     # writes the frozen split lists; paste them into configs/splits.yaml
        mkdir -p logs
        try python -m data.splits --paths "$CFG"
        python -m data.splits --paths "$CFG" > logs/splits_frozen.yaml 2>&1 && echo "-> logs/splits_frozen.yaml" ;;
    # ------------------------------------------------------------------ Weeks 1-2: clean evaluation + thresholds
    clean_eval)
        try python -m eval.run_dynamic_eval --paths "$CFG" --model vggt
        try python -m eval.run_dynamic_eval --paths "$CFG" --model vggt4d
        try python -m eval.run_mask_eval --paths "$CFG" --model vggt4d --dataset sintel
        try python -m eval.run_mask_eval --paths "$CFG" --model vggt4d --dataset realx3d
        try python -m eval.run_mask_eval --paths "$CFG" --model easi3r --dataset sintel --score_key dynamic_mask_easi3r
        try python -m eval.run_mask_eval --paths "$CFG" --model easi3r --dataset realx3d --score_key dynamic_mask_easi3r
        for pair in "${TUNE_PAIRS[@]}"; do
            read -r M K <<< "$pair"
            try python -m scripts.tune_mask_threshold --paths "$CFG" --model "$M" --score_key "$K"
        done
        try python -m scripts.motion_analysis --paths "$CFG" ;;
    # ------------------------------------------------------------------ Week 2: degradation study
    static_synth:vggt|static_synth:vggt4d|static_synth:easi3r)     # array 0-53: one synthetic condition
        M=${STEP#static_synth:}
        C=$(static_conditions | nth)
        [ -n "$C" ] || { echo "array index $TASK past the last condition"; exit 1; }
        echo "condition $C"
        [ "$M" = easi3r ] && export OPENBLAS_NUM_THREADS=1
        try python -m scripts.make_degraded_static --paths "$CFG" --conditions "$C"
        try python -m run.cache_static_synth --paths "$CFG" --model "$M" --conditions "$C" ;;
    realx3d_eval)
        for M in vggt vggt4d; do
            try python -m eval.run_realx3d_eval --paths "$CFG" --model "$M"
            try python -m eval.run_realx3d_eval --paths "$CFG" --model "$M" --dataset realx3d_synth
        done ;;
    degradation_study)
        try python -m scripts.degradation_study --paths "$CFG" ;;
    # ------------------------------------------------------------------ Week 3
    deg_dyn:vggt|deg_dyn:vggt4d|deg_dyn:easi3r)                    # array 0-17: one degraded Sintel/TUM condition
        M=${STEP#deg_dyn:}
        C=$(deg_conditions | nth)
        [ -n "$C" ] || { echo "array index $TASK past the last condition"; exit 1; }
        echo "condition $C"
        try python -m scripts.make_degraded --paths "$CFG" --datasets sintel tum --conditions "$C"
        case $M in
            vggt)   try python -m run.cache_vggt_dynamic --paths "$CFG" --datasets sintel tum --condition "$C" ;;
            vggt4d) try python -m run.cache_vggt4d_degraded --paths "$CFG" --datasets sintel tum --condition "$C" ;;
            easi3r) export OPENBLAS_NUM_THREADS=1
                    for ds in sintel tum; do
                        try python -m run.cache_easi3r --paths "$CFG" --dataset "$ds" --condition "$C"
                    done ;;
        esac ;;
    deg_dyn_eval)               # every degraded condition: pose / depth / masks at the clean thresholds
        for C in $(deg_conditions); do
            try python -m eval.run_dynamic_eval --paths "$CFG" --model vggt --condition "$C"
            try python -m eval.run_dynamic_eval --paths "$CFG" --model vggt4d --condition "$C"
            try python -m eval.run_mask_eval --paths "$CFG" --model vggt4d --condition "$C"
            try python -m eval.run_mask_eval --paths "$CFG" --model easi3r --condition "$C" --score_key dynamic_mask_easi3r
            for pair in "${TUNE_PAIRS[@]}"; do
                read -r M K <<< "$pair"
                try python -m scripts.tune_mask_threshold --paths "$CFG" --model "$M" --score_key "$K" --condition "$C"
            done
        done ;;
    week3_analysis)
        try python -m scripts.confusion_degradation --paths "$CFG"
        try python -m scripts.layer_study --paths "$CFG"
        try python -m scripts.failure_cases --paths "$CFG" ;;
    # ------------------------------------------------------------------ Week 4
    degscore)                   # array 0-(N_SHARDS-1): image cues, one shard of the sequences
        try python -m run.cache_degscore --paths "$CFG" --shard "$TASK" --n_shards "${DEGSCORE_SHARDS:-8}" ;;
    fit_degscore)
        try python -m scripts.fit_degscore --paths "$CFG" ;;
    corrected)                  # array 0-(CORRECTED_SHARDS-1): VGGT4D stage 2 with corrected / own masks, one shard
        # variant: chosen on TRAIN data (results/degscore_tau.csv): only_dark_channel is the one that lowers the static
        # FPR within the Sintel miss budget; the full score removes real motion as fast as false (whole-frame degradations)
        try python -m run.cache_vggt4d_corrected --paths "$CFG" --datasets realx3d realx3d_synth sintel tum \
            --variant="${DA_VARIANT:-only_dark_channel}" --shard "$TASK" --n_shards "${CORRECTED_SHARDS:-12}" ;;
    da_eval)
        for M in vggt4d_rerun vggt4d_da; do
            try python -m eval.run_realx3d_eval --paths "$CFG" --model "$M"
            try python -m eval.run_realx3d_eval --paths "$CFG" --model "$M" --dataset realx3d_synth
            try python -m eval.run_dynamic_eval --paths "$CFG" --model "$M"
            for C in $(deg_conditions); do
                try python -m eval.run_dynamic_eval --paths "$CFG" --model "$M" --condition "$C"
            done
        done ;;
    final_eval)
        try python -m scripts.final_degradation_eval --paths "$CFG"
        try python -m run.pipeline_check --paths "$CFG" ;;
    *)
        echo "unknown step '$STEP' (bash run/pipeline_steps.sh --list)"; exit 2 ;;
esac
finish
