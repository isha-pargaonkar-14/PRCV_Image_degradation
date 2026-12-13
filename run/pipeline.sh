#!/bin/bash
# Submit every remaining run of the project (Weeks 1-4, Isha's and Preeta's) as SLURM jobs with dependencies.
# Run ONCE from the repo root on a login node, inside the project env:
#     source $WORK/env.sh
#     bash run/pipeline.sh configs/paths_isha.yaml --dry-run        # check + print the sbatch commands
#     bash run/pipeline.sh configs/paths_isha.yaml                  # submit
#     bash run/pipeline.sh configs/paths_isha.yaml --only "fit_degscore corrected da_eval final_eval"
#     bash run/pipeline.sh configs/paths_isha.yaml --skip "easi3r static_synth:easi3r deg_dyn:easi3r"
#     bash run/pipeline.sh configs/paths_isha.yaml --pool           # GPU steps on a pool of workers (faster)
# Every step skips outputs that already exist, so finished work is not redone and the whole thing can be
# resubmitted after a failure. A step starts when the steps it needs have ENDED (afterany: a failed array
# task does not block the rest; the analysis steps work with whatever exists and say what is missing).
# With --only, steps outside the list are taken as done (their dependencies are dropped).
#
# --pool: instead of one array per GPU step (each task = one job, which the per-user job limits throttle to ~2
# GPUs), a few long-lived workers (POOL_SLOTS, default 4 on gpu + 2 on courses-gpu = 6 GPUs) take the GPU units
# one by one from a shared list, in priority order, as soon as their prerequisite steps are finished, and
# resubmit themselves before their time limit (run/pool_worker.sh). Each GPU step gets a held CPU "gate" job that
# the workers release when the step is finished; the CPU steps wait on the gates exactly as they wait on the
# arrays in the default mode. Running tasks of an earlier submission of a GPU step (job name pipe_<step>) are
# adopted: the pool waits for them instead of starting the same unit twice. Progress:
#     bash run/pool_worker.sh --status logs/pool_<time>
#
# Steps (bash run/pipeline_steps.sh --list) and what they wait for:
#   W1  realx3d_cache, dyn_vggt, dyn_vggt4d          -
#       easi3r                                       realx3d_cache dyn_vggt     (frames are checked against VGGT)
#       signal_check                                 realx3d_cache
#       splits                                       -                          (writes logs/splits_frozen.yaml)
#   W2  clean_eval  (eval, mask eval, thresholds)    dyn_* easi3r realx3d_cache
#       static_synth:vggt4d -> :vggt -> :easi3r      realx3d_cache              (one after the other: GPU share)
#       realx3d_eval                                 realx3d_cache static_synth:*
#       degradation_study                            realx3d_eval easi3r clean_eval static_synth:*
#   W3  deg_dyn:vggt -> :vggt4d -> :easi3r           dyn_vggt
#       deg_dyn_eval                                 deg_dyn:* clean_eval
#       week3_analysis                               degradation_study
#   W4  degscore -> fit_degscore -> corrected -> da_eval -> final_eval   (degscore waits for every cache)
#
# Env overrides: GPU_PARTITION (courses-gpu), GPU_GRES (gpu:v100-sxm2:1), CPU_PARTITION (short), GPU_MAX (4 array
# tasks at once per array), ENV_SETUP / EASI3R_ENV (run/pipeline_job.sbatch), STUDIES, DEGRADE_GRID,
# DEGSCORE_SHARDS (8), CORRECTED_SHARDS (12), POOL_SLOTS ("gpu,4,08:00:00 courses-gpu,2,1-00:00:00": partition,workers,time limit).
# Job ids go to logs/pipeline_<time>.tsv; `squeue --me` shows them.

set -uo pipefail
CFG=${1:?usage: bash run/pipeline.sh configs/paths_<name>.yaml [--dry-run] [--pool] [--only "steps"] [--skip "steps"] [--no-check]}
shift
DRY=0; ONLY=""; SKIP=""; CHECK=1; POOL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --only) ONLY=" $2 "; shift ;;
        --skip) SKIP=" $2 "; shift ;;
        --no-check) CHECK=0 ;;
        --pool) POOL=1 ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
    shift
done
GPU_PARTITION=${GPU_PARTITION:-courses-gpu}
GPU_GRES=${GPU_GRES:-gpu:v100-sxm2:1}
CPU_PARTITION=${CPU_PARTITION:-short}
GPU_MAX=${GPU_MAX:-4}
SHARDS=${DEGSCORE_SHARDS:-8}
POOL_SLOTS=${POOL_SLOTS:-gpu,4,08:00:00 courses-gpu,2,1-00:00:00}
export DEGSCORE_SHARDS=$SHARDS
CORR_SHARDS=${CORRECTED_SHARDS:-12}
export CORRECTED_SHARDS=$CORR_SHARDS

[ -f run/pipeline_steps.sh ] || { echo "run this from the repo root"; exit 2; }
mkdir -p logs
if [ $CHECK = 1 ]; then
    python -m run.pipeline_check --paths "$CFG"
    rc=$?
    if [ $rc -ne 0 ]; then echo "pre-flight check failed (fix the PROBLEM lines, or --no-check)"; exit $rc; fi
fi
N_STATIC=$(python -m scripts.make_degraded_static --list_conditions --studies ${STUDIES:-sweep temporal patch} | wc -l)
N_DEG=$(python -m scripts.make_degraded --list_conditions ${DEGRADE_GRID:-} | wc -l)
[ "$N_STATIC" -gt 0 ] && [ "$N_DEG" -gt 0 ] || { echo "could not list the conditions (is the env active?)"; exit 2; }

declare -A JOB
TS=$(date +%Y%m%d_%H%M%S)
LOG=logs/pipeline_$TS.tsv
[ $DRY = 1 ] && LOG=/dev/null
printf 'step\tjob\tdepends_on\n' > "$LOG"
if [ $POOL = 1 ]; then
    if [ $DRY = 1 ]; then PDIR=$(mktemp -d); else PDIR=$PWD/logs/pool_$TS; fi
    mkdir -p "$PDIR"/{gates,claims}
    : > "$PDIR/units"
fi

wanted() {
    [[ "$SKIP" == *" $1 "* ]] && return 1
    [ -z "$ONLY" ] || [[ "$ONLY" == *" $1 "* ]]
}

# submit <step> <gpu|cpu> <time> <mem> <array or -> [dependency steps...]
submit() {
    local name=$1 kind=$2 time=$3 mem=$4 array=$5; shift 5
    if ! wanted "$name"; then JOB[$name]=""; return; fi
    local ids=() d
    for d in "$@"; do [ -n "${JOB[$d]:-}" ] && ids+=("${JOB[$d]}"); done
    local args=(--parsable -J "pipe_${name//:/_}" --time="$time" --mem="$mem")
    if [ "$kind" = gpu ]; then args+=(-p "$GPU_PARTITION" --gres="$GPU_GRES" --cpus-per-task=4)
    else args+=(-p "$CPU_PARTITION" --cpus-per-task=4); fi
    [ "$array" != - ] && args+=(--array="$array")
    [ ${#ids[@]} -gt 0 ] && args+=(--dependency="afterany:$(IFS=:; echo "${ids[*]}")")
    if [ $DRY = 1 ]; then
        JOB[$name]="<$name>"
        printf '%-22s sbatch %s run/pipeline_job.sbatch %s %s\n' "$name" "${args[*]}" "$name" "$CFG"
        return
    fi
    local out
    if ! out=$(sbatch "${args[@]}" run/pipeline_job.sbatch "$name" "$CFG"); then
        echo "sbatch failed for $name: $out"; exit 1
    fi
    JOB[$name]=${out%%;*}
    printf '%-22s job %-10s after: %s\n' "$name" "${JOB[$name]}" "${ids[*]:-}"
    printf '%s\t%s\t%s\n' "$name" "${JOB[$name]}" "${ids[*]:-}" >> "$LOG"
}

# gpu_step <step> <array time> <n tasks> <pool estimate, minutes per task> <data deps: comma list or -> [order deps]
# Default mode: a GPU array (the order deps run the arrays one after the other so they share the GPUs).
# --pool: n units in the pool list (prerequisites = data deps; the list order is the priority) + a held gate job.
gpu_step() {
    local name=$1 time=$2 n=$3 est=$4 deps=$5; shift 5
    if [ $POOL = 0 ]; then
        submit "$name" gpu "$time" 48G "0-$((n - 1))%$GPU_MAX" ${deps//,/ } "$@"; return
    fi
    if ! wanted "$name"; then JOB[$name]=""; return; fi
    local pre=() d t gate prestr
    for d in ${deps//,/ }; do [ "$d" != - ] && wanted "$d" && pre+=("$d"); done
    prestr=$(IFS=,; echo "${pre[*]:-}"); prestr=${prestr:--}
    for ((t = 0; t < n; t++)); do echo "$name $t $prestr $est" >> "$PDIR/units"; done
    if [ $DRY = 1 ]; then gate="<gate:$name>"
    elif ! gate=$(sbatch --parsable --hold -p "$CPU_PARTITION" -J "pipe_gate_${name//:/_}" --time=00:05:00 \
                         --mem=1G -o "logs/%x_%j.out" --wrap "echo all units of $name finished"); then
        echo "sbatch failed for the gate of $name: $gate"; exit 1
    fi
    gate=${gate%%;*}
    echo "$gate" > "$PDIR/gates/${name//:/-}"
    JOB[$name]=$gate
    printf '%-22s %3d pool units  after: %-26s gate job %s\n' "$name" "$n" "${prestr//,/ }" "$gate"
    [ $DRY = 1 ] || printf '%s\t%s\t%s\n' "$name" "gate:$gate" "${prestr//,/ }" >> "$LOG"
}

to_seconds() {               # D-HH:MM:SS or HH:MM:SS
    local t=$1 d=0 h m s
    [[ "$t" == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    IFS=: read -r h m s <<< "$t"
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#${s:-0} ))
}

if [ $POOL = 1 ]; then
    echo "submitting (GPU steps: worker pool [$POOL_SLOTS] $GPU_GRES; GPU arrays: $GPU_PARTITION; CPU: $CPU_PARTITION)"
else
    echo "submitting (GPU: $GPU_PARTITION $GPU_GRES, max $GPU_MAX tasks per array; CPU: $CPU_PARTITION)"
fi
# ---- GPU steps (with --pool this order is the priority: what unblocks the most comes first)
#        step                array time  tasks         est  data deps           order deps (arrays only)
gpu_step dyn_vggt            02:00:00    2             45   -
gpu_step dyn_vggt4d          04:00:00    2             150  -
gpu_step realx3d_cache       03:00:00    9             120  -
gpu_step deg_dyn:vggt        04:00:00    "$N_DEG"      30   dyn_vggt
gpu_step deg_dyn:vggt4d      04:00:00    "$N_DEG"      90   dyn_vggt            deg_dyn:vggt
gpu_step easi3r              08:00:00    4             300  realx3d_cache,dyn_vggt
gpu_step static_synth:vggt4d 03:00:00    "$N_STATIC"   45   realx3d_cache
gpu_step static_synth:vggt   03:00:00    "$N_STATIC"   20   realx3d_cache       static_synth:vggt4d
gpu_step deg_dyn:easi3r      04:00:00    "$N_DEG"      120  dyn_vggt            deg_dyn:vggt4d
gpu_step static_synth:easi3r 03:00:00    "$N_STATIC"   90   realx3d_cache       static_synth:vggt
# ---- Week 1
submit signal_check         cpu 02:00:00 32G -            realx3d_cache
submit splits               cpu 00:20:00 8G  -
# ---- Week 2
submit clean_eval           cpu 08:00:00 32G -            dyn_vggt dyn_vggt4d easi3r realx3d_cache
submit realx3d_eval         cpu 12:00:00 32G -            realx3d_cache static_synth:vggt4d static_synth:vggt
submit degradation_study    cpu 04:00:00 32G -            realx3d_eval easi3r clean_eval static_synth:easi3r
# ---- Week 3
submit deg_dyn_eval        cpu 12:00:00 32G -            deg_dyn:vggt deg_dyn:vggt4d deg_dyn:easi3r clean_eval
submit week3_analysis       cpu 06:00:00 32G -            degradation_study
# ---- Week 4
submit degscore             cpu 04:00:00 16G "0-$((SHARDS - 1))" realx3d_cache dyn_vggt dyn_vggt4d \
                                                          static_synth:vggt4d static_synth:vggt deg_dyn:vggt4d
submit fit_degscore         cpu 06:00:00 64G -            degscore easi3r deg_dyn:easi3r static_synth:easi3r clean_eval
submit corrected            gpu 08:00:00 48G "0-$((CORR_SHARDS - 1))%$GPU_MAX" fit_degscore
submit da_eval              cpu 12:00:00 32G -            corrected
submit final_eval           cpu 06:00:00 32G -            da_eval week3_analysis deg_dyn_eval

# ---- the pool workers
if [ $POOL = 1 ] && [ -s "$PDIR/units" ]; then
    echo "$CFG" > "$PDIR/config"
    # adopt running tasks of an earlier submission (job name pipe_<step>; array task id = unit task)
    if [ $DRY = 0 ]; then
        while read -r jid jname; do
            [ "${jid#*_}" != "$jid" ] && task=${jid#*_} || task=0
            while read -r st tk _; do
                [ "$jname" = "pipe_${st//:/_}" ] && [ "$tk" = "$task" ] || continue
                d="$PDIR/claims/${st//:/-}.$tk"
                mkdir -p "$d" && echo "$jid" > "$d/job" && touch "$d/external"
                echo "adopted running job $jid as unit $st $tk (the pool takes over if it ends unfinished)"
            done < "$PDIR/units"
        done < <(squeue -u "${USER:-$(id -un)}" -h -t R -r -o "%i %j" 2>/dev/null)
    fi
    for slot_spec in $POOL_SLOTS; do
        IFS=, read -r part count limit <<< "$slot_spec"
        for ((i = 1; i <= count; i++)); do
            slot="$part-$i"
            echo "-J pipe_worker -p $part --gres=$GPU_GRES --cpus-per-task=4 --mem=48G --time=$limit" > "$PDIR/sbatch_$slot"
            to_seconds "$limit" > "$PDIR/limit_$slot"
            read -r -a wopts < "$PDIR/sbatch_$slot"
            if [ $DRY = 1 ]; then
                printf '%-22s sbatch %s run/pool_worker.sbatch %s %s\n' "worker $slot" "${wopts[*]}" "$PDIR" "$slot"
                continue
            fi
            if ! out=$(sbatch --parsable "${wopts[@]}" run/pool_worker.sbatch "$PDIR" "$slot"); then
                echo "sbatch failed for worker $slot: $out"; continue
            fi
            printf '%-22s job %s\n' "worker $slot" "${out%%;*}"
            printf '%s\t%s\t-\n' "worker:$slot" "${out%%;*}" >> "$LOG"
        done
    done
    echo "$(wc -l < "$PDIR/units") GPU units in $PDIR/units"
fi

if [ $DRY = 1 ]; then
    echo "(dry run: nothing submitted)"; [ $POOL = 1 ] && rm -rf "$PDIR"
else
    echo "job ids -> $LOG    watch: squeue --me    logs: logs/pipe_<step>_<job>_<task>.{out,err}"
    [ $POOL = 1 ] && echo "pool progress: bash run/pool_worker.sh --status $PDIR    (unit logs: $PDIR/units_log/)"
fi
