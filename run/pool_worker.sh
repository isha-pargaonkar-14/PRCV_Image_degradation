#!/bin/bash
# GPU worker of `run/pipeline.sh --pool` (started by run/pool_worker.sbatch; the logic lives here so it can be
# tested without SLURM).
#   bash run/pool_worker.sh <pool_dir> <slot>       work: claim the next runnable unit, run it, repeat
#   bash run/pool_worker.sh --status <pool_dir>     progress per step, failed units, who runs what
#
# A unit is one task of a GPU step (e.g. "static_synth:vggt 17"), run as
# `SLURM_ARRAY_TASK_ID=<task> bash run/pipeline_steps.sh <step> <config>`. <pool_dir> (written by pipeline.sh):
#   units                  "<step> <task> <prereq steps, comma-separated or -> <estimate minutes>", in priority order
#   config                 the paths yaml
#   sbatch_<slot>          the sbatch options of this worker slot (partition, gres, time, ...)
#   limit_<slot>           its time limit in seconds
#   gates/<step>           job id of a held CPU job; released when every unit of <step> is finished, so the CPU
#                          steps that wait on <step> start (afterany, as in the array mode)
#   claims/<unit>/job      job id running the unit; a claim whose job is no longer in squeue is stale (worker killed)
#   done/<unit>            "<exit code> <seconds> <job> <host> <time>" - a failed unit is finished too (rerun it by
#                          deleting this file and submitting a worker, see README)
#   attempts/<unit>        claims so far; after POOL_MAX_ATTEMPTS the unit is given up (exit code 99)
#   units_log/<unit>.log   output of every attempt
# A worker first queues its own successor (same slot, --dependency=afterany:<itself>), so the slot keeps going
# after a time limit or a crash. It starts a unit only if its estimate (the longest successful run of that step so
# far, else the units-file estimate, x1.25, at most the whole time limit) fits in the time left; otherwise it exits
# and the successor carries on with a fresh time limit. A unit killed anyway is resumed by the next claim (every
# script skips finished outputs; cache files are written atomically, run/npz_io.py).
# When nothing is left for it, a worker cancels its successor and exits.

set -uo pipefail

status() {
    local P=$1 st tk id f rc n
    [ -f "$P/units" ] || { echo "no pool in $P"; exit 2; }
    declare -A tot=() ok=() bad=() run=()
    local order=() fails=() running=()
    while read -r st tk _; do
        [ -n "${tot[$st]:-}" ] || order+=("$st")
        tot[$st]=$(( ${tot[$st]:-0} + 1 ))
        id="${st//:/-}.$tk"
        if [ -f "$P/done/$id" ]; then
            read -r rc _ < "$P/done/$id"
            if [ "$rc" = 0 ]; then ok[$st]=$(( ${ok[$st]:-0} + 1 ))
            else bad[$st]=$(( ${bad[$st]:-0} + 1 )); fails+=("$id (exit $rc)  log: $P/units_log/$id.log"); fi
        elif [ -f "$P/claims/$id/job" ]; then
            run[$st]=$(( ${run[$st]:-0} + 1 )); running+=("$id  job $(cat "$P/claims/$id/job")")
        fi
    done < "$P/units"
    printf '%-22s %6s %6s %6s %8s %6s\n' step units ok failed running left
    for st in "${order[@]}"; do
        n=$(( tot[$st] - ${ok[$st]:-0} - ${bad[$st]:-0} - ${run[$st]:-0} ))
        printf '%-22s %6d %6d %6d %8d %6d\n' "$st" "${tot[$st]}" "${ok[$st]:-0}" "${bad[$st]:-0}" "${run[$st]:-0}" "$n"
    done
    [ ${#running[@]} -gt 0 ] && { echo "running:"; printf '  %s\n' "${running[@]}"; }
    [ ${#fails[@]} -gt 0 ] && { echo "FAILED:"; printf '  %s\n' "${fails[@]}"; }
    for f in "$P"/gates/*; do
        [ -f "$f" ] || continue
        st=$(basename "$f"); st=${st//-/:}
        if [ -f "$P/released/$(basename "$f")" ]; then echo "gate $st: released (job $(cat "$f"))"
        else echo "gate $st: held (job $(cat "$f"))"; fi
    done
    exit 0
}
[ "${1:-}" = --status ] && status "${2:?usage: run/pool_worker.sh --status <pool_dir>}"

POOL=${1:?usage: run/pool_worker.sh <pool_dir> <slot> | --status <pool_dir>}
SLOT=${2:?second argument: worker slot}
JOBID=${SLURM_JOB_ID:-local$$}
STEP_CMD=${POOL_STEP_CMD:-bash run/pipeline_steps.sh}      # tests replace this
POLL=${POOL_POLL_S:-120}
MAX_ATTEMPTS=${POOL_MAX_ATTEMPTS:-6}
MARGIN=${POOL_MARGIN_S:-600}
START=$(date +%s)
END=$(( START + $(cat "$POOL/limit_$SLOT") - MARGIN ))
CFG=$(cat "$POOL/config")
mkdir -p "$POOL"/{claims,done,attempts,released,units_log}
SUCC=""

log() { echo "[$(date '+%F %T')] $*"; }
uid() { echo "${1//:/-}.$2"; }

lock() {                     # mkdir is atomic (also on NFS); a lock older than 10 min belongs to a killed worker
    local age
    until mkdir "$POOL/lock" 2>/dev/null; do
        age=$(( $(date +%s) - $(stat -c %Y "$POOL/lock" 2>/dev/null || date +%s) ))
        [ "$age" -gt 600 ] && { log "breaking a stale lock (${age}s old)"; rmdir "$POOL/lock" 2>/dev/null; }
        sleep 1
    done
}
unlock() { rmdir "$POOL/lock" 2>/dev/null; }

job_alive() {                # 0 = pending/running, 1 = gone; if squeue itself fails, assume alive
    local out rc
    [ "$1" = "$JOBID" ] && return 0
    out=$(squeue -h -j "$1" -o %T 2>&1); rc=$?
    if [ $rc -eq 0 ]; then [ -n "$out" ]; return; fi
    [[ "$out" == *"Invalid job id"* ]] && return 1
    return 0
}

ensure_successor() {
    [ -n "$SUCC" ] && return
    [ -n "${SLURM_JOB_ID:-}" ] || return                   # local run: no successor
    local opts out
    read -r -a opts < "$POOL/sbatch_$SLOT"
    if out=$(sbatch --parsable "${opts[@]}" --dependency="afterany:$SLURM_JOB_ID" \
                    run/pool_worker.sbatch "$POOL" "$SLOT" 2>&1); then
        SUCC=${out%%;*}; log "successor queued: job $SUCC"
    else
        log "could not queue a successor yet (will retry): $out"
    fi
}
drop_successor() { [ -n "$SUCC" ] && scancel "$SUCC" 2>/dev/null && log "cancelled successor $SUCC"; SUCC=""; }

# Scan the units (inside the lock). Sets PICK_STEP / PICK_TASK and returns 0 when a unit was claimed;
# returns 2 when every unit is finished; returns 1 otherwise, with BLOCKED=1 if some unit waits for a
# prerequisite step and TOOLONG=1 if some runnable unit does not fit in the time left.
scan() {
    declare -A tot=() fin=() best=()
    local st tk pre est id rc dur p blocked holder n need now
    while read -r st tk pre est; do
        tot[$st]=$(( ${tot[$st]:-0} + 1 ))
        id=$(uid "$st" "$tk")
        if [ -f "$POOL/done/$id" ]; then
            fin[$st]=$(( ${fin[$st]:-0} + 1 ))
            read -r rc dur _ < "$POOL/done/$id"
            [ "$rc" = 0 ] && [ "${dur:-0}" -gt "${best[$st]:-0}" ] && best[$st]=$dur
        fi
    done < "$POOL/units"
    local all=1
    for st in "${!tot[@]}"; do
        if [ "${fin[$st]:-0}" -eq "${tot[$st]}" ]; then
            id=${st//:/-}
            if [ -f "$POOL/gates/$id" ] && [ ! -f "$POOL/released/$id" ]; then
                scontrol release "$(cat "$POOL/gates/$id")" && log "all of $st finished: released its gate"
                touch "$POOL/released/$id"
            fi
        else all=0; fi
    done
    [ $all = 1 ] && return 2
    BLOCKED=0; TOOLONG=0; now=$(date +%s)
    while read -r st tk pre est; do
        id=$(uid "$st" "$tk")
        [ -f "$POOL/done/$id" ] && continue
        blocked=0
        for p in ${pre//,/ }; do
            [ "$p" = - ] && continue
            [ "${fin[$p]:-0}" -eq "${tot[$p]:-0}" ] || blocked=1
        done
        [ $blocked = 1 ] && { BLOCKED=1; continue; }
        if [ -d "$POOL/claims/$id" ]; then
            holder=$(cat "$POOL/claims/$id/job" 2>/dev/null)
            if [ -n "$holder" ] && job_alive "$holder"; then
                # a job from before the pool (adopted by pipeline.sh) has no successor: wait for it, take over if it dies
                [ -f "$POOL/claims/$id/external" ] && BLOCKED=1
                continue
            fi
            log "$id: claim of job ${holder:-?} is stale (job ended without finishing it)"
            rm -rf "$POOL/claims/$id"
        fi
        n=$(cat "$POOL/attempts/$id" 2>/dev/null || echo 0)
        if [ "$n" -ge "$MAX_ATTEMPTS" ]; then
            log "$id: giving up after $n attempts"
            echo "99 0 $JOBID $(hostname) $(date +%FT%T) gave-up-after-$n-attempts" > "$POOL/done/$id"
            continue
        fi
        if [ -n "${best[$st]:-}" ]; then need=$(( best[$st] * 5 / 4 )); else need=$(( est * 60 * 5 / 4 )); fi
        # longer than a whole time limit: run anyway (it resumes in the next job) rather than never
        [ "$need" -gt $(( END - START - 120 )) ] && need=$(( END - START - 120 ))
        [ $(( now + need )) -gt "$END" ] && { TOOLONG=1; continue; }
        mkdir "$POOL/claims/$id" || continue
        echo "$JOBID" > "$POOL/claims/$id/job"
        echo $(( n + 1 )) > "$POOL/attempts/$id"
        PICK_STEP=$st; PICK_TASK=$tk
        return 0
    done < "$POOL/units"
    return 1
}

run_unit() {
    local st=$1 tk=$2 id t0 rc dur
    id=$(uid "$st" "$tk"); t0=$(date +%s)
    log "start $st task $tk (attempt $(cat "$POOL/attempts/$id"))  -> $POOL/units_log/$id.log"
    {
        echo "===== $(date '+%F %T')  job $JOBID  host $(hostname)  $st task $tk"
        (
            export SLURM_ARRAY_TASK_ID=$tk
            if [[ "$st" == *easi3r* ]] && [ -n "${EASI3R_ENV:-}" ]; then source activate "$EASI3R_ENV"; fi
            $STEP_CMD "$st" "$CFG"
        )
    } >> "$POOL/units_log/$id.log" 2>&1
    rc=$?; dur=$(( $(date +%s) - t0 ))
    lock
    echo "$rc $dur $JOBID $(hostname) $(date +%FT%T)" > "$POOL/done/$id"
    rm -rf "$POOL/claims/$id"
    unlock
    log "end   $st task $tk: exit $rc after ${dur}s"
}

log "worker slot $SLOT  job $JOBID  host $(hostname)  pool $POOL  time budget $(( (END - START) / 60 )) min"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
while :; do
    lock; scan; r=$?; unlock
    case $r in
        0) ensure_successor
           run_unit "$PICK_STEP" "$PICK_TASK" ;;
        2) log "every unit is finished"; drop_successor; exit 0 ;;
        *) if [ $BLOCKED = 1 ]; then
               ensure_successor; sleep "$POLL"            # prerequisites are being computed: wait for them
           elif [ $TOOLONG = 1 ]; then
               ensure_successor
               log "no unit fits in the time left: exiting, the successor (${SUCC:-none}) carries on"; exit 0
           else
               log "the remaining units are all running in other workers: exiting"; drop_successor; exit 0
           fi ;;
    esac
done
