#!/usr/bin/env bash
# Run several configs sequentially inside ONE Slurm job.
#
# Queue wait dominates compute for these runs (~6 min each), so packing a
# handful into one allocation is much faster than one job per config.
#
#   STEPS=500 MICRO=64 bash scripts/run_batch.sh cfg1.yaml cfg2.yaml ...
#
# A failure in one config is reported and does not abort the rest.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-./env/bin/python}
STEPS=${STEPS:-500}
MICRO=${MICRO:-}
SEED=${SEED:-}
RESUME=${RESUME:-}
FWD=${FWD:-}

# GPU partitions here are heavily contended and queue wait dominates, so the
# same batch may be submitted to several partitions at once.  A per-config lock
# makes that safe: whichever job reaches a config first does it, the others
# skip it, and two jobs can never write the same results directory.
mkdir -p .locks
rc=0
for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    run="${name}${SEED:+_seed$SEED}"
    lock=".locks/${run}.lock"
    # A lock is held only while a job is working, so it does NOT protect a run
    # that already finished: a mirror job queued on another partition can
    # start later, find no lock, and overwrite a completed result.  That
    # happened to hv_ref_periodic100, whose metrics.csv was truncated to step
    # 20 by a second job while its final_metrics.json still held the finished
    # values.  final_metrics.json is written only on success, so its presence
    # is the durable "this is done" marker the lock cannot be.
    if [ -f "results/$run/final_metrics.json" ] && [ -z "${RESUME:-}" ] \
       && [ -z "${FORCE:-}" ]; then
        echo "=== $name: already complete, skipping (FORCE=1 to redo) ==="
        continue
    fi
    if ! mkdir "$lock" 2>/dev/null; then
        echo "=== $name: locked by another job, skipping ==="
        continue
    fi
    echo "$SLURM_JOB_ID $(hostname) $(date -Is)" > "$lock/owner"
    extra="--num-steps $STEPS"
    [ -n "$MICRO" ] && extra="$extra --micro-batch $MICRO"
    [ -n "$FWD" ]   && extra="$extra --max-forward-batch $FWD"
    [ -n "$SEED" ]  && extra="$extra --seed $SEED --run-name ${name}_seed${SEED}"
    if [ -n "$RESUME" ]; then
        if [ -d "results/${name}/checkpoint_last" ]; then
            extra="$extra --resume"
        else
            echo "=== $name: no checkpoint, starting fresh ==="
        fi
    fi
    # These scavenger partitions hand out anything from an 11 GB 2080 to a
    # 141 GB H200, and the job cannot know which until it runs.  Retry on OOM
    # with a halved micro-batch.  This is safe: gradient accumulation
    # reproduces the full weighted batch mean, verified identical across
    # micro in {1,2,4,8} to float32 rounding, so the result does not depend on
    # which size finally fits.
    micro=${MICRO:-256}
    ok=0
    while : ; do
        this="--num-steps $STEPS --micro-batch $micro"
        [ -n "$FWD" ] && this="$this --max-forward-batch $FWD"
        [ -n "$SEED" ] && this="$this --seed $SEED --run-name ${name}_seed${SEED}"
        case "$extra" in *--resume*) this="$this --resume";; esac
        echo "=== $(date +%H:%M:%S) $name ($this) ==="
        log=$(mktemp)
        if $PY train.py --config "$cfg" $this 2>&1 | tee "$log"; then
            ok=1; rm -f "$log"; break
        fi
        if grep -q "OutOfMemoryError" "$log" && [ "$micro" -gt 8 ]; then
            micro=$(( micro / 2 ))
            echo "--- out of memory; retrying $name at micro-batch $micro ---" >&2
            rm -f "$log"
            continue
        fi
        rm -f "$log"
        break
    done
    if [ "$ok" -ne 1 ]; then
        echo "!!! FAILED: $name" >&2
        rc=1
        # Release the lock so a later job can retry this config.
        rm -rf "$lock"
    fi
done
echo "=== batch finished at $(date +%H:%M:%S), rc=$rc ==="
exit $rc
