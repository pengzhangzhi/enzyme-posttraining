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
    lock=".locks/${name}${SEED:+_seed$SEED}.lock"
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
    echo "=== $(date +%H:%M:%S) $name ($extra) ==="
    if ! $PY train.py --config "$cfg" $extra; then
        echo "!!! FAILED: $name" >&2
        rc=1
        # Release the lock so a later job can retry this config.
        rm -rf "$lock"
    fi
done
echo "=== batch finished at $(date +%H:%M:%S), rc=$rc ==="
exit $rc
