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

rc=0
for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    extra="--num-steps $STEPS"
    [ -n "$MICRO" ] && extra="$extra --micro-batch $MICRO"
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
    fi
done
echo "=== batch finished at $(date +%H:%M:%S), rc=$rc ==="
exit $rc
