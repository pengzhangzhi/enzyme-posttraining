#!/usr/bin/env bash
# One GPU worker for the Phase 6 enzyme sweep.
#
#   bash scripts/benchmark/worker.sh tasks.tsv
#
# Every worker walks the whole task file and claims runs with an atomic
# `mkdir` lock, so N workers self-balance: a worker that finishes early picks
# up the next unclaimed run instead of sitting idle.  A run whose
# final_metrics.json exists is already complete and is skipped (FORCE=1 to
# redo) -- a finished run needs a durable marker, because the lock is released
# when the job ends and a later mirror job would otherwise overwrite it.
#
# A failure is reported, releases its lock so another worker can retry, and
# does not abort the rest.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=${PY:-./env/bin/python}
STEPS=${STEPS:-500}
TASKS=${1:?usage: worker.sh TASKFILE}
mkdir -p .locks slurm_logs

# A worker makes repeated passes over the task file until a whole pass claims
# nothing.  One pass is not enough: a run that fails releases its lock, and a
# worker that has already walked past that line would never come back to it,
# so the run would sit unclaimed while workers idle at EOF.
rc=0
done_n=0
pass_n=0
while : ; do
pass_n=$(( pass_n + 1 ))
claimed=0
while IFS=$'\t' read -r run cfg extra; do
    [ -z "${run:-}" ] && continue
    case "$run" in \#*) continue;; esac
    if [ -f "results/$run/final_metrics.json" ] && [ -z "${FORCE:-}" ]; then
        continue
    fi
    if ! mkdir ".locks/${run}.lock" 2>/dev/null; then
        continue
    fi
    claimed=$(( claimed + 1 ))
    echo "${SLURM_JOB_ID:-local}.${SLURM_ARRAY_TASK_ID:-0} $(hostname) $(date -Is)" \
        > ".locks/${run}.lock/owner"
    echo "=== $(date +%H:%M:%S) START $run ==="
    if $PY train.py --config "$cfg" --num-steps "$STEPS" $extra; then
        echo "=== $(date +%H:%M:%S) OK $run ==="
        done_n=$(( done_n + 1 ))
    else
        echo "!!! $(date +%H:%M:%S) FAILED $run" >&2
        rm -rf ".locks/${run}.lock"
        rc=1
    fi
done < "$TASKS"
    # A pass that claimed nothing means every run is finished or owned by
    # another live worker, so there is nothing left for this one to do.
    if [ "$claimed" -eq 0 ]; then break; fi
    echo "=== pass $pass_n claimed $claimed run(s); scanning again ==="
done
echo "=== worker finished: $done_n runs over $pass_n pass(es), rc=$rc ==="
exit $rc
