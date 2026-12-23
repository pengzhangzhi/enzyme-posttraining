#!/usr/bin/env bash
# Submit one Slurm job per sweep config.
#
#   bash scripts/submit_sweep.sh configs/sweep/bon_eta5.yaml configs/sweep/bon_eta10.yaml
#   STEPS=500 bash scripts/submit_sweep.sh configs/sweep/*.yaml
#
# Each job takes one GPU.  The DGX node holds 8, so up to 8 run concurrently.
#
# The same config is often submitted to several partitions at once, because
# queue wait dominates compute.  That makes a completed result clobberable:
# the slower job starts later, finds the run directory already finished, and
# overwrites it with a second, differently-seeded-by-CUDA copy.  This happened
# to hv500_eta100 (A100 job finished 02:13, H200 mirror overwrote it at 02:34)
# and changed a reported number by 0.0025.  run_batch.sh has guarded against
# this since the hv_ref_periodic100 incident; this script called train.py
# directly and did not, so the guard is duplicated here.
#
# final_metrics.json is written only on success, so its presence is the
# durable "already done" marker.  FORCE=1 overrides.
set -euo pipefail
cd "$(dirname "$0")/.."

PART=${PART:-cellbio-dgx-low}
ACCT=${ACCT:-chatterjee}
GRES=${GRES:-gpu:nvidia_a100-sxm4-80gb:1}
TIME=${TIME:-8:00:00}
STEPS=${STEPS:-}
SEED=${SEED:-}
FORCE=${FORCE:-}          # set to 1 to redo a run that already completed
RESUME=${RESUME:-}        # set to 1 to continue from the run's checkpoint_last
MICRO=${MICRO:-}          # override micro_batch_size (memory only, see train.py)

for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    run="${name}${SEED:+_seed$SEED}"
    if [ -f "results/$run/final_metrics.json" ] && [ -z "$RESUME" ] \
       && [ -z "$FORCE" ]; then
        echo "SKIP $run: already complete (FORCE=1 to redo)" >&2
        continue
    fi
    extra=""
    [ -n "$STEPS" ] && extra="$extra --num-steps $STEPS"
    [ -n "$MICRO" ] && extra="$extra --micro-batch $MICRO"
    [ -n "$SEED" ]  && extra="$extra --seed $SEED --run-name ${name}_seed${SEED}"
    if [ -n "$RESUME" ]; then
        if [ ! -d "results/${name}/checkpoint_last" ]; then
            echo "SKIP $name: no checkpoint to resume from" >&2
            continue
        fi
        extra="$extra --resume"
    fi
    jid=$(sbatch --parsable \
        -p "$PART" -A "$ACCT" --gres="$GRES" \
        -c 8 --mem=64G -t "$TIME" \
        -J "pt_${name}" \
        -o "slurm_logs/${name}_%j.out" -e "slurm_logs/${name}_%j.err" \
        --wrap "cd $PWD && { [ -f results/$run/final_metrics.json ] && [ -z '$RESUME' ] && [ -z '$FORCE' ] && echo 'SKIP $run: completed while queued' && exit 0; }; ./env/bin/python train.py --config $cfg$extra")
    echo "$jid  $name"
done
