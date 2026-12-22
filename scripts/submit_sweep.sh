#!/usr/bin/env bash
# Submit one Slurm job per sweep config.
#
#   bash scripts/submit_sweep.sh configs/sweep/bon_eta5.yaml configs/sweep/bon_eta10.yaml
#   STEPS=500 bash scripts/submit_sweep.sh configs/sweep/*.yaml
#
# Each job takes one GPU.  The DGX node holds 8, so up to 8 run concurrently.
set -euo pipefail
cd "$(dirname "$0")/.."

PART=${PART:-cellbio-dgx-low}
ACCT=${ACCT:-chatterjee}
GRES=${GRES:-gpu:nvidia_a100-sxm4-80gb:1}
TIME=${TIME:-8:00:00}
STEPS=${STEPS:-}
SEED=${SEED:-}
RESUME=${RESUME:-}        # set to 1 to continue from the run's checkpoint_last
MICRO=${MICRO:-}          # override micro_batch_size (memory only, see train.py)

for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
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
        --wrap "cd $PWD && ./env/bin/python train.py --config $cfg$extra")
    echo "$jid  $name"
done
