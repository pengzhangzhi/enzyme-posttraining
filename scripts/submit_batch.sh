#!/usr/bin/env bash
# Submit one Slurm job that runs several configs sequentially.
#
#   GRES=gpu:a5000:1 PART=scavenger-gpu STEPS=500 MICRO=64 \
#       bash scripts/submit_batch.sh mybatch cfg1.yaml cfg2.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

PART=${PART:-scavenger-gpu}
ACCT=${ACCT:-chatterjee}
GRES=${GRES:-gpu:a5000:1}
TIME=${TIME:-20:00:00}
tag=$1; shift

sbatch --parsable -p "$PART" -A "$ACCT" --gres="$GRES" \
    -c 6 --mem=48G -t "$TIME" -J "pt_${tag}" \
    -o "slurm_logs/batch_${tag}_%j.out" -e "slurm_logs/batch_${tag}_%j.err" \
    --export=ALL,STEPS="${STEPS:-500}",MICRO="${MICRO:-}",SEED="${SEED:-}",RESUME="${RESUME:-}",FWD="${FWD:-}" \
    --wrap "cd $PWD && bash scripts/run_batch.sh $*"
