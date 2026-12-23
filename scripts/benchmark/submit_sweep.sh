#!/usr/bin/env bash
# Submit a Slurm array of GPU workers against one Phase 6 task file.
#
#   N=8 PART=cellbio-dgx-low ACCT=chatterjee GRES=gpu:nvidia_a100-sxm4-80gb:1 \
#       bash scripts/benchmark/submit_sweep.sh tasks_main.tsv main
#
# Workers claim runs cooperatively, so the same task file may safely be given
# to several arrays on different partitions at once.
set -euo pipefail
cd "$(dirname "$0")/../.."

TASKS=${1:?usage: submit_sweep.sh TASKFILE TAG}
TAG=${2:?usage: submit_sweep.sh TASKFILE TAG}
N=${N:-8}
PART=${PART:-cellbio-dgx-low}
ACCT=${ACCT:-chatterjee}
GRES=${GRES:-gpu:nvidia_a100-sxm4-80gb:1}
TIME=${TIME:-24:00:00}
QOS=${QOS:-}
STEPS=${STEPS:-500}
mkdir -p slurm_logs

extra=()
[ -n "$QOS" ] && extra+=(--qos="$QOS")

sbatch --parsable -p "$PART" -A "$ACCT" --gres="$GRES" "${extra[@]}" \
    --array="1-${N}" -c 6 --mem=64G -t "$TIME" -J "p6_${TAG}" \
    -o "slurm_logs/p6_${TAG}_%A_%a.out" -e "slurm_logs/p6_${TAG}_%A_%a.err" \
    --export=ALL,STEPS="$STEPS",FORCE="${FORCE:-}" \
    --wrap "cd $PWD && bash scripts/benchmark/worker.sh $TASKS"
