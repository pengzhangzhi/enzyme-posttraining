#!/usr/bin/env bash
# Submit an arbitrary repo command as a one-GPU Slurm job.
#
#   bash scripts/submit_job.sh graddiag_base \
#       ./env/bin/python scripts/gradient_diagnostics.py --base ...
set -euo pipefail
cd "$(dirname "$0")/.."

PART=${PART:-cellbio-dgx-low}
ACCT=${ACCT:-chatterjee}
GRES=${GRES:-gpu:nvidia_a100-sxm4-80gb:1}
TIME=${TIME:-4:00:00}
name=$1; shift

sbatch --parsable -p "$PART" -A "$ACCT" --gres="$GRES" \
    -c 8 --mem=64G -t "$TIME" -J "pt_${name}" \
    -o "slurm_logs/${name}_%j.out" -e "slurm_logs/${name}_%j.err" \
    --wrap "cd $PWD && $*"
