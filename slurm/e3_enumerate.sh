#!/bin/bash
#SBATCH -J e3_enum
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o slurm_logs/e3_enum_%A_%a.out
#SBATCH --array=0-7
set -euo pipefail
cd /work/zp70/enzyme-posttraining

RUNS=(hv_ref_fixed hv_ref_fixed_seed43 hv_ref_fixed_seed44 \
      hv_ref_onpolicy hv_ref_onpolicy_seed43 hv_ref_onpolicy_seed44 \
      hv_ref_periodic100 hv_ref_periodic25)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
CACHE=/work/zp70/enzyme_e_cache/$RUN
mkdir -p "$CACHE"

echo "=== $RUN on $(hostname) ==="
for STEP in 00100 00200 00300 00400 00500; do
  CKPT=results/$RUN/checkpoint_step$STEP
  if [ ! -d "$CKPT" ]; then echo "MISSING $CKPT"; continue; fi
  if [ -s "$CACHE/step$STEP.csv" ]; then echo "cached step$STEP"; continue; fi
  echo "--- step $STEP ---"
  ./env/bin/python evaluate.py \
    --checkpoint "$CKPT" \
    --exact-hv \
    --out "$CACHE/step${STEP}_metrics.json" \
    --export-distribution "$CACHE/step$STEP.csv" > /dev/null
  echo "wrote step$STEP"
done
echo "=== done $RUN ==="
