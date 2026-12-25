#!/bin/bash
# Experiment G: post-training with calibrated rewards.
#
# 6 reward representations x 3 seeds = 18 runs, each matched to the existing
# `meanact_eta100` triple on every configuration field except `predictions_csv`
# (PROTOCOL.md section 6).  One GPU per task; the array runs 8 at a time.
#
#SBATCH -J enz-g-calib
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --array=0-17%8
#SBATCH -o /work/zp70/enzyme-posttraining/slurm_logs/g_calib-%A_%a.out

set -euo pipefail
cd /work/zp70/enzyme-posttraining

METHODS=(original linear binary binned isotonic lsc)
SEEDS=(42 43 44)

M=${METHODS[$((SLURM_ARRAY_TASK_ID / 3))]}
S=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
RUN="calib_${M}_seed${S}"

echo "task=${SLURM_ARRAY_TASK_ID} method=${M} seed=${S} run=${RUN}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

./env/bin/python train.py \
  --config configs/mean_activity.yaml \
  --run-name "${RUN}" \
  --seed "${S}" \
  --eta 100.0 \
  --num-steps 500 \
  --set "predictions_csv=data/predictions_calibrated_${M}.csv"

echo "done ${RUN}"
