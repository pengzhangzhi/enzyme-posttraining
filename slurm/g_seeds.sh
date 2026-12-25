#!/bin/bash
# Experiment G seed extension: 5 further seeds for EVERY arm.
#
# Added after the reproducibility floor was measured: reruns of an identical
# configuration at an identical seed differ in experimental mean by up to
# 0.018, which is larger than any between-arm difference at 3 seeds.  Seeds are
# added uniformly across all 7 arms, never to a winning arm alone
# (PROTOCOL.md section 7).
#
#SBATCH -J enz-g-seeds
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --array=0-34%8
#SBATCH -o /work/zp70/enzyme-posttraining/slurm_logs/g_seeds-%A_%a.out
set -euo pipefail
cd /work/zp70/enzyme-posttraining
METHODS=(original linear binary binned isotonic lsc lsc_paper)
SEEDS=(45 46 47 48 49)
M=${METHODS[$((SLURM_ARRAY_TASK_ID / 5))]}
S=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
./env/bin/python train.py \
  --config configs/mean_activity.yaml \
  --run-name "calib_${M}_seed${S}" \
  --seed "${S}" --eta 100.0 --num-steps 500 \
  --set "predictions_csv=data/predictions_calibrated_${M}.csv"
