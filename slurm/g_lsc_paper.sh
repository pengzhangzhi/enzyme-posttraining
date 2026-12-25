#!/bin/bash
# Experiment G appendix arm: the LSC transform exactly as published
# (Wang et al. arXiv:2402.00742 Theorem 1 -- no scale parameter, reference at
# the 85th percentile of the base proposal's reward).  Added after the §5
# literature review and excluded from the pre-registered selection rule.
#SBATCH -J enz-g-lscp
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --array=0-2
#SBATCH -o /work/zp70/enzyme-posttraining/slurm_logs/g_lscp-%A_%a.out
set -euo pipefail
cd /work/zp70/enzyme-posttraining
SEEDS=(42 43 44)
S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
./env/bin/python train.py \
  --config configs/mean_activity.yaml \
  --run-name "calib_lsc_paper_seed${S}" \
  --seed "${S}" --eta 100.0 --num-steps 500 \
  --set "predictions_csv=data/predictions_calibrated_lsc_paper.csv"
