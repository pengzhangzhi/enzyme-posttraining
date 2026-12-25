#!/bin/bash
# Experiment G reproducibility floor: re-run the SAME configuration at the SAME
# seed with the SAME reward table, to measure pure run-to-run nondeterminism
# (train.py:102 -- "seed alone does not reproduce a run").
#SBATCH -J enz-g-repro
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --array=0-5%6
#SBATCH -o /work/zp70/enzyme-posttraining/slurm_logs/g_repro-%A_%a.out
set -euo pipefail
cd /work/zp70/enzyme-posttraining
SEEDS=(42 43 44 42 43 44)
REP=(b b b c c c)
S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
R=${REP[$SLURM_ARRAY_TASK_ID]}
./env/bin/python train.py \
  --config configs/mean_activity.yaml \
  --run-name "calib_repro${R}_seed${S}" \
  --seed "${S}" --eta 100.0 --num-steps 500 \
  --set "predictions_csv=data/predictions_calibrated_original.csv"
