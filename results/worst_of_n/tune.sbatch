#!/bin/bash
#SBATCH -J enz-h-tune
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --array=0-7%8
#SBATCH -o /work/zp70/enzyme-posttraining/results/worst_of_n/slurm/tune-%A_%a.out
set -euo pipefail
cd /work/zp70/enzyme-posttraining
etas=(3 20 60 100)
eta=${etas[$((SLURM_ARRAY_TASK_ID / 2))]}
seed=$((900 + SLURM_ARRAY_TASK_ID % 2))
./env/bin/python train.py --config configs/sweep/bon_eta100.yaml --run-name "h_tune_eta${eta}_seed${seed}" --seed "${seed}" --eta "${eta}" --num-steps 500 --set objective=worst_of_n
