#!/bin/bash
#SBATCH -J enz-h-main
#SBATCH -p cellbio-dgx-low
#SBATCH -A chatterjee
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --array=0-17%8
#SBATCH -o /work/zp70/enzyme-posttraining/results/worst_of_n/slurm/main-%A_%a.out
set -euo pipefail
cd /work/zp70/enzyme-posttraining
targets=(OXDA_RHOTO CP2C9_HUMAN HXK4_HUMAN PTEN_HUMAN VKOR1_HUMAN SRC_HUMAN)
target=${targets[$((SLURM_ARRAY_TASK_ID / 3))]}
seed=$((42 + SLURM_ARRAY_TASK_ID % 3))
eta=$(./env/bin/python scripts/worst_of_n/select_eta.py)
config="configs/cross_enzyme/ce_${target}_best_of_n.yaml"
micro=64
case "${target}" in
  OXDA_RHOTO|VKOR1_HUMAN) config=configs/sweep/bon_eta100.yaml; micro=256 ;;
  SRC_HUMAN) micro=32 ;;
esac
if [[ "${target}" == "VKOR1_HUMAN" ]]; then
  config="configs/cross_enzyme/ce_${target}_best_of_n.yaml"
fi
./env/bin/python train.py --config "${config}" --run-name "h_${target}_seed${seed}" --seed "${seed}" --eta "${eta}" --num-steps 500 --micro-batch "${micro}" --set objective=worst_of_n
