#!/bin/bash
#SBATCH -J enz-hold
#SBATCH -p scavenger-h200
#SBATCH -A azhanglab_h200_s
#SBATCH --qos=azhanglab_h200
#SBATCH --gres=gpu:h200:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 20:00:00
#SBATCH -o /work/zp70/enzyme-posttraining/slurm/holder-%j.out
nvidia-smi
sleep 72000
