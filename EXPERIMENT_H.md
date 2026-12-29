# Experiment H — Worst-of-10 post-training

## Result

Explicit Worst-of-10 training did not improve the primary metric over mean-reward training. Mean-reward training had the highest seed-average exact Worst@10 on all six enzymes, including all five targets held out from hyperparameter selection. Worst-of-10 ranked second on each enzyme, ahead of both the pretrained and Best-of-10 models. These are comparisons of frozen predictor scores on the single-mutant support. They do not establish experimental biological improvements.

The development sweep used OXDA and two seeds (900 and 901) per η in {3, 20, 60, 100}. The selection criterion was the mean of exact normalized Worst@10. η=60 won narrowly over η=20. This small development margin limits confidence in the precise η choice. The selected configuration was then used for three matched seeds (42–44) on each target.

## Primary metric

Values are means ± sample standard deviations across three seeds. The pretrained distribution is fixed. Rewards are normalized using each target's fixed fold-0 predictor scale. Average rank is computed within targets.

| Method | CP2C9 | HXK4 | OXDA (dev) | PTEN | SRC | VKOR1 | Avg. rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | 0.426 | 0.294 | 0.289 | 0.427 | 0.320 | 0.311 | 3.833 |
| Mean reward | **0.491 ± 0.000** | **0.383 ± 0.003** | **0.411 ± 0.003** | **0.515 ± 0.004** | **0.380 ± 0.002** | **0.442 ± 0.005** | **1.000** |
| Best-of-10 | 0.432 ± 0.006 | 0.309 ± 0.006 | 0.306 ± 0.007 | 0.436 ± 0.003 | 0.316 ± 0.003 | 0.312 ± 0.015 | 3.167 |
| Worst-of-10 | 0.472 ± 0.005 | 0.350 ± 0.008 | 0.382 ± 0.000 | 0.479 ± 0.014 | 0.366 ± 0.004 | 0.415 ± 0.006 | 2.000 |

The mean-reward advantage over Worst-of-10 ranges from 0.014 on SRC to 0.036 on PTEN. This directional result holds on all five held-out targets. The three-seed results do not support a claim about small differences between individual runs in the presence of the pipeline's numerical sensitivity.

## Cross-objective comparison

The following averages of target-normalized scores describe the six targets. Because normalization uses different fixed scales, average ranks are the primary cross-target summary. The full precision target-by-seed values and standard deviations are in `tables/cross_objective.csv`.

| Training objective | Worst@10 | Mean | Best@10 | Rank on Worst@10 | Rank on Mean | Rank on Best@10 |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained | 0.344 | 0.574 | 0.753 | 3.833 | 4.000 | 3.500 |
| Mean reward | **0.437** | **0.628** | 0.780 | **1.000** | **1.000** | 2.000 |
| Best-of-10 | 0.352 | 0.613 | **0.805** | 3.167 | 2.000 | **1.000** |
| Worst-of-10 | 0.411 | 0.593 | 0.752 | 2.000 | 3.000 | 3.500 |

The objectives shaped different reward distributions. Best-of-10 gave the highest Best@10 on every target. Mean reward gave the highest mean and Worst@10 on every target. Worst-of-10 increased effective support relative to mean reward in the six-target average (1302 versus 787 mutations), alongside lower mean and upper-tail reward. These effective-support values are descriptive averages of exp(entropy), not a diversity-controlled causal comparison.

## Screening budgets

At N=1, 2, 5, 10, and 20, mean-reward training had the highest expected minimum on all six targets. At N=50, Worst-of-10 led on SRC. At N=100, it led on SRC and CP2C9. The full seven-budget table and curves are under `figures/screening_budgets.csv` and `figures/screening_budgets.pdf`.

## Verification and reproducibility

The marginal reward is the expected change to the reference-group minimum and is nonpositive for N>1. The existing affine weighting maps its least-negative candidates to larger weights. The exact evaluator computes the negative expected maximum of negative rewards. Exhaustive synthetic checks established the analytical gradient against finite differences for N=2 and N=10, including ties and constant rewards. Every evaluated distribution was aligned to the reward table by mutation identity. Exact Worst@10 was independently checked with 100,000 Monte Carlo groups per run. Across all 60 distributions, the largest deviation was 2.44 Monte Carlo standard errors.

All new models used the existing ESM2-35M architecture, affine reward-weighted training, 500 steps, batch 256, N=10, M=32, and learning rate 1e-5. OXDA used microbatch 256, CP2C9/HXK4/PTEN used 64, VKOR1 used 256, and SRC used 32. All new training used A100 80GB GPUs. Existing OXDA baselines were trained on H200 GPUs, whereas the other targets' baselines used A100 GPUs. Experiment G documented sensitivity to such hardware differences, so the OXDA comparison has that additional limitation. One CP2C9 job was preempted and completed after requeue.

Run `env/bin/python scripts/worst_of_n/select_eta.py`, followed by `env/bin/python scripts/worst_of_n/final_analysis.py` and `env/bin/python scripts/worst_of_n/training_curves.py` to recreate aggregate results from local run distributions. The per-candidate reward tables, model checkpoints, and mutation distributions remain local. Full precision evaluation CSVs, LaTeX tables, CDFs, screening-budget curves, and training curves are under `results/worst_of_n/`.
