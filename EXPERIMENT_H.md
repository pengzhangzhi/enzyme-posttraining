# Experiment H · Frozen baseline results

This evaluation covers 42 existing Phase 4 distributions. Each target has one pretrained distribution and three paired training seeds (42–44) for each trained baseline. The Worst-of-10 training arm is unavailable. All scores use the target-specific fold-0 normalized predictor activity.

Mean-reward training has the highest seed-average expected minimum among these arms on all six targets at each budget (1, 2, 5, 10, 20, 50, 100). Best-of-10 training has the highest expected maximum at budget 10 on every target. This ordering holds for all five targets outside OXDA development. It establishes a trade-off between the two observed training objectives. The incremental benefit, diversity, and budget dependence of explicit Worst-of-10 training remain unresolved.

For independent normalized rewards, integrating the survival probability of the minimum gives the integral of the single-draw survival function raised to N. The implementation computes the equivalent negative exact expected maximum of the negated rewards in float64. With binary rewards and success probability 0.75, all ten draws must succeed for a positive minimum, yielding 0.056313514709472656.

Run from the checkout with `env/bin/python scripts/worst_of_n/frozen_baselines.py`. The script aligns each distribution by mutation identity and checks each exact Worst@10 against 100,000 sampled groups. The largest absolute discrepancy across runs was 2.45 Monte Carlo standard errors after rounding upward. Figures show all targets with one training-seed standard deviation. The fixed-grid CDF source, budget curves, per-run metrics and LaTeX tables are under `results/worst_of_n/`. Ranks use the three available arms. Pretrained values have no training-seed standard deviation.
