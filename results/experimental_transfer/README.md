# Experiment E — predicted vs. experimental discovery (OXDA_RHOTO)

Retrospective study of where the gap between predicted and measured discovery
comes from. Full write-up: [`../../EXPERIMENT_E.md`](../../EXPERIMENT_E.md).

Nothing here was trained or sampled. Enumerated distributions at intermediate
checkpoints were recomputed by a deterministic forward pass; the step-500
recomputation reproduces each run's published distribution to TV < `4e-8`.

## The three results

1. **Transfer is a budget phenomenon.** Across 322 frozen OXDA runs, the
   correlation between a run's predicted gain and its measured gain is
   **+0.74 at N = 1** and **+0.10 at N = 10** (CI spans zero). Mean measured
   change goes from +0.009 at N = 1 to −0.054 at N = 500.
2. **The predictor loses ranking information in the tail, but is not biased
   there.** Tail Spearman falls to +0.03 in its own top decile, below a
   correlation-matched tail-neutral null. The apparent tail optimism
   (+0.78 signed residual) matches that null exactly and is regression to the
   mean, not a pathology.
3. **The expected maximum weights exactly that region**, with weight
   `N·F(r)^(N-1)` — the same derivative that governs sensitivity to
   exceptional candidates. Verified to `3.5e-12`.

## Layout

```
data_audit.csv          54 checks: observation classes A/B/C/D, splits, label hygiene
tables/                 full-precision aggregate exports (see below)
figures/                six figures, PDF + PNG
main_tables.tex         three manuscript tables
appendix_tables.tex     five supporting tables
provenance.json         inputs, runs, snapshots, outputs, digests, limitations
scripts/                everything that produced the above
```

| table | contents |
|---|---|
| `predictor_accuracy.csv` | global and tail agreement, by prediction source and population |
| `quantile_calibration.csv` | signed/absolute standardised residual by predicted-score decile |
| `tail_reliability.csv` | top-k selection quality, recall and regret |
| `tail_null_reference.csv` | every tail statistic against a correlation-matched Gaussian-copula null |
| `budget_transfer.csv` | predicted and experimental Best@N per (run, population, N), with saturation flags |
| `paired_changes.csv` | per-run change vs the pretrained reference, within scale |
| `distribution_shift.csv` | drift, entropy, support and performance at steps 0–500 for 8 runs |
| `uncertainty_reliability.csv` | spread vs error, with partialling and two negative controls |
| `uncertainty_audit.csv` | what the uncertainty estimate is, and what it is not |
| `error_decomposition.csv` | regional contributions to the gap, two scalings |
| `decomposition_verification.csv` | numerical checks of identities 1 and 2 |
| `sensitivity_identity.csv` | complex-step verification of identity 3 |

## Reading the tables safely

- **Scales never mix.** Predicted metrics use the predictor's normalisation;
  experimental metrics use measured min-max bounds fixed once over all 6,387
  measured variants. Changes are taken within a scale. No exported column
  differences one against the other, and `verify_e.py` asserts it.
- **`population` matters.** `fold0_test` (n = 1,278) is the only population
  independent of the reward predictor and is the primary one. `all_measured`
  (n = 6,387) is a contrast: the reward was fitted on 5,109 of those.
  `fold0_train_val` is the explicit contamination contrast.
- **Experimental metrics are conditional** on a draw landing in the evaluation
  population. `probability_mass_on_population` travels with every row; it runs
  15.2%–23.8% across the 322 runs.
- **Check `predicted_at_population_ceiling`.** At N = 1000 the predicted
  metric is saturated for 99% of runs and correlations against it mean
  nothing.
- **Class C is empty.** No measured variant has a fully out-of-sample ensemble
  spread, so no row here supports a claim that requires one.
- **fold0_test is exploratory, not confirmatory.** Experiment D already
  reported on this split.

## Disclosure

No export contains a variant identity, a sequence, a per-variant predictor
score or a checkpoint path. Every table is an aggregate; the largest has
10,692 rows keyed by (run, population, N). The recomputed snapshot
distributions carry per-variant predictor scores and are cached off-repo at
`/work/zp70/enzyme_e_cache/`, never committed. Measured-activity min-max
bounds appear in `provenance.json` because they are published ProteinGym DMS
values; the MultiFit predictor's own score range is deliberately withheld.

`verify_e.py` passes 34/34, including the disclosure scan.
