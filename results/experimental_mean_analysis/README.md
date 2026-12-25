# Experiment F — experimental mean reward transfer

Retrospective analysis of where post-training's measured *mean* gain comes
from. No training job, no checkpoint, no GPU. Full write-up in
[`EXPERIMENT_F.md`](../../EXPERIMENT_F.md) at the repository root.

Every reward is a frozen predictor score. **No biological improvement is
claimed.** "Measured" means a published ProteinGym / Vanella et al. 2023 DMS
value used retrospectively as ground truth for the predictor.

## Rebuild

```bash
./env/bin/python results/experimental_mean_analysis/scripts/f0_run_profiles.py   # ~15 s, reads 322 runs
./env/bin/python results/experimental_mean_analysis/scripts/f1_distribution.py
./env/bin/python results/experimental_mean_analysis/scripts/f2_reliability.py    # ~30 s
./env/bin/python results/experimental_mean_analysis/scripts/f3_concordance.py    # ~17 s
./env/bin/python results/experimental_mean_analysis/scripts/f4_transfer.py
./env/bin/python results/experimental_mean_analysis/scripts/figures_f.py
./env/bin/python results/experimental_mean_analysis/scripts/provenance_f.py
./env/bin/python results/experimental_mean_analysis/verify.py                    # 49 checks
```

`f0` must run first; everything else reads its exports. The scripts are
deterministic — every bootstrap and null-model seed is fixed.

## What is where

| file | contents |
|---|---|
| `tables/run_summary.csv` | one row per (run, population): experimental and predicted mean and SD, coverage, provenance columns |
| `tables/run_region_profile.csv` | one row per (run, population, conditioning, region): masses and the exact decomposition terms |
| `tables/experimental_distribution.csv` | Table 1 — mass per fixed measured-activity quintile, seed-averaged |
| `tables/mean_decomposition.csv` | per-region (F1.1) raw and (F1.2) centred contributions to the change in mean |
| `tables/region_contributions_all_runs.csv` | the same decomposition pooled over all 322 runs |
| `tables/decile_reliability.csv` | per predicted-score decile: mean measured, SD, within-decile Spearman, counts, CIs, null reference |
| `tables/saturation_test.csv` | the three saturation tests plus the shuffled negative control |
| `tables/pairwise_concordance.csv` | the full concordance matrix under both conditionings, with cluster CIs and null |
| `tables/concordance_summary.csv` | coarse-vs-fine summary rows |
| `tables/mean_transfer.csv` | F4 correlations, quadrant fractions, cluster and naive CIs |
| `tables/mean_transfer_by_group.csv` | the same split by objective and by algorithm |
| `tables/run_mean_changes.csv` | per-run changes vs the pretrained reference — the figure-D source |
| `figures/F_A…` | experimental reward distributions, mass changes, decomposition |
| `figures/F_B…` | decile calibration against the tail-neutral null; within-decile ranking |
| `figures/F_C…` | pairwise concordance heatmaps, both conditionings |
| `figures/F_D…` | predicted vs measured mean change across 322 runs; quadrant fractions |
| `provenance.json` | inputs with SHA-256, tables, figures, scripts, limitations, claims not made |
| `verify.py` | 49 independent checks; exit 0 only if all pass |

Every figure ships as PDF, PNG and an aggregate `_source.csv`. CSVs carry full
precision (`%.17g`); the manuscript tables round to three decimals.

## Conventions you need to read the tables

**Populations.** `fold0_test` (n = 1278) is the only population independent of
the reward predictor the generators optimised, and is the headline everywhere.
`all_measured` (n = 6387) is contaminated for that predictor and appears only as
a contrast. Both are labelled in an `independence` column on every row.

**Exploratory.** Observation class B (independent of the reward predictor) and
class D (already inspected during research) coincide exactly: fold-0 test is
what Experiment D reported on. Every held-out row is therefore labelled
`exploratory_class_B_equals_D`. There is no confirmatory split in these
artifacts.

**Scales.** Predicted and measured quantities are never differenced against each
other. Predicted metrics use the reward table's own normalisation; experimental
metrics use measured min-max bounds fixed once over all 6387 measured variants.

**Regions.** Quintiles of the evaluation population, interior edges fixed once
and shared by every method; a value exactly on an edge goes to the region above
it, uniformly, so the regions are a genuine partition.

**Decomposition.** `contribution_centred_total = d_r (v̄_r − v̄) + W_r`, centred on
the reference mean so that draining a below-average region and filling an
above-average one both read as positive. The raw (F1.1) terms are exported
alongside. Both sum to the total change to < 1e-15.

**Uncertainty.** Across runs: a cluster bootstrap over configuration families
(every config field but the seed) — 322 runs are not 322 replicates. Across
observations: a paired bootstrap over measured variants; the 6916 enumerated
candidates are never resampled. For concordance: variants are resampled within
each group, never pairs. The two sources cannot be combined from anything
reported here.

**Null reference.** A Gaussian copula matched to the observed Spearman via
`ρ_p = 2 sin(π ρ_s / 6)`, rank-mapped onto the empirical measured margin. It is
a reference distribution — tail-neutral and homoscedastic by construction — not
a claim that the data are Gaussian. It exists because conditioning on a quantile
restricts range and flattens correlations automatically, so "the tail looks
worse" needs a baseline for how much worse it should look.

**Coverage.** Measurement coverage is 15–24% of the proposal mass on the
held-out split. Every experimental number is conditional on a draw landing in
the measured set, and coverage travels with it in
`probability_mass_on_population`.

## Disclosure

Aggregate results and analysis code only. No individual sequence, mutation
identity, per-variant predictor output, or checkpoint is committed.
`verify.py` scans every export for variant-identifier tokens and forbidden
column names, and `provenance.json` contains no path outside the repository.
