# Distribution analysis — how discovery objectives shape the learned distribution

Retrospective analysis of completed Phase 1–4 runs. **No model was trained, no
checkpoint was loaded, and nothing was sampled.** Every number here is an exact
computation over the enumerated learned distribution that each run already
exported.

- **`findings.md`** — the answers, including which hypotheses survived and which did not.
- **`provenance.json`** — every source artifact, its sha256, and the full protocol.
- **`tables/`** — aggregated numerical exports, full `%.17g` precision.
- **`figures/`** — vector PDF + 400 dpi PNG.
- **`scripts/`** — the analysis code.

---

## 1. Why this analysis can be exact

Generation is restricted to single substitutions, so the candidate space is
finite: `19L` sequences per target (6,916 for OXDA, up to 10,184 for SRC).
Each run therefore exports `mutation_distribution.csv`, the generator's
**complete categorical distribution** over that space, alongside the
per-candidate normalized predicted properties.

Two consequences shape everything below.

1. **All distributional quantities are exact, not estimated.** Means,
   standard deviations, quantiles, CCDFs, histograms, `E[max_{i≤N} A_i]` and
   `E[HV_N]` are computed in float64 by summing over the whole support,
   weighted by the learned probabilities. No sampling appears anywhere in this
   directory. (The only Monte Carlo numbers in the repository are the
   pre-existing `expected_hypervolume_N*` keys in each run's
   `final_metrics.json`; they are not used here, and the exact values were
   cross-checked against them instead.)

2. **The learned probabilities are used as weights everywhere.** Candidates
   are never treated as equally probable. Where an unweighted,
   candidate-uniform quantity is needed as a reference, it is exported as an
   explicit pseudo-method named `candidate_space_uniform`, never mixed into a
   method's own statistics.

## 2. The reachability bracket

`generator.sample` draws the mutated **position uniformly over `0..L-1`, and
that prior is frozen for the whole of training**. Post-training can only
reshape `p(aa | position)`. This has a useful consequence: putting all
conditional mass on the highest-reward amino acid at every position
first-order stochastically dominates every reachable distribution, so it
maximizes `E[max_{i≤N} A_i]` simultaneously at *every* `N`. It is an exact,
provable ceiling, not a heuristic one.

Three reference pseudo-methods are therefore exported next to the real ones:

| pseudo-method | meaning |
|---|---|
| `activity_ceiling` | the best reachable distribution (per-position argmax) |
| `activity_floor` | the worst reachable distribution (per-position argmin) |
| `candidate_space_uniform` | uniform over all `19L` candidates |

They make "how much of the achievable gain did this objective actually
capture?" a well-posed question. `scripts/verify.py` checks the ceiling claim
numerically against random reachable distributions.

## 3. Runs analysed

Six targets × five methods, at the matched **500-step** checkpoint (step 0 for
the pretrained model), seeds **42/43/44**.

| method | run naming | η |
|---|---|---|
| `pretrained` | `full_base_esm2`, `ce_<T>_base` | — |
| `mean_activity` | `meanact_eta100*`, `ce_<T>_mean_activity*` | 100 |
| `best_of_n` | `bon_eta100_seed*`, `ce_<T>_best_of_n*` | 100 |
| `scalarized` | `scal_eta100*`, `ce_<T>_scalarized*` | 100 |
| `hypervolume` | `hv_eta60_seed*`, `ce_<T>_hypervolume*` | 60 |

OXDA_RHOTO is the predefined illustrative example and the development target.
It carries five extra hypervolume seeds (45–49); those are used only for the
seed-stability check and are excluded from every matched-seed aggregate. The
exact run list, with sha256 of each source artifact, is in `provenance.json`.

**The η asymmetry is inherited from the training protocol
(`CROSS_ENZYME.md` §3), not chosen here.** It is a genuine confound for
research question 2 and is quantified in `findings.md` § "Confounds".

## 4. Tables

All six tables carry `target`, `method`, `seed`, `run_name` and
`checkpoint_step` on every row, and are written at full `%.17g` precision.
Together they are sufficient to redraw every figure without touching a
checkpoint or a per-candidate file — `scripts/figures.py` reads nothing else.

| file | rows | contents |
|---|---|---|
| `reward_summary.csv` | one per run | weighted mean / sd / ten quantiles per property, entropy, effective support, top-k mass, TV distance from pretrained, tail mass above fixed pretrained thresholds, and the full `E[max]` / `E[HV]` / `E[unique]` budget grid |
| `joint_summary.csv` | one per run | joint moments, covariance, correlation, Pareto- and ε-Pareto-front mass, frontier spread, sum/difference-axis moments, joint-cell entropy, occupancy, joint threshold masses |
| `budget_curves.csv` | one per run × N | `E[max activity]`, `E[max property 2]`, `E[HV]`, `E[#unique]` at N = 1…1000, with an `estimator` column |
| `reward_histograms.csv` | one per run × property × bin | probability mass and density on 50 fixed bins over `[0, 1]`, plus the candidate count per bin |
| `reward_ccdf.csv` | one per run × property × threshold | `Pr[A > a]` on a fixed 201-point grid over `[0, 1]` |
| `joint_histograms.csv` | one per run × occupied cell | probability-weighted 40 × 40 joint histogram on `[0, 1]²`, plus candidate counts (empty cells omitted; they are exactly zero) |

A seventh table, `tables/confound_eta.csv`, holds the η-matched control for
research question 2 on OXDA (hypervolume at η = 60 *and* η = 100 against
scalarization at η = 100, eight seeds each). It is produced by
`scripts/confound_eta.py`, not by `compute.py`.

`property_1` is always activity; `property_2` is named per row, because it is
**not** "expression" on every target — see §6.

### Reference pseudo-methods in the tables

Alongside the five real methods, every table carries rows for
`candidate_space_uniform`, `activity_ceiling` and `activity_floor` (§2), marked
with `seed = -1` and `checkpoint_step = -1`. They are reference distributions,
not runs. **Filter them out before computing any method aggregate.**

## 5. Figures

| figure | content |
|---|---|
| `figure_A_reward_distribution` | RQ1: reward CCDF, and `E[max]` vs screening budget |
| `figure_B_joint_panels` | RQ2: three aligned joint distributions, shared bins and shared log colour scale |
| `figure_C_main` | the compact main-text candidate; panel selection justified in `findings.md` |
| `figure_S1_ccdf_all_targets` | reward CCDF on all six targets |
| `figure_S2_budget_all_targets` | `E[max]` vs budget on all six targets, against the reachable ceiling |
| `figure_S3_joint_all_targets` | joint distributions on all six targets |
| `figure_S4_ccdf_difference` | CCDF differences (best-of-N − mean, hypervolume − scalarization) on all six targets: the single crossing, made explicit |

White backgrounds, Okabe–Ito colours (safe under deuteranopia, protanopia and
tritanopia, and separable in greyscale), vector PDF plus 400 dpi PNG.

## 6. Flagged artifact inconsistencies

1. **`mutation_distribution.csv` mislabels the second property on five of six
   targets.** `evaluate.export_distribution` hard-codes the column names
   `expression` and `expression_normalized`, but the second property is
   `abundance` for CP2C9, HXK4, PTEN and VKOR1 and `dasatinib_binding` for
   SRC. The *values* are correct — they are whatever that run's configured
   second property is — only the column name is wrong. Every table in this
   directory therefore uses the neutral name `property2` and carries the true
   name in a `property_2` column. The underlying export was not modified.
2. **The activity predictor head is not a fixed index across targets** (head B
   for CP2C9, PTEN, VKOR1; head A for OXDA, HXK4, SRC). Recorded per target in
   `provenance.json`.
3. **The exact Pareto front of the candidate space is degenerate** — on OXDA it
   is 2 of 6,916 candidates, because one variant nearly dominates the whole
   space. Frontier mass is still exported, but it cannot discriminate between
   methods, so the coverage analysis does not rest on it. See `findings.md`.

Machine-readable consistency checks, including a per-target fingerprint of the
candidate space and its rewards, are in `provenance.json`
(`candidate_space_fingerprints`, `consistency_flags`).

## 7. Reproducing

```bash
./env/bin/python results/distribution_analysis/scripts/compute.py       # the six main tables
./env/bin/python results/distribution_analysis/scripts/confound_eta.py  # the eta control
./env/bin/python results/distribution_analysis/scripts/figures.py       # figures
./env/bin/python results/distribution_analysis/scripts/verify.py        # checks
./env/bin/python results/distribution_analysis/scripts/summarize.py     # the comparisons in findings.md
./env/bin/python results/distribution_analysis/scripts/provenance.py    # provenance
```

`compute.py` takes roughly 15 minutes, almost all of it in the exact
hypervolume survival grids, which are `(19L)²` cells per run.

`compute.py` needs the run directories (local, gitignored);
**`figures.py` needs only `tables/`**, which are committed. `verify.py`
re-derives the Pareto mask against a brute-force definition, asserts the
shared-grid hypervolume equals the repository's own estimator bit-for-bit,
checks that every histogram and CCDF is a valid distribution, that histogram
means reproduce the exact means, that `E[max]` at `N=1` equals the mean, and
that no exported table contains a per-variant column.

## 8. Scope

Every reward here is a **frozen predictor score**, not a measurement. On unseen
variants the activity predictors run ρ = 0.41–0.88, and the OXDA development
target is second-weakest at 0.55. Comparisons between methods are valid as
comparisons — same predictor, same candidate space, same normalization — but
**nothing in this directory demonstrates improved biology.** See
`CROSS_ENZYME.md` §5.
