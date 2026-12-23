# Experiment D — discovery under reward uncertainty (OXDA_RHOTO)

Retrospective analysis. No model was trained, loaded or sampled. Findings and
interpretation are in [`../../EXPERIMENT_D.md`](../../EXPERIMENT_D.md); this
file describes the artifacts.

## Files

| file | contents |
|---|---|
| `data_audit.csv` | 50 checks on whether the existing data supports an independent evaluation: coverage, reward provenance, train/test overlap, ensemble independence, predictor accuracy, uncertainty quality, label leakage, per-method measurement coverage, normalisation consistency. One row per check with a `verdict` of pass / warn / fail / info. |
| `main_results.csv` | The main table. One row per (run or method) × evaluation population. `level='run'` rows are individual seeds; `level='method'` rows aggregate the matched seeds and carry `*_sd` across-seed standard deviations. Predicted and experimental Best@N for N ∈ {1,2,3,5,10,20,50,100,200,500,1000}, means, discrepancy, and measurement coverage. |
| `calibration.csv` | Three analyses in one table, keyed by `analysis`: `uncertainty_bins` (error and accuracy by decile of across-fold spread), `accuracy_vs_confidence` (accuracy when restricted to the most-confident fraction), `lcb_selection` (retrospective selection by `predicted − κ·spread`, with shuffled and decomposition controls), plus `lcb_penalty_structure`. |
| `provenance.json` | Inputs and outputs pinned by sha256, run configs, fold structure, estimator definitions, what was deliberately withheld, environment, reproduce commands. |
| `figures/` | `figure_D1_transfer` (headline), `figure_D2_budget`, `figure_D3_calibration`, `figure_D4_lcb_selection`. Vector PDF + 400 dpi PNG. |
| `scripts/` | `common.py` (loaders, exact estimators), `audit.py`, `evaluate_d.py`, `calibration.py`, `figures_d.py`, `verify_d.py`, `provenance_d.py`. |

## Reading the table

Three facts are needed to read `main_results.csv` correctly.

**The reward is one fold.** Every OXDA run optimised
`data/predictions_fold0.csv`, a single MultiFit fold-0 checkpoint — not the
5-fold ensemble. That predictor was fitted on 5,109 of the 6,387 measured
variants.

**Only `population='fold0_test'` is unbiased.** Those 1,278 variants are the
ones the reward predictor never saw. `population='all_measured'` is included
as a contrast and is optimistically biased; `population='full_space'` has
exact predicted metrics but only *bounds* for experimental ones, because 529
candidates have never been measured.

**Experimental metrics are conditional.** The learned distribution is
restricted to the evaluation population and renormalised. `mass_on_population`
is the probability that discards — about 0.19–0.21 for the held-out split — and
should be quoted alongside any experimental number taken from here.

The `uncertainty_best_of_n` arm is present with no values: no uncertainty-aware
objective exists in `objectives.py` and no run was ever trained with one.
`uniform_reference` is synthesised (uniform over the candidate space), marked
`seed=-1`, and is a reference rather than a method.

## Estimators

The candidate space is finite and fully enumerated (6,916 single mutants), so
every quantity is **exact**, not Monte Carlo:
`E[max] = Σ_k v_k (F_k^N − F_{k−1}^N)` over distinct values, computed in
float64 and weighted by the learned probabilities. Candidates are never
treated as equiprobable. `verify_d.py` checks this against
`metrics.exact_expected_max` and against Monte Carlo, including tie-heavy
cases (measured DMS scores repeat).

## Disclosure

Every export is an aggregate: per-run and per-method scalars, decile bins, and
selection summaries. No per-variant identity, sequence, predictor score or
measured label appears in any file, and `verify_d.py` asserts this. The reward
normalisation bounds and the raw MultiFit score range are deliberately
withheld — the analysis is reported in normalised units and the input tables
are pinned by sha256 instead. The measured-activity min-max bounds *are*
recorded in `provenance.json`, because the measurements are published
ProteinGym data and the bounds are needed to convert normalised experimental
values back to measured units.

## Caveat

Predictor scores are not measurements. The experimental labels are published
DMS values used for analysis only; they never entered training, reward
computation, checkpoint selection or hyperparameter choice. No biological
claim is made.
