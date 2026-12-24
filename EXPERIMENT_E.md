# Experiment E — Bridging the gap between predicted and experimental discovery (OXDA_RHOTO)

**Question.** Where does the gap between predicted and experimental discovery
come from, does it depend on the screening budget, and which assumptions
behind uncertainty-aware and conservative optimisation does our existing
evidence actually support?

**Nature of the work.** Retrospective. No model was trained, no candidate was
generated and no generator was optimised. Enumerated distributions at
intermediate checkpoints were recomputed from frozen snapshots by a
deterministic forward pass; the step-500 recomputation reproduces each run's
already-published distribution to a total variation below `4e-8`, which is
what licenses the rest.

**Headline.** The gap is a *budget* phenomenon, and it has a mechanism.
Across 322 frozen OXDA runs, a run's improvement in predicted Best@N predicts
its improvement in measured Best@N almost perfectly at N = 1 (Spearman
**+0.74**) and not at all from N = 10 onward (**+0.10**, CI spanning zero).
Post-training reliably raises *average* measured activity and reliably lowers
*large-budget* measured discovery. The reason is that the predictor's ranking
information is concentrated away from the top: its agreement with measurement
falls from 0.55 overall to **+0.03** among its own top decile — worse than a
tail-neutral predictor with the same global correlation — while the expected
maximum weights exactly that region, with weight `N·F(r)^(N-1)`. Of the
literature's assumptions, the one that survives cleanly is the uncertainty
signal: across-fold disagreement tracks prediction error (**+0.41**) and
remains informative after conditioning on the predicted score (**+0.47**).

Deliverables: [`results/experimental_transfer/`](results/experimental_transfer/) —
`data_audit.csv`, `tables/`, `figures/`, `main_tables.tex`,
`appendix_tables.tex`, `provenance.json`, `scripts/`.

> Predictor scores are not measurements. The measured labels are published
> ProteinGym DMS values (Vanella et al. 2023); they are used for analysis only
> and never entered training, reward computation, checkpoint selection or
> hyperparameter choice. **No biological claim is made anywhere in this
> document.**

Reference commit for the brief: `6a854ea`. Experiment D's published aggregate
numbers were recomputed from raw artifacts before any new analysis and all 24
reproduce to within `5e-4` (`scripts/reproduce_d.py`).

---

## 1. Evaluation validity — what can honestly be measured

Full results in `results/experimental_transfer/data_audit.csv` (54 checks:
14 pass, 12 warn, 8 fail, 20 informational). The brief asks for four
observation classes to be distinguished and not treated as interchangeable.
Computed, not assumed:

| class | definition | n |
|---|---|---|
| **A** | used by the reward (fold-0) predictor | 5,109 |
| **B** | independent of the reward predictor | **1,278** |
| **C** | independent of *all five* ensemble members | **0** |
| **D** | already inspected during research | 1,278 |

Two consequences run through everything below.

**C is empty.** The five folds' test sets exactly partition the 6,387 measured
variants (verified: zero pairwise overlap, union = 6,387), so every measured
variant sits in the training data of four of the five folds. No measured
variant has a fully out-of-sample ensemble prediction, and none has a fully
out-of-sample *spread*. The ensemble's apparent Spearman of 0.800 against
measurement is inflated by **+0.267** over its honest cross-validated value of
0.533. The ensemble is therefore never used as ground truth.

**B and D coincide exactly.** The only population unbiased with respect to the
reward is also the only one Experiment D already reported on. There is no
untouched confirmatory split in these artifacts, so every analysis here on
fold-0 test is **exploratory** in the strict sense. This is recorded as a
`warn` verdict on its own row rather than as a footnote.

Label hygiene was re-verified mechanically: no experimental label is read by
`train.py`, `objectives.py`, `rewards.py`, `generator.py`, `metrics.py`,
`evaluate.py` or `algorithms.py`, and no run config references one. One honest
qualification carries over from Experiment D: η and the learning rate were
selected on *predictor* metrics. That is not label leakage, but it is a
surrogate-selection bias shared by every arm in every comparison here.

---

## 2. E1 — Where does prediction fail?

The hypothesis was that prediction errors concentrate in the upper tail. It is
half right, and the half that is wrong matters.

### Rank agreement collapses in the tail, and more than it should

Reward predictor, its own held-out split, activity (n = 1,278):

| conditioning | Spearman | correlation-matched null | outside null? |
|---|---|---|---|
| all | +0.551 | +0.550 | — |
| top 50% | +0.367 | +0.360 | no |
| top 25% | **+0.139** | +0.295 | **yes** (z = −3.1) |
| top 10% | **+0.031** | +0.241 | **yes** (z = −2.5) |

Conditioning on a high quantile attenuates any correlation automatically, so
the raw decay is not by itself a finding. The comparison column is a Gaussian
copula matched to the *same global Spearman* — a predictor that is
tail-neutral by construction. Falling below its 95% interval is a tail failure
that the global correlation does not explain, and from the top 25% down that
is what happens. Recall@50 and recall@100 are likewise below the null
(z = −2.7 and −4.6). Among the 10 highest-predicted held-out variants,
**none** is in the true top 10.

### The apparent tail optimism is *not* a finding

The signed standardised residual `z_pred − z_meas` rises monotonically from
−1.07 in the bottom decile to **+0.78** in the top. That looks like systematic
overestimation of the best candidates — the optimiser's curse — and it is
exactly what one would want in order to justify conservative optimisation.
It does not survive the null: the matched tail-neutral predictor gives
**+0.757 [0.631, 0.884]** in its top decile, against the observed +0.777
(z = +0.30). The rise is regression to the mean at ρ = 0.55 and nothing more.

**So: the predictor is not more *biased* in the tail than its correlation
implies, but it is substantially less *informative* there.** For Best-of-N,
which only ever consumes within-tail ranking, the second is the one that bites.

See `figures/E1_prediction_calibration.pdf`, `figures/E1_error_by_quantile.pdf`,
and tables `predictor_accuracy.csv`, `quantile_calibration.csv`,
`tail_reliability.csv`, `tail_null_reference.csv`.

---

## 3. E2 — Screening budget and transfer

This is the centre of the study. The repository holds **322 frozen OXDA runs**
that share one reward table, one candidate space and one checkpoint step,
spanning four discovery objectives and five training algorithms. Evaluating
all of them on identical populations turns a three-seed comparison into a
well-powered regression.

Changes are relative to the pretrained generator and taken strictly within
scale — predicted against predicted, measured against measured. The two are
never subtracted from one another.

| N | mean Δ predicted | mean Δ experimental | SD Δ exp. | Spearman(Δpred, Δexp) | 95% CI |
|---|---|---|---|---|---|
| 1 | +0.045 | **+0.009** | 0.012 | **+0.741** | [+0.690, +0.787] |
| 2 | +0.040 | +0.007 | 0.013 | +0.546 | [+0.468, +0.617] |
| 3 | +0.036 | +0.005 | 0.014 | +0.330 | [+0.233, +0.421] |
| 5 | +0.032 | +0.002 | 0.017 | +0.144 | [+0.037, +0.245] |
| 10 | +0.026 | −0.001 | 0.025 | **+0.096** | [−0.007, +0.203] |
| 100 | +0.010 | −0.015 | 0.063 | +0.056 | [−0.054, +0.162] |
| 500 | +0.000 | **−0.054** | 0.069 | +0.042 | [−0.066, +0.152] |
| 1000 | −0.000 | −0.056 | 0.064 | *not interpretable* | — |

Two things to read off it.

**Transfer is real at N = 1 and gone by N = 10.** The correlation falls from
+0.74 to +0.10 with a CI that includes zero, and stays there. Predicted gains
buy measured gains in the *mean*, and buy nothing in *discovery*.

**The sign of the measured effect flips with budget.** Post-training is worth
+0.009 at N = 1 and −0.054 at N = 500. This reproduces across all four
objectives and all five algorithms (`appendix_tables.tex`, Table
`tab:e-by-method`): every algorithm shows Δ predicted between +0.023 and
+0.033 at N = 10 and Δ experimental within ±0.003 of zero. **No optimiser
converts a predicted gain into a measured one**, which is consistent with
Phase 6's finding that the choice of optimiser is largely immaterial here.

Absolute measured Best@N on the held-out split, pooled by objective:

| | N = 1 | N = 10 | N = 100 | N = 1000 |
|---|---|---|---|---|
| Uniform | 0.208 | 0.432 | **0.632** | 0.748 |
| Pretrained | 0.229 | 0.437 | 0.623 | **0.753** |
| Expected reward (64 runs) | **0.245** | 0.424 | 0.585 | 0.682 |
| Best-of-N (87 runs) | 0.232 | 0.434 | 0.599 | 0.681 |
| Hypervolume (95 runs) | 0.234 | **0.443** | 0.629 | 0.715 |
| Scalarised (61 runs) | 0.247 | 0.440 | 0.614 | 0.704 |

### A caveat that changes a conclusion

At N = 1000 the predicted metric is at the population ceiling for **99.1%** of
runs (mean |Δ predicted| = 7e-05). The correlation there is between a
near-constant and a variable and is *not* evidence of anything; it is flagged
per row in `budget_transfer.csv` (`predicted_at_population_ceiling`) and
excluded from the headline. The experimental metric is **not** saturated
(11.8% at ceiling, SD 0.064), so the *decline* in measured Best@1000 is real
even though the correlation at that budget is not usable.

See `figures/E2_budget_transfer.pdf`, tables `budget_transfer.csv`,
`paired_changes.csv`.

---

## 4. E3 — Distribution shift

**What exists.** Of 683 OXDA runs, exactly 8 kept numbered snapshots. All 8
are the same configuration family — hypervolume objective, η = 60, 500 steps —
differing in reference mode and seed. **Trajectory conclusions are conditional
on that objective and that reward strength**; no `mean_activity` or
`best_of_n` run kept intermediate checkpoints. Snapshots are 100 steps apart;
dynamics between them are undetermined and nothing is interpolated. No step
was selected using measured outcomes — every step is reported.

Mean across the 8 runs:

| step | KL from init | effective support | predicted Best@10 | exp. Best@10 | exp. Best@1000 |
|---|---|---|---|---|---|
| 0 | 0.000 | 3,342 | 0.718 | 0.437 | 0.753 |
| 100 | 0.976 | 1,119 | 0.763 | 0.445 | 0.755 |
| 200 | 1.392 | 787 | 0.768 | 0.447 | 0.756 |
| 300 | 1.582 | 670 | 0.771 | 0.443 | 0.743 |
| 400 | 1.694 | 611 | 0.772 | 0.446 | 0.743 |
| 500 | 1.779 | 576 | 0.772 | 0.444 | **0.718** |

Post-training concentrates the law hard: entropy falls 8.11 → 6.35 nats and
effective support collapses **3,342 → 576**, a factor of 5.8. Predicted
performance rises and then saturates — most of the gain is in by step 100.
Measured Best@10 is flat throughout. Measured Best@1000 declines by −0.035.

**The honest limit of this.** A within-run sign test over steps 100→500 finds
predicted Best@10 rising in **8/8** runs (p = 0.008, mean Kendall τ = +0.98),
KL rising in 8/8 and effective support falling in 8/8 — but measured Best@10
and Best@1000 decline in only **5/8** (p = 0.73). The aggregate decline at
N = 1000 is real; a *monotone per-run trend* is not established at n = 8.
Likewise the across-(run, step) association between drift and transfer is weak
and not significant (KL vs measured Best@1000: ρ = −0.23, p = 0.15), because
runs at the same step barely differ in drift. **Distribution shift is not
shown here to cause the transfer gap.**

A mechanical observation that does connect the two: with an effective support
of 576, a budget of N = 1000 cannot draw 1000 distinct candidates, so
large-budget discovery is bounded by coverage that post-training has spent.

Internal consistency: predicted metrics recomputed from the snapshots match
each run's own `metrics.csv` to `2.9e-08`.

See `figures/E3_distribution_shift.pdf`, table `distribution_shift.csv`.

---

## 5. E4 — Reliability of the uncertainty estimates

**What the signal is.** The only uncertainty handle in these artifacts is the
across-fold standard deviation. Because the five test sets partition the
measured set, that is **cross-validation variability, not epistemic
uncertainty** — four in-sample folds plus one out-of-sample fold, for every
measured variant. This is recorded per row in `uncertainty_audit.csv`.

Spearman against `|z` error`|`, activity:

| penalty | reward predictor, held out (n=1278) | cross-validated held out (n=6387) |
|---|---|---|
| Spread | **+0.409** [+0.359, +0.457] | **+0.465** [+0.444, +0.485] |
| Partial, given score | **+0.471** | **+0.529** |
| Spread residual of score | +0.452 | +0.523 |
| Fitted on score *(control)* | −0.081 | −0.060 |
| Shuffled *(control)* | −0.000 [−0.052, +0.052] | −0.001 [−0.026, +0.023] |

The signal is real against a shuffled control, and — the part that was not
known before — it **strengthens** when conditioned on the predicted score
(+0.409 → +0.471). Spread is negatively correlated with the score (−0.36), and
that suppression was hiding part of the signal. The score-only control carries
essentially nothing (−0.081), so the penalty is not a restatement of the
score.

Accuracy within spread deciles falls from +0.761 in the most-agreeing decile
to **−0.215** in the least: where the folds disagree most, the predictor's
ranking is anti-correlated with measurement.

**The assumption behind LCB-style conservative selection is therefore
supported on this data — with the standing caveat that no measured variant has
a fully out-of-sample spread**, so this is a lower bound on how well a genuine
epistemic estimate might do, measured through a proxy that is partly
in-sample.

See `figures/E4_uncertainty_reliability.pdf`, tables
`uncertainty_reliability.csv`, `uncertainty_audit.csv`.

---

## 6. E5 — Why the gap grows with budget

Claims below are labelled by kind, as the brief requires.

**Exact identity (1).** For a law on `[a, b]` with CDF `F`,
`J_N(F) = E[max of N draws] = a + ∫ [1 − F(t)^N] dt`.

**Exact identity (2).** Hence for two laws on the same support,
`J_N(F_pred) − J_N(F_true) = ∫ [F_true(t)^N − F_pred(t)^N] dt`.
Verified numerically on the real OXDA CDFs to `4.5e-05` over 60
(scaling, method, N) combinations.

**Exact identity (3), the sensitivity relation.**
`|δJ_N/δF(r)| = N·F(r)^(N−1)`. Verified by complex-step differentiation to a
maximum relative error of **3.5e-12** across N ∈ {1, 2, 10, 100, 1000}, with
the sign agreeing in every case. (The derivative is negative: pushing mass
below a threshold can only lower the expected maximum.)

The same factor weights a *learning* perturbation at `r` and a *prediction
error* at `r`. That is the structural statement the paper wants:

> The mechanism that makes Best-of-N sensitive to exceptional candidates is
> the mechanism that makes it sensitive to upper-tail prediction error. They
> are the same derivative.

**Empirical observation.** Share of the total gap contributed by each region
of the reward axis (Best-of-N run, held-out split, min-max scaling; region 10
is the highest activity):

| region | N = 1 | N = 10 | N = 100 | N = 1000 |
|---|---|---|---|---|
| 1–5 | 0.537 | 0.104 | 0.000 | 0.000 |
| 6–8 | 0.416 | 0.631 | 0.365 | 0.131 |
| 9–10 | **0.047** | **0.265** | **0.635** | **0.869** |

As the budget grows the discrepancy migrates into precisely the region where
E1 showed the predictor has no ranking information left. The same migration
holds under the population-quantile scaling (`appendix_tables.tex`), so it is
not an artifact of min-max.

**Not claimed.** That increasing N necessarily increases the *total* error.
The integrand is a difference of two N-th powers and can take either sign; on
this data the total gap in fact *shrinks* with N for every method (Best-of-N:
+0.323 at N = 1 to +0.151 at N = 1000). What grows is the share of the gap
that sits in the upper tail, together with the sensitivity weight on it.

See `figures/E5_error_decomposition.pdf`, tables `error_decomposition.csv`,
`decomposition_verification.csv`, `sensitivity_identity.csv`.

---

## 7. Executive summary

**1. What is the strongest evidence of surrogate overoptimisation?**
The budget-dependent sign flip across 322 runs: mean measured Δ is +0.009 at
N = 1 and −0.054 at N = 500, while mean predicted Δ stays positive throughout.
Supporting it, the E3 trajectory shows predicted Best@10 rising monotonically
in 8/8 runs while effective support collapses 5.8-fold and measured Best@1000
falls by 0.035. The weakest link is that the per-run decline is 5/8, not 8/8.

**2. Which aspects of prediction error are most associated with failed
transfer?** Loss of *ranking information* in the upper tail, not bias there.
Tail Spearman falls to +0.03 in the top decile and is below a
correlation-matched null from the top 25% down; recall@10 is 0. The signed
tail optimism, by contrast, is fully explained by attenuation and is not
evidence of a pathology.

**3. Does screening budget materially change the conclusions?** Decisively.
At N = 1 post-training is a clear win and predicted gains transfer at +0.74.
At N ≥ 10 the transfer correlation is indistinguishable from zero and the
measured effect turns negative. Any claim about these methods must name its
budget.

**4. Is predictor uncertainty independently validated?** Partially. The signal
is real (+0.41 against a null shuffled control at 0.00) and survives
conditioning on the score (+0.47). But it is cross-validation variability, not
epistemic uncertainty, and **no measured variant has a fully out-of-sample
spread**, so it is not independently validated in the strict sense.

**5. Which hypotheses from the literature are supported?**

| approach | assumption needed | verdict on this data |
|---|---|---|
| Ensemble | averaging improves out-of-sample prediction | **not established** — ensemble accuracy is inflated +0.267; honest value 0.533, below fold-0's own 0.551 |
| LCB | uncertainty indicates error | **supported** — +0.41, survives partialling and controls |
| Bayesian Best-of-N | joint predictive uncertainty is calibrated | **not testable here** — no out-of-sample spread exists |
| Conservative optimisation | surrogate overestimation is systematic | **not supported** — tail optimism matches the attenuation null |
| Prior preservation | drift is associated with worse transfer | **not established** — ρ = −0.23, p = 0.15 |
| Ranking-based | tail ranking explains discovery better than global accuracy | **supported** — global ρ = 0.55 coexists with tail ρ = 0.03, and E5 shows the budget weights the tail |

Note that rows 2 and 4 point in different directions, and both are correct:
disagreement usefully flags *where* the predictor is unreliable, while the
predictor is not *systematically optimistic* beyond attenuation. An
uncertainty-aware method should therefore be motivated as recovering ranking
information, not as correcting a bias.

**6. What evidence remains unavailable?**
- Any population independent of all five folds (class C is empty).
- Any confirmatory split: B and D coincide, so all of this is exploratory.
- Trajectories for objectives other than hypervolume at η = 60.
- Dynamics between 100-step snapshots.
- A trained uncertainty-aware arm. Experiment D's `uncertainty_best_of_n` row
  is still blank, and nothing here fills it — E4 establishes the *assumption*
  such a method needs, not the method's performance.
- Any cross-target evidence. This is OXDA only.

**7. Which results are appropriate for the main manuscript?**
The budget-transfer table (§3) and `figures/E2_budget_transfer.pdf`; the tail
reliability table against the matched null (§2) and
`figures/E1_prediction_calibration.pdf`; and the E5 identities with
`figures/E5_error_decomposition.pdf`, which supply the mechanism linking the
two and connect to the existing Proposition 3. The E3 trajectory belongs in
the appendix with its single-objective caveat stated. The E4 uncertainty
result belongs in the appendix or in the motivation for future work, not as a
result about discovery performance.

### Empirical findings vs. proposed explanations

*Findings.* The budget-dependent decay of transfer (+0.74 → +0.10); the
sub-null tail ranking collapse; the attenuation-consistent tail optimism; the
support collapse during training; the uncertainty signal and its survival
under partialling; the three verified identities and the measured migration of
the gap into the upper tail.

*Proposed explanations, not established here.* That support collapse
*causes* the large-budget decline (mechanically plausible, 576 < 1000, but the
drift–transfer association is not significant). That recovering tail ranking
would restore transfer. That an uncertainty-aware objective would improve
measured Best@10 — E4 supports the premise, and the Experiment D retrospective
found LCB selection inconclusive at exactly N = 10.

### Negative and contradictory results

- Tail optimism is **not** beyond the attenuation null — this contradicts the
  natural reading of E1's raw decile profile and removes the simplest
  motivation for conservative optimisation.
- Distribution shift is **not** significantly associated with transfer failure.
- The within-run trend in measured performance is **not** monotone (5/8).
- The N = 1000 transfer correlation is **not interpretable** because the
  predicted metric saturates — the headline is stated for N ≤ 100 only.
- The ensemble's honest accuracy (0.533) is **below** the single fold-0
  predictor's (0.551), so ensembling is not shown to help here.

---

## 8. Reproducing

```bash
./env/bin/python results/experimental_transfer/scripts/reproduce_d.py     # gate
./env/bin/python results/experimental_transfer/scripts/audit_e.py
./env/bin/python results/experimental_transfer/scripts/e1_prediction.py
./env/bin/python results/experimental_transfer/scripts/e1b_tail_null.py
./env/bin/python results/experimental_transfer/scripts/e2_budget.py
./env/bin/python results/experimental_transfer/scripts/e3_shift.py        # needs cache
./env/bin/python results/experimental_transfer/scripts/e4_uncertainty.py
./env/bin/python results/experimental_transfer/scripts/e5_decomposition.py
./env/bin/python results/experimental_transfer/scripts/figures_e.py
./env/bin/python results/experimental_transfer/scripts/tables_tex.py
./env/bin/python results/experimental_transfer/scripts/verify_e.py        # 34 checks
./env/bin/python results/experimental_transfer/scripts/provenance_e.py
```

E3 needs the snapshot enumerations, which are recomputed on a GPU by
`sbatch slurm/e3_enumerate.sh` and cached off-repo at
`/work/zp70/enzyme_e_cache/`. They carry per-variant predictor scores and are
deliberately never committed.

`verify_e.py` passes **34/34**, including: the hoisted estimator against
Experiment D's verified `exact_expected_max` (`1e-12`); one run's exported
deltas rebuilt end-to-end from raw artifacts (exact); identical evaluation
populations across all runs; the held-out population equal to
`splits_fold0/fold_0_test.csv`; the step-500 re-enumeration against the
published distributions (TV `3.8e-08`); all three identities; and a disclosure
scan confirming no export carries a variant identity, sequence or per-variant
score.
