# Experiment G protocol (pre-registration)

Written and committed **before** any calibrated reward table was built, any
post-training run was launched, and any number on the evaluation population was
computed. Everything below was fixed in advance; §7 records what was still open
and why that is acceptable.

Repository state at writing: `2f6332d` (Experiment F).

---

## 1. What is being tested

`train.py` forms per-sample cross-entropy weights as

```
w = 1 + eta * minmax_norm(g)
```

where `minmax_norm` rescales the marginal reward into [0, 1] **within the
rollout batch** and, for the `mean_activity` objective, `g` is the predicted
activity itself. The hypothesis under test is that replacing the raw predicted
score by an estimate of the **conditional mean measured activity given that
score** yields a more useful learning signal, measured by experimental mean
activity on a held-out population.

**Primary endpoint.** Experimental (measured) mean activity of the frozen
proposal distribution on the evaluation population, min-max scaled exactly as
in Experiments D/E/F.

**Primary comparison.** Calibrated reward vs. standard reward optimization
(`mean_activity`, eta = 100), matched on every other configuration field and
averaged over the same three seeds.

---

## 2. Data roles

The MultiFit predictor was fit five times under
`KFold(n_splits=5, shuffle=True, random_state=0)` over the 6387 measured
variants, so **the five test sets partition the measured set**. Verified in
`scripts/g0_protocol_audit.py`. Hence:

| Role | Population | n | Predictions used | Purpose |
|---|---|---|---|---|
| `FIT` | each fold's train + val | 5109 per fold | — | collaborator's reward-model fitting; never used here |
| `DEV` | union of fold-1..4 test sets | 5109 | **out-of-fold** (each variant scored by the fold that held it out) | reward-model characterization (G1), calibration fitting, method selection (G2) |
| `EVAL` | fold-0 test set | 1278 | fold-0 predictor (the reward actually optimized) | final evaluation, read once |

`DEV` and `EVAL` are disjoint by construction. **No calibration map, bin edge,
threshold or hyperparameter is fit on, or selected using, an `EVAL` label.**

### 2.1 Why out-of-fold predictions on DEV

`DEV` is exactly fold-0's train + val, so the *fold-0* predictor has memorized
it. Using fold-0 scores there would fit the calibration map to a memorized
score-label relationship. Each `DEV` variant is therefore scored by the fold
that held *it* out, so every prediction used for calibration was out-of-sample
for the model that produced it.

### 2.2 Why cross-fold transfer is admissible

The calibration map is fit on folds 1-4 and applied to fold-0 scores. This is
licensed only if the five predictors are exchangeable. Declared check, to be
reported whatever it shows: held-out Spearman per fold, and the per-fold
out-of-fold score distribution. Scores are standardized within each fold's own
6916-row candidate table before fitting, which is a positive affine map and
therefore invisible to training (§3).

### 2.3 Indirect leakage through the five checkpoints

The folds share 4/5 of their training data, so the 5-fold **ensemble** table is
*not* an independent predictor: on `EVAL` it is contaminated, because four of
the five members trained on nothing but. Declared check: ensemble Spearman on
`EVAL` vs. fold-0's. If the ensemble is materially more accurate there, the
ensemble table is unusable as a reward for any run evaluated on `EVAL`, and
that is to be stated as a finding regardless of convenience.

### 2.4 Exploratory status

`EVAL` is the fold-0 test set, which Experiments D, E and F already inspected.
It is therefore **not virgin data**, and every `EVAL` number in Experiment G is
labelled exploratory, as in F. No untouched measured population exists for a
fold-0-reward generator: for predictor fold *k* the only out-of-sample variants
are fold-*k*'s test set, so "calibrate out-of-sample" and "evaluate
out-of-sample" compete for the same rows unless the calibration is transferred
across folds, which is what this protocol does. The residual mitigation is
procedural, not statistical, and is this document.

---

## 3. The affine-invariance that constrains the design

`minmax_norm` is invariant to `r -> a*r + b` for any `a > 0`. The training
weights, and hence the whole trajectory, are therefore **exactly** unchanged by
any positive affine map of the reward. Three consequences are fixed in advance:

1. **"Original reward" and "linear calibration" are the same method.** Linear
   calibration is a null control whose predicted effect is exactly zero. If the
   two arms differ by more than float noise, the pipeline is broken.
2. Calibration quality must be scored **modulo positive affine maps**. The
   primary metric is therefore the MSE of the measured value against the best
   positive-affine rescaling of the representation (`affine_optimal_mse`).
   Scoring raw MSE would penalize representations for a location and scale that
   training cannot see.
3. Only the *shape* of a map matters. All candidate maps except `binned` are
   monotone, so they leave the induced **ranking** of candidates untouched and
   differ only in **spacing**. Experiment G is a test of reward *spacing*.

---

## 4. Reward representations

Six, fixed in advance, all fit on `DEV` only:

| Name | Definition | Role |
|---|---|---|
| `original` | identity | reference |
| `linear` | OLS fit of measured on score | null control (§3.1) |
| `binary` | `1[s > tau]`, `tau` = **DEV median score** | coarse discrimination only |
| `binned` | piecewise-constant mean over **DEV score deciles** | piecewise-constant conditional mean |
| `isotonic` | `sklearn` isotonic regression, `out_of_bounds="clip"` | monotone nonparametric conditional mean |
| `lsc` | `log sigmoid((s - ref) / scale)`, Wang et al. arXiv:2402.00742 | concave, diminishing returns |

Pre-registered hyperparameters: 10 bins, binary threshold at the median. `lsc`
has two shape parameters with no canonical value for this setting; they are
grid-searched **on DEV** over `ref` in the 5th-95th DEV score percentiles (19
points) and `scale` in {0.125, 0.25, 0.5, 1, 2, 4}, minimizing the same primary
metric. This gives `lsc` a selection advantage over the others on DEV, which
must be disclosed in the report.

### 4.1 Calibration metrics

* **Primary:** out-of-sample `affine_optimal_mse`, by 5-fold cross-validation
  *within* `DEV` (folds assigned by `kfold_indices(n, 5, seed=20261224)`; map
  refit on each training part, scored on the held-out part).
* Secondary: per-bin conditional bias, mean absolute calibration error, and
  pairwise ranking accuracy (AUC) between measured quintiles.

---

## 5. Pre-registered selection rule

> The arm reported as **"Calibrated reward"** in the primary results table is
> the representation with the lowest out-of-sample cross-validated
> `affine_optimal_mse` on `DEV`, excluding `original` and `linear` (which are
> the reference and its null control). Ties beyond 1e-5 in MSE are broken by
> the earlier entry in the §4 table.

All six representations are nonetheless trained and evaluated, and all are
reported in an appendix table. The headline row is whichever the rule selects,
decided before any `EVAL` number exists. No `EVAL` result may change which row
is the headline.

---

## 6. Post-training runs

Matched to the existing `meanact_eta100` triple on every field:

```
objective      mean_activity        eta            100.0
weighting      affine               num_steps      500
model          esm2_t12_35M_UR50D   batch_size     256
learning_rate  1.0e-5               temperature    1.0
seeds          42, 43, 44           predictor_fold 0
```

Only `predictions_csv` differs, pointing at the calibrated fold-0 table for
that representation. The `expression` column is carried through unchanged; only
`activity` is calibrated, because the objective is `mean_activity`.

The **standard reward optimization** row reuses the existing frozen runs
`meanact_eta100`, `meanact_eta100_seed43`, `meanact_eta100_seed44` rather than
retraining them, so the comparison is exactly matched. The newly trained
`original` arm is a second control: writing an identity-calibrated table must
reproduce those runs.

**Evaluation is a single pass.** Each run's exact proposal distribution over
the 6916 candidates is read from its `mutation_distribution.csv`, restricted to
`EVAL`, renormalized, and scored against measured labels, exactly as in
Experiments D/E/F. Reported: predicted mean, experimental mean, improvement
over pretrained, improvement over standard, seed spread, and probability mass
on the measured population.

### 6.1 Retrospective check, run before any new training

Using the 322 frozen runs that already exist, test whether a calibrated
predicted mean is a better *estimator* of the measured mean than the raw
predicted mean. This needs no new compute and is the question
`Calibeating Prediction-Powered Inference` (arXiv:2604.21260) poses. Run-level
statistics use a cluster bootstrap over configuration families (every config
field but the seed), as in Experiment F; the 322 runs are not 322 independent
replicates.

---

## 7. What is deliberately left open

* The *direction* of the result. The hypothesis may fail. Experiment F found
  the predictor's usable signal is coarse, which predicts that `binary` and
  `binned` lose little; it also found the measured gain already comes almost
  entirely from avoiding bad candidates, which leaves calibration less headroom
  than the motivation assumes. Both readings are recorded here so that neither
  can be presented afterwards as the prediction.
* Whether any difference will be resolvable at three seeds. Three seeds was
  chosen for exact matching with the existing arms, not for power. If the seed
  spread swamps the between-method differences, that is the finding, and the
  protocol does not permit adding seeds to the winning arm only.
* `eta = 100` is inherited, not tuned for calibrated rewards. A calibrated
  reward changes the spacing that `eta` multiplies, so the inherited value may
  suit it worse. Not tuned, because tuning on `EVAL` is forbidden and `DEV` has
  no generator.

---

## 8. Stop conditions

Report as a blocker, rather than working around it, if:

* the five test sets do not partition the measured set;
* the per-fold held-out accuracies are not comparable, voiding cross-fold
  transfer;
* no representation beats `original` on the primary DEV metric, in which case
  the primary table is still produced and reported as a negative result.

---

## 9. Deviations from this pre-registration

Recorded after the fact, as deviations should be.

1. **`lsc_paper` was added after the literature review.** The pre-registered
   `lsc` grid-searches a reference and a scale parameter. Wang et al.
   (arXiv:2402.00742) specify neither: their Theorem 1 transform is
   `log sigmoid(r - r_ref)` with no scale, and `r_ref` fixed at the 85th
   percentile of the base distribution's rewards. Rather than redefine a
   pre-registered arm, the published form was added as a clearly labelled
   extra arm, **excluded from the selection rule in §5** and reported only in
   the appendix table.

2. **Seeds were extended from 3 to 8 per arm.** The 3-seed exact permutation
   test bottoms out at p = 0.200, so it could not have rejected anything.
   Seeds 45–49 were added to **every arm simultaneously**, never to a winner
   alone, as §7 requires. The 3-seed result is still reported alongside.

3. **Six replicate runs were added to measure the noise floor.** Not planned,
   because the floor was expected to be negligible. Three identical-config
   reruns at each of seeds 42–44 established that the pipeline is
   bit-reproducible on fixed hardware, which in turn established that the
   `linear` arm's spread is chaos amplification rather than nondeterminism —
   and that it is the right reference for every comparison.

4. **The affine-invariance check moved.** §3 asserted the weights are
   invariant to a positive affine map of the reward. They are, to `5.7e-14`,
   but only once `minmax_norm`'s `1e-8` epsilon is removed; with it the
   residual is `4.0e-06`. `verify.py` now checks both halves rather than a
   single tolerance. This was a wrong assumption in the pre-registration, not
   a wrong result.

5. **No confirmatory population was found.** §2.4 anticipated this. Every
   EVAL number remains exploratory.
