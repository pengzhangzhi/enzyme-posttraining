# Experiment G — Post-training with calibrated rewards

**Question.** Does accounting for a reward model's limitations — replacing its
raw predicted score with an estimate of `E[measured | predicted]` — improve the
experimental mean reward of a post-trained generator?

**Answer, in one line.** Calibration demonstrably improves the *predictor*
(out-of-sample MSE falls by a paired, bootstrap-significant margin) and
demonstrably fails to improve the *generator*: every between-arm difference on
the primary endpoint lies inside this pipeline's own run-to-run noise floor,
which we measured directly. The reason the two come apart is specific and
identifiable, and it is the most useful thing here.

Everything below was run under [`results/calibrated_rewards/PROTOCOL.md`](results/calibrated_rewards/PROTOCOL.md),
a pre-registration committed before any calibrated reward table was built or
any evaluation number was computed. The §5 literature review is
[`results/calibrated_rewards/LITERATURE.md`](results/calibrated_rewards/LITERATURE.md).

> **Every reward in this repository is a frozen predictor score.** The measured
> labels are published ProteinGym (Vanella et al. 2023) DMS values, not new
> measurements. Nothing here was validated in a laboratory and no biological
> claim is made.

---

## 1. The audit came first, and it changed the design

### 1.1 The folds give a clean three-way split

The MultiFit predictor was fit five times under
`KFold(n_splits=5, shuffle=True, random_state=0)`, so **the five test sets
partition the 6387 measured variants exactly** (verified). Every measured
variant therefore has exactly one fold for which its label was never seen,
which yields three disjoint roles:

| Role | Population | n | Predictions used | Purpose |
|---|---|---|---:|---|
| `FIT` | each fold's train + val | 5109 | — | the collaborator's fitting data; unused here |
| `DEV` | fold-1..4 test sets | 5109 | **out-of-fold** | characterization, calibration, selection |
| `EVAL` | fold-0 test set | 1278 | fold-0, out-of-sample there | the single evaluation pass |

`DEV` and `EVAL` are disjoint by construction, so no calibration map, bin edge
or threshold ever saw an `EVAL` label.

### 1.2 Why `DEV` must be scored out-of-fold

`DEV` is exactly fold-0's train + val, and the fold-0 predictor has memorized
it:

| fold-0 predictor evaluated on | n | Spearman |
|---|---:|---:|
| its own train + val (= `DEV`) | 5109 | **+0.798** |
| held out (= `EVAL`) | 1278 | **+0.551** |
| all measured | 6387 | +0.748 |

Fitting a calibration map on fold-0's own scores over `DEV` would fit a
memorized relationship. Each `DEV` variant is therefore scored by the fold that
held *it* out. Out-of-fold Spearman is +0.529 on `DEV`, essentially identical
to fold-0's +0.551 on `EVAL`.

### 1.3 The ensemble is unusable, and that is a finding

The brief asked us to check for indirect leakage through the five
cross-validation checkpoints. There is a lot of it:

| predictor on `EVAL` | Spearman |
|---|---:|
| fold-0 (out-of-sample) | +0.551 |
| **5-fold ensemble mean** | **+0.812** |

The ensemble is not a better predictor; four of its five members trained on
those exact labels. **It must not be used as a reward for anything evaluated on
`EVAL`.** We checked: zero of the repository's frozen runs do. This also
forecloses the ensemble route that Coste et al. (arXiv:2310.02743) recommend
for overoptimization — their own caveat about correlated members is, on this
dataset, fatal.

### 1.4 Cross-fold transfer is licensed

The calibration map is fit on folds 1–4 and applied to fold-0 scores, which
requires the five predictors to be exchangeable. Held-out Spearman per fold:
+0.551, +0.525, +0.516, +0.541, +0.531 — a spread of 0.035. Scores are
standardized within each fold's own 6916-row candidate table first (a positive
affine map, invisible to training, see §2), because the raw per-fold score
scales differ by up to 17% in sd.

Transfer was checked on the outcome side too, after the fact: the DEV-fitted
conditional mean, applied to `EVAL`, is off by a mean absolute 0.0097 per
decile with no systematic drift. Transfer holds.

### 1.5 What the audit could not fix

For predictor fold *k*, the only out-of-sample variants are fold-*k*'s test
set. "Calibrate out-of-sample" and "evaluate out-of-sample" therefore compete
for the same rows unless the calibration is transferred across folds — which is
what we do. But `EVAL` is the fold-0 test set, which Experiments D, E and F
already inspected. **No genuinely untouched measured population exists for a
fold-0-reward generator, so every `EVAL` number here is exploratory.** The
mitigation is procedural, not statistical: it is the pre-registration.

---

## 2. One identity constrains the entire experiment

`train.py` forms per-sample weights as

```
w = 1 + eta * minmax_norm(g)
```

where `minmax_norm` rescales to [0,1] **within the rollout batch**. This is
invariant to `r -> a*r + b` for any `a > 0`. Three consequences, fixed in
advance:

1. **"Original reward" and "linear calibration" are the same post-training
   method.** Linear calibration is a null control whose predicted effect is
   exactly zero. Verified directly on the weights: over 200 random batches of
   256 candidates, the two tables agree to `5.7e-14`.

   With one caveat that turned out to matter more than the identity itself.
   `objectives.py:41` is `(g - min) / (max - min + 1e-8)`, and that epsilon does
   not scale with the reward, so the invariance is exact only in the limit. At
   the scale used here the residual is `4.0e-06` — and §6 shows the training
   dynamics amplify it to `2.0e-02` in the endpoint. The null control is
   therefore not a formality: it measures the pipeline's noise floor.
2. Calibration quality must be scored **modulo positive affine maps**, so the
   primary metric is the MSE against the best positive-affine rescaling. Any
   other convention would penalize a representation for a scale training cannot
   see.
3. Every map here except `binned` is monotone, so they leave the induced
   **ranking** of candidates untouched — no map inverts a single candidate pair
   — and differ only in **spacing**. Experiment G is a test of reward spacing.

This is also why Gao et al.'s (arXiv:2210.10760) own logit recalibration is
noted there not to affect best-of-n: it is affine.

---

## 3. What the reward model actually looks like (DEV, out-of-sample)

Replicating Experiment F's reliability findings on 5109 variants that F never
used, scored by a different model, with F's own estimators imported rather than
reimplemented.

### 3.1 Replicated

Coarse discrimination works, fine-grained ranking does not — and the numbers
land on top of F's:

| statistic | `DEV` (n = 5109) | Experiment F on `EVAL` (n = 1278) |
|---|---:|---:|
| bottom-vs-top measured quintile, AUC | 0.878 | 0.897 |
| adjacent quintiles, AUC | 0.622 | 0.623 |
| mean within-quintile Spearman | **+0.116** | **+0.115** |
| global Spearman | +0.529 | +0.551 |

Mean measured activity also rises monotonically across predicted deciles,
0.129 → 0.322.

### 3.2 Not replicated: saturation is weaker than F reported

| contrast | `DEV` | null | z | Experiment F on `EVAL` | F's z |
|---|---:|---:|---:|---:|---:|
| decile 10 − decile 9 | **+0.044** [+0.029, +0.058] | +0.059 | −1.96 | +0.007 [−0.022, +0.036] | −3.47 |
| decile 10 − decile 8 | +0.067 [+0.052, +0.080] | +0.087 | −2.64 | +0.038 | −3.66 |
| decile 9 − decile 8 | +0.023 [+0.009, +0.037] | +0.027 | −0.58 | +0.031 | +0.02 |
| top-30% Spearman | +0.238 [+0.190, +0.283] | +0.292 | −2.21 | +0.150 | −3.48 |

The top decile on `DEV` is **not flat**: it rises by +0.044 with a CI
comfortably excluding zero, where F found +0.007 with a CI containing zero.
Attenuation beyond what range restriction explains is real but modest (z ≈ −2),
not the 3.5-sigma flattening F reported. **Experiment F's saturation claim does
not fully generalize; the coarse-versus-fine claim does, to three decimal
places.** The honest reading is that F's `EVAL` top decile (n = 128) was a
small sample and the flatness was partly noise.

### 3.3 The conditional mean is not linear, and that is what leaves room

Local slope of measured activity per unit score, decile to decile:

```
0.011  0.018  0.047  0.091  0.059  0.096  0.102  0.073  0.084
```

The bottom third is **six times flatter** than the top third (0.025 vs 0.086).
Gao et al.'s regressional-Goodhart identity predicts the conditional mean
should be a *linear* shrinkage of the score — which, under the invariance of
§2, would make calibration a provable no-op. It is not linear, which is the
only reason calibration has anything to do here. Conditional residual variance
also rises with the score, 0.0098 at decile 1 to 0.0150 at decile 10: high
predicted scores are not just optimistic, they are noisier.

---

## 4. Calibration works — on the predictor

Six representations, fit on `DEV` only, scored by 5-fold cross-validation
*within* `DEV` so flexible maps pay for their capacity.

| representation | levels | OOS MSE | R² | paired Δ vs original | verdict |
|---|---:|---:|---:|---|---|
| Original reward | 5109 | 0.011694 | +0.232 | — | reference |
| Linear calibration | 5109 | 0.011694 | +0.232 | `+1.2e-19` | **exact null control** |
| Binary reward | 2 | 0.012418 | +0.185 | +7.2e-4 [+5.0, +9.4]e-4 | worse |
| **Binned calibration** | 10 | **0.011372** | **+0.254** | **−3.2e-4 [−4.7, −1.9]e-4** | **better** |
| Isotonic calibration | 42 | 0.011394 | +0.252 | −3.0e-4 [−4.3, −1.8]e-4 | better |
| LSC (fitted) | 5109 | 0.011724 | +0.230 | +3.0e-5 [−0.7, +1.0]e-4 | indistinguishable |
| LSC (as published) | 5109 | 0.011914 | +0.218 | +2.2e-4 [+1.2, +3.0]e-4 | worse |

The marginal CIs overlap heavily because `Var(measured)` dominates; the paired
bootstrap is the informative test, since every method is scored on the same
5109 rows.

**`original` and `linear` agree to `0.000e+00`** — the invariance identity of
§2, confirmed numerically.

Conditional-mean calibration improves prediction, by a small but unambiguous
margin: R² from 0.232 to 0.254. Coarsening to a binary reward costs real
information (R² 0.185, and bottom-vs-top AUC falls from 0.878 to 0.809) —
Experiment F's "coarse discrimination is what survives" does **not** license
throwing the rest away.

**Pre-registered selection: `binned`.** Fixed before any `EVAL` number existed.

> `lsc_paper` was added *after* the §5 literature review, which revealed that
> Wang et al.'s transform has no scale parameter and a specified reference (the
> 85th percentile of the base distribution's reward). The pre-registered `lsc`
> grid-searches both. `lsc_paper` is therefore excluded from the selection rule
> and reported as an appendix arm.

---

## 5. Calibration backfires — as an estimator

Before training anything, we asked the Calibeating question (arXiv:2604.21260)
on the 322 frozen runs: does a calibrated prediction better *estimate* a
post-trained model's measured mean? Each representation is put on the measured
scale by an affine fit on `DEV`, then integrated against each run's exact
proposal restricted to `EVAL`.

| representation | bias | RMSE | 95% CI (cluster) |
|---|---:|---:|---|
| Original / Linear | +0.0103 | 0.01319 | [0.01209, 0.01412] |
| Binary reward | −0.0077 | 0.01139 | [0.01050, 0.01225] |
| Binned calibration | +0.0154 | **0.01767** | [0.01649, 0.01866] |
| Isotonic calibration | +0.0172 | **0.01928** | [0.01811, 0.02026] |
| LSC (fitted) | +0.0077 | 0.01133 | [0.01025, 0.01222] |
| LSC (as published) | +0.0050 | **0.00971** | [0.00877, 0.01058] |

**The ranking inverts.** The two maps that best estimate the conditional mean
are the two *worst* estimators of a post-trained model's measured mean.
Uncertainty is a cluster bootstrap over the 86 configuration families; the 322
runs are not 322 independent replicates.

### 5.1 Why, exactly

For bins `j` with proposal mass `m_j`, the bias splits exactly (verified to
`1e-12`):

```
estimate − truth  =  Σ_j m_j (c̄_j − v̄_j)      [the map's own error]
                  +  Σ_j m_j (v̄_j − ṽ_j)      [proposal reweighting]
```

For `meanact_eta100`:

| representation | total bias | map error | proposal reweighting |
|---|---:|---:|---:|
| Original / Linear | +0.0051 | −0.0090 | **+0.0141** |
| Binary | −0.0103 | −0.0243 | +0.0141 |
| Binned | +0.0115 | −0.0026 | +0.0141 |
| Isotonic | +0.0131 | **−0.0010** | +0.0141 |
| LSC (fitted) | +0.0034 | −0.0107 | +0.0141 |
| LSC (as published) | +0.0004 | −0.0137 | +0.0141 |

The second term is **+0.0141 for every map**, because it does not depend on the
map at all. Isotonic calibration is by far the most accurate conditional mean
(map error −0.0010 against the raw score's −0.0090) and precisely for that
reason has the *largest* total bias: the raw score's own error happened to
cancel part of the reweighting term. **The apparent superiority of the
uncalibrated reward as an estimator is error cancellation, not accuracy** — and
`lsc_paper`'s near-zero total bias (+0.0004) is the same coincidence, tuned
better. None of it would survive a differently-concentrated proposal.

### 5.2 What the irreducible term is made of

We first guessed this was Experiment F's top-end saturation. It is not.
Per-bin, for `meanact_eta100`:

| bin | mass | bin mean | proposal-weighted | penalty | within-bin ρ |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.053 | 0.1911 | 0.1467 | −0.0444 | +0.227 |
| 7 | 0.089 | 0.2360 | 0.1735 | **−0.0625** | +0.032 |
| 8 | 0.205 | 0.2654 | 0.2433 | −0.0221 | +0.001 |
| 9 | 0.178 | 0.3001 | 0.2602 | −0.0399 | +0.103 |
| 10 | **0.326** | 0.3090 | 0.3169 | **+0.0079** | +0.018 |

In the top bin — which carries a third of the proposal mass — the generator
does slightly *better* than the bin average. The penalty comes from the middle
and upper-middle bins. Within-bin Spearman is near zero everywhere, so the
predictor offers no within-bin signal; what costs the measured mean is the
**generator's own preference inside a score level**, which reflects ESM2's
sequence priors rather than the reward.

This is the general lesson, and it is not specific to proteins:

> A calibration map is a function of the score. The generator's error is
> *orthogonal* to the score — it is which members of a score level get chosen.
> No function of the score can correct it. Calibration fixes the axis you can
> see, and the loss is along the axis you cannot.

It also marks exactly where the Calibeating guarantees stop: they are for
i.i.d. draws from the labeled population, and a post-trained proposal is a
heavily reweighted distribution that selects *within* level sets of the score.

---

## 6. The primary endpoint

The pre-registered selection rule picked **binned calibration** on DEV, before
any evaluation run existed. That is the "Calibrated reward" row.

| Method | Experimental Mean ↑ | n |
|---|---|---|
| Uniform | 0.208 | — |
| Pretrained | 0.229 | 1 |
| Standard reward optimization | 0.248 ± 0.007 | 3 |
| **Calibrated reward** (binned, pre-registered) | **0.248 ± 0.010** | 8 |

Difference: **−0.000** (−0.00014). The hypothesis is not supported.

### Appendix: all reward representations

| Representation | Experimental Mean ↑ | sd | Δ vs standard | Δ vs original | p |
|---|---|---|---|---|---|
| Original reward | 0.249 | 0.010 | +0.001 | — | — |
| Linear calibration *(exact no-op)* | 0.248 | 0.006 | +0.000 | −0.000 | 0.913 |
| Binary reward | 0.243 | 0.008 | −0.006 | −0.006 | 0.199 |
| Binned calibration *(selected)* | 0.248 | 0.010 | −0.000 | −0.001 | 0.889 |
| Isotonic calibration | 0.243 | 0.006 | −0.005 | −0.005 | 0.242 |
| LSC (fitted) | 0.247 | 0.007 | −0.001 | −0.002 | 0.695 |
| LSC (as published) | 0.250 | 0.006 | +0.002 | +0.002 | 0.687 |

All eight arms were trained with eight seeds each on identical hardware; no arm
was extended alone. Every `p` is a two-sided exact permutation test over the
16 runs of the pair.

### The result is a measured null, not an underpowered one

The distinction matters, and one arm settles it. `linear` is a positive affine
rescaling of `original`, and `train.py`'s weights are invariant to exactly
that — so the two arms are **the same training signal**, and the true
difference between them is zero by construction. Their measured differences
across the eight seeds are:

```
+0.0022  -0.0201  +0.0013  -0.0063  -0.0144  +0.0194  +0.0094  +0.0047
```

sd **0.0128**, max **0.0201**, mean total-variation distance between the
proposals **0.353**. This is what "changing nothing" looks like in this
pipeline, measured rather than assumed. **Every between-arm difference in the
table above is smaller than it** — the largest, binary's −0.006, is less than a
third of the no-op's range.

So the answer is not "we need more seeds". The noise floor implies a minimum
detectable difference of **0.018 at 8 runs per arm** and **0.011 at 20**,
against a *total* post-training effect of +0.020. Resolving a 10% method effect
would need on the order of **100 runs per arm**.

### Where the floor comes from — and it is not nondeterminism

Three independent reruns of an identical configuration at an identical seed on
the same A100 are **bit-identical** (max total-variation distance `1.0e-13`).
The pipeline is reproducible. The floor is *chaos*, and its source is exact:

`objectives.py:41` computes `(g - min) / (max - min + 1e-8)`. That epsilon does
not scale with the reward, so compressing the reward's scale changes the
normaliser by a relative `1e-8/range`. The `original` and `linear` tables
satisfy the affine relation to `1.4e-16`, yet the training weights they produce
differ by `4.0e-06` — and 500 steps later the experimental mean differs by up
to `2.0e-02`. **An amplification of ~5000×.** Set the epsilon to zero and the
weights agree to `5.7e-14`; `verify.py` checks both halves.

The same mechanism explains a discrepancy found along the way: the frozen runs
from Experiments D–F were trained on H200s, and re-running them on A100s at the
same seed moves the experimental mean by up to 0.018. Different kernel
reduction order, same amplification.

> This bears on earlier experiments. Three-seed arms differing by less than
> ~0.03 cannot be distinguished in this pipeline, which covers several
> objective comparisons in Experiments D and F. It does **not** affect findings
> that involve no training — the predictor-reliability results, the
> distributional decompositions, or the 322-run aggregate analyses.

### The manipulation did take effect

A null is only informative if the independent variable moved. It did: mean
training weight over the last 100 steps (weights live in [1, 101]) ranges from
**48.3** (original) to **90.6** (binary), with binned at 69.2 and LSC at 74.0.
No run degenerated to a flat weight vector. And the control behaves: `linear`
sits at **48.37** against `original`'s **48.27**, as an exact no-op must.

The arms also move proposal mass the same way — all seven shift mass from the
bottom two measured quintiles into the top three, by near-identical amounts
(Figure D, panel c). Different reward spacings, same learned behaviour.

---

## 7. The five questions, answered

**1. Does accounting for reward-model limitations improve experimental mean
reward?** No — not in this setup, and the result is a measured null rather than
an unresolved one. The pre-registered calibrated arm scored 0.248 against
standard optimization's 0.248 (Δ = −0.000). No representation beat the raw
reward, and every difference was smaller than an analytically exact no-op.

**2. Do the reward model's limitations replicate?** Partly. On 5109 variants
Experiment F never touched, the **coarse-versus-fine** finding reproduces
almost exactly (within-quintile ρ **+0.116** vs F's +0.115; bottom-vs-top AUC
0.878). The **saturation** finding does not: the top decile rises by **+0.044**
(CI [+0.029, +0.058], z = −1.96 against a matched tail-neutral null), where F
reported +0.007 at z = −3.47 on n = 128. Attenuation at the top is real but
modest; F's flatness was largely small-sample noise. F's README now says so.

**3. Does calibration improve the reward model?** Yes, and measurably.
Conditional-mean calibration beats the raw score on out-of-sample MSE by a
paired-bootstrap margin excluding zero (binned −3.2e-4, CI [−4.7, −1.9]e-4;
R² 0.232 → 0.254). Binary coarsening is clearly **worse** (R² 0.185), so "only
coarse comparisons survive" does not license discarding the fine structure.
`original` and `linear` tie to `0.000e+00`, as the affine identity requires.

**4. Does a better reward model make a better estimator of post-training
outcomes?** No — the ranking **inverts**. Over 322 frozen runs the two best
calibration maps are the two *worst* estimators (isotonic RMSE 0.0193, binned
0.0177, raw 0.0132). The exact bias decomposition shows why: a
**+0.0141 proposal-reweighting term identical for every map**, against which
the raw score's own −0.0090 map error partially cancels. The uncalibrated
reward's advantage is **error cancellation, not accuracy** — and it is
therefore not something to rely on.

**5. Why can't calibration fix it?** Because the error is orthogonal to the
score. A calibration map is a function of the score, but the generator's loss
comes from *which members of a score level it selects*. Measured directly: in
the top bin — a third of the proposal mass — the generator does slightly
**better** than the bin average (+0.008); the penalty comes from bins 6–9.
Within-bin Spearman is ≈0 everywhere (top bin +0.018, CI [−0.162, +0.196]), so
the predictor carries no within-bin signal to exploit. No function of the score
can correct an error that is constant on the score's level sets.

### What would have to change

Three things follow, in order of how much they'd buy:

1. **Fix the measurement before the method.** No reward-representation
   experiment is informative here until the endpoint's noise floor drops below
   the effect being sought. Averaging over many more seeds works but is
   expensive; reducing the chaos (longer training to a stabler optimum, or
   averaging the final proposal over steps) would be cheaper.
2. **A signal orthogonal to the score is required** — predictor uncertainty,
   an ensemble disagreement term, or a second model — since by construction no
   recalibration of this score can supply one. The ensemble route is closed
   here: four of its five members trained on the evaluation labels.
3. **Calibration still belongs in the pipeline**, just not as a reward. It
   measurably improves the predictor (question 3) and should be used wherever
   predicted values are read as activities — but on the evidence here it should
   not be expected to improve post-training, and it makes outcome estimates
   worse.

---

## 8. Reproducing and verifying

```bash
./env/bin/python results/calibrated_rewards/verify.py
```

See [`results/calibrated_rewards/README.md`](results/calibrated_rewards/README.md)
for the full pipeline. `provenance.json` records every input with a checksum,
the design decisions, seven limitations and five claims deliberately not made.

**Not committed, by design:** the calibrated reward tables
(`data/predictions_calibrated_*.csv`) are transformed proprietary predictor
output and are gitignored; `g3_build_reward_tables.py` rebuilds them in
seconds. No individual mutation identity, sequence, per-variant predictor
output or checkpoint appears in anything exported here.
