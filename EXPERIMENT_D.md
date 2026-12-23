# Experiment D — Discovery under reward uncertainty (OXDA_RHOTO)

**Question.** Does accounting for uncertainty in the fitness predictor improve
discovery performance measured against *experimental* ground truth?

**Nature of the work.** Retrospective. No model was trained, loaded or
sampled. Every number comes from artifacts that already existed: each run's
complete enumerated distribution over the 6,916 single-mutant candidates, the
fold-0 MultiFit prediction table that was the training reward, the 5-fold
prediction table, and the published OXDA DMS measurements.

**Headline.** The data supports the evaluation, and the evaluation is largely
negative for the methods as they stand. On measurements the reward predictor
never saw, the large predicted improvements from post-training do not
transfer: expected-reward post-training makes experimental Best@10 *worse*
than the pretrained generator, and Best-of-N is indistinguishable from it.
The apparent transfer that shows up on all measured variants is an artifact of
the reward predictor having been fitted on 80% of them. Separately, the
uncertainty signal that an uncertainty-aware objective would need does exist
and is usable — but the uncertainty-aware arm itself has never been run, so
the comparison the experiment was framed around cannot be completed from
existing artifacts.

Deliverables: [`results/uncertainty/`](results/uncertainty/) —
`data_audit.csv`, `main_results.csv`, `calibration.csv`, `figures/`,
`provenance.json`, `scripts/`.

> Predictor scores are not measurements. The measured labels here are
> published ProteinGym DMS values (Vanella et al. 2023); they are used for
> analysis only and never entered training, reward computation, checkpoint
> selection or hyperparameter choice. No biological claim is made anywhere in
> this document.

---

## 1. Data audit — can this evaluation be done at all?

Full results in `results/uncertainty/data_audit.csv` (50 checks: 16 pass,
17 warn, 4 fail, 13 informational). The four facts that shape everything
else:

**1. The reward is a single fold, not the ensemble.** All 145 OXDA runs in
this repo optimise `data/predictions_fold0.csv` — one MultiFit fold-0
checkpoint. `predictions_ensemble.csv` exists but was never used for training.

**2. The reward predictor saw 80% of the measured set.** Fold 0 was fitted on
4,087 train + 1,022 validation measured variants. Only its 1,278 **test**
variants are genuinely held out from the reward the generators optimised.

**3. Coverage is good and the measured set is reachable.** 6,387 of the 6,916
candidates (92.3%) carry a measurement, and every measured variant lies inside
the generator's candidate space.

**4. No measured variant has an out-of-sample ensemble spread.** The five
folds' test sets *exactly* partition the 6,387 measured variants (verified:
zero pairwise overlap, union = 6,387). Each measured variant is therefore held
out by exactly one fold and sits in the training data of the other four. The
across-fold standard deviation — the only uncertainty handle in these
artifacts — is never a fully out-of-sample disagreement on any variant we can
score against measurement.

### How large is the contamination?

| quantity | Spearman vs measured activity |
|---|---|
| fold-0 predictor on its own **train** split (n=4,087) | **0.865** |
| fold-0 predictor on its own **val** split (n=1,022) | 0.521 |
| fold-0 predictor on its own **test** split (n=1,278) | **0.551** |
| 5-fold ensemble on all measured variants | **0.800** |
| cross-validated held-out (each variant scored by the fold that held it out) | **0.533** |

Two things follow. The reward is far more accurate on variants it was fitted
on (gap 0.314), so any evaluation on those variants flatters it. And the
ensemble's apparent accuracy of 0.800 is inflated by **+0.267** over its
honest value of 0.533 — the ensemble must not be used as ground truth, which
is why every experimental number below comes from the DMS measurements and
never from a predictor.

### Evaluation populations

| population | n | role |
|---|---|---|
| `fold0_test` | 1,278 | **primary** — the only population unbiased for the reward |
| `all_measured` | 6,387 | contrast only — the reward saw 5,109 of them |
| `full_space` | 6,916 | predicted metrics exact; experimental only *bounded* |

Experimental metrics are conditional on a draw landing in the evaluation
population: the learned distribution is restricted to it and renormalised.
That conditioning matters and is reported with every row — the held-out split
carries only **18.5%–20.8%** of each method's learned probability mass.

### Label hygiene

Verified mechanically (`verify_d.py`): no experimental label is read by
`train.py`, `objectives.py`, `rewards.py`, `generator.py` or `metrics.py`, and
no run config references one. One honest qualification: η and the learning
rate were tuned on *predictor* metrics. That is not label leakage, but it is a
surrogate-selection bias, and it is shared by every arm in the table.

---

## 2. Main results

Primary population: fold-0 test split, n = 1,278, identical for every method.
Normalised units; min-max bounds fixed once over all measured variants.
Uncertainty is the across-seed standard deviation (n = 3).

| Method | Predicted Best@10 | Experimental Best@10 | coverage | n |
|---|---|---|---|---|
| *Uniform draw (reference)* | 0.6754 | 0.4321 | 0.185 | 1278 |
| Pretrained | 0.7215 | 0.4365 | 0.185 | 1278 |
| Expected reward | 0.7334 ± 0.0094 | **0.4179 ± 0.0058** | 0.208 | 1278 |
| Standard Best-of-N | 0.7524 ± 0.0052 | 0.4378 ± 0.0228 | 0.196 | 1278 |
| Bayesian Best-of-N | — | — | — | — |

The Bayesian Best-of-N row is blank because **no such run exists**: there is
no uncertainty-aware objective in `objectives.py` and no run was ever trained
with one. This is a missing arm, not a missing number — see §5.

**Predicted improvement spans +0.077 from uniform to Best-of-N. Experimental
improvement spans +0.006, which is a quarter of Best-of-N's own seed spread.**
Expected-reward post-training is 0.019 *below* the pretrained generator and
below a uniform draw.

The same table on all 6,387 measured variants tells the opposite story, and
that contrast is the point:

| Method | Predicted Best@10 | Experimental Best@10 |
|---|---|---|
| Pretrained | 0.7193 | 0.4312 |
| Expected reward | 0.7564 ± 0.0013 | 0.4551 ± 0.0155 |
| Standard Best-of-N | 0.7747 ± 0.0024 | 0.4601 ± 0.0095 |

Here both methods appear to improve experimental Best@10 by +0.024 and +0.029.
That improvement lives entirely on the 5,109 variants the reward predictor was
fitted on. See `figures/figure_D1_transfer.pdf`.

### It gets worse with budget

Experimental Best@N on the held-out split:

| N | Uniform | Pretrained | Expected reward | Best-of-N |
|---|---|---|---|---|
| 1 (= the mean) | 0.2080 | 0.2286 | **0.2482** | 0.2366 |
| 10 | 0.4321 | 0.4365 | 0.4179 | 0.4378 |
| 100 | 0.6319 | **0.6233** | 0.5895 | 0.6187 |
| 1000 | 0.7482 | **0.7527** | 0.7014 | 0.6894 |

The experimental **mean** does improve (+0.020 and +0.008 over pretrained).
What fails is the tail: by N = 100 both post-trained methods are below
pretrained, and by N = 1,000 both are below a uniform draw. Post-training
raises average measured activity while *reducing* access to the genuinely best
held-out variants. This is the precise inverse of the distributional result
measured against the predictor, where Best-of-N buys tail at the cost of the
mean (see `results/distribution_analysis/findings.md`).

### Unconditional, with the unmeasured candidates bounded

529 candidates have never been measured, so the unconditional answer can only
be bracketed (assuming unmeasured variants lie within the observed measured
range):

| Method | Experimental Best@10, lower | upper |
|---|---|---|
| Pretrained | 0.4275 | 0.6315 |
| Expected reward | 0.4524 | 0.6208 |
| Best-of-N | 0.4575 | 0.6184 |

The intervals overlap heavily and the bounds move in *opposite* directions,
so the unconditional question is not answerable with this measurement
coverage. The lower bounds are dominated by the in-sample variants and inherit
their bias.

---

## 3. Is this surrogate overoptimization?

Yes, on the primary population, by three independent signs.

1. **Predicted gain does not transfer.** +0.031 predicted for Best-of-N,
   +0.001 experimental (seed sd 0.023). For expected reward, +0.012 predicted
   and −0.019 experimental — the sign flips.

2. **Post-training moves mass to where the predictor is less reliable.** The
   probability-weighted Spearman between prediction and measurement over what
   each method actually proposes: pretrained 0.579 → expected reward 0.505,
   Best-of-N 0.534. Optimising the surrogate degrades the surrogate's own
   trustworthiness on the output distribution.

3. **The damage grows with screening budget** (table above): the harder you
   push into the predicted tail, the worse the measured result.

Independently, ranking the held-out candidates by predicted activity alone and
taking the top 10 gives a mean measured activity of −0.037 — *worse* than
taking the top 25 (−0.000). The predictor's extreme top is where it is least
reliable, which is exactly the region a Best-of-N objective concentrates on.

---

## 4. Does predictor disagreement correlate with error?

Yes, clearly, and it is the most positive result here.
(`figures/figure_D3_calibration.pdf`, `calibration.csv`.)

On the fold-0 held-out split (n = 1,278), Spearman between across-fold spread
and |standardised error| is **+0.409** (p = 1e-52) for activity and **+0.510**
(p = 1e-85) for expression. On the larger cross-validated held-out vector
(n = 6,387) it is +0.465 and +0.557.

Across deciles of spread, predictor accuracy collapses monotonically:

| spread decile | mean spread | mean \|z error\| | Spearman(pred, measured) |
|---|---|---|---|
| 1 (most confident) | 0.135 | 0.485 | **+0.761** |
| 5 | 0.358 | 0.642 | +0.674 |
| 8 | 0.573 | 0.884 | +0.420 |
| 10 (least confident) | 1.042 | 1.507 | **−0.215** |

In the top decile of disagreement the predictor is *anti*-correlated with
measurement. Restricting to the most-confident 10% lifts Spearman from 0.551
to **0.761**.

**Caveat, and it is not small:** this spread is computed from four in-sample
folds and one out-of-sample fold. It is a usable signal, but it is not a
clean epistemic uncertainty, and its apparent quality is probably optimistic.

---

## 5. Would acting on uncertainty have helped?

The intended arm does not exist, so this cannot be answered by comparing
trained generators. The cheapest legitimate substitute, which needs no
training, is a retrospective selection test: rank the held-out candidates by
`predicted − κ · spread` and look at the measured activity of the top-k.
(`figures/figure_D4_lcb_selection.pdf`.)

Change in mean measured activity at κ = 2 versus ranking by the score alone:

| penalty | top 10 | top 25 | top 50 | top 100 | top 250 |
|---|---|---|---|---|---|
| across-fold spread | +0.0535 | +0.0132 | +0.0115 | +0.0255 | +0.0065 |
| spread, score-explainable part removed | +0.0535 | +0.0149 | +0.0135 | +0.0252 | +0.0077 |
| only the score-explainable part | 0 | 0 | 0 | 0 | 0 |
| **shuffled spread (control)** | +0.0299 ± 0.0195 | −0.0085 ± 0.0112 | −0.0091 ± 0.0085 | +0.0034 ± 0.0050 | −0.0054 ± 0.0030 |

Penalising disagreement improves retrospective selection at every budget, and
the two controls show the gain is real rather than an artifact:

- **Not shrinkage.** Spread is *negatively* correlated with the prediction
  (ρ = −0.36), so subtracting it pushes high-scoring candidates further up,
  not toward the mean. The component of spread that a fit on the score
  explains leaves the ranking completely unchanged (a monotone function of the
  score cannot reorder it), and the *residual* spread reproduces the entire
  gain.
- **Not arbitrary perturbation.** Shuffling the spread across candidates
  destroys the effect: at top 25–250 the control is flat or negative while the
  real spread is positive, a separation of 2–4 control standard deviations.

**One honest exception: at top 10 the control overlaps.** The shuffled
penalty gains +0.0299 ± 0.0195 against the real +0.0535, roughly 1.2 sd — at
the smallest budget, where variance is largest, this test cannot distinguish
uncertainty information from a lucky perturbation. The evidence is solid at
top 25 and above.

---

## 6. What is supported, what is not, what is missing

**Supported.**
- An independent retrospective evaluation is possible, but only on the 1,278
  fold-0 test variants, which carry ~20% of each method's learned mass.
- Predicted improvement from post-training does not transfer to held-out
  measurements. Expected reward degrades experimental Best@10 (−0.019 ± 0.006,
  consistent across all three seeds); Best-of-N is flat (+0.001 ± 0.023).
- The apparent experimental gain on all measured variants (+0.024, +0.029) is
  explained by predictor contamination.
- Surrogate overoptimization is observable, and it worsens with budget.
- Predictor disagreement is a genuine, usable error signal (ρ = +0.41 to
  +0.56), and penalising it improves retrospective selection for reasons that
  survive both controls.

**Contradicted.**
- That post-training improves discovery on experimental ground truth, at the
  screening budgets of interest, for this target. It does not, on the only
  unbiased population available.
- That the 5-fold ensemble is an independent evaluator. It is not: +0.267
  Spearman of inflation.

**Not established.**
- Whether an uncertainty-aware objective improves discovery. The arm has never
  been run. §5 shows the ingredient exists; it is not a result about a trained
  generator.
- Anything unconditional. The bounds are too wide to order the methods.
- Anything beyond OXDA_RHOTO. Scope was deliberately one target.

**Seed dependence.** Best-of-N's experimental Best@10 across seeds is 0.4332,
0.4625, 0.4177 — its positive mean rests on one seed, and the arm should be
read as null. Expected reward's degradation is consistent (0.4202, 0.4112,
0.4221; all three below pretrained's 0.4365) and is the more trustworthy of
the two findings.

**Alternative explanations considered.** (i) *Conditioning artifact* — the
held-out split carries only ~20% of the mass, so the conditional distribution
could be unrepresentative. This is why coverage is reported on every row and
why the contaminated population is shown side by side; the reversal between
them is not explicable by conditioning alone, since both are conditional.
(ii) *The held-out split is simply harder* — it is not: a uniform draw
achieves almost the same experimental Best@10 on both populations (0.4321 vs
0.4220). (iii) *LCB gain as shrinkage or as noise* — both tested and rejected
in §5. (iv) *Small n* — 1,278 variants is the binding limitation on the
Best-of-N arm specifically, where the seed spread exceeds the effect.

---

## 7. What would settle it

1. **Train the uncertainty-aware arm.** An objective such as
   `g = activity − κ·spread`, or a posterior-aware Best-of-N, at the same 500
   steps and the same three seeds. §5 gives a prior that κ ≈ 1–2 is the right
   range. This is the one missing piece of the intended comparison.
2. **Re-run the comparison with a reward predictor that never saw the
   evaluation variants.** Training generators on each fold in turn would make
   the full measured set a legitimate evaluation population and raise n from
   1,278 to 6,387.
3. **Retrain the predictor folds with disjoint training data** if ensemble
   spread is to be used as a principled uncertainty. As built, the five folds
   share 4/5 of their data.

---

## Reproduce

```bash
./env/bin/python results/uncertainty/scripts/audit.py
./env/bin/python results/uncertainty/scripts/evaluate_d.py
./env/bin/python results/uncertainty/scripts/calibration.py
./env/bin/python results/uncertainty/scripts/figures_d.py
./env/bin/python results/uncertainty/scripts/verify_d.py      # 23/23 pass
./env/bin/python results/uncertainty/scripts/provenance_d.py
```

`figures_d.py` reads only the exported CSVs, so every panel rebuilds from what
is committed, without a checkpoint or a per-candidate prediction file.
`verify_d.py` checks the estimator against `metrics.exact_expected_max` and
against Monte Carlo, rebuilds the evaluation populations from the split files,
re-derives a headline cell from scratch, confirms the LCB controls behave as
controls, and asserts that no export carries a per-variant identity or score.
