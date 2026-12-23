# Ablations: how and why the post-training procedure works

Companion to `REPORT.md`, which covers the original four-objective study.
This report is organised around the scientific questions, not the run list.

**Status: all six experiments have landed.** Sections are marked **verified**
(measured, with the command that produced the number) or **pending**; three
findings are marked as **retractions or negative results**, in sections 1, 2
and 6. Hypotheses are labelled as such and kept separate from
measurements throughout. Every number below is in *predictor* units; see
`REPORT.md` §5 for why a predictor gain is not a biological gain.

**Hypervolume convention.** Every `E[HV@10]` below is the **exact** value, by
2-D enumeration over all 6,916 mutants, except in the one table that includes
the eta = 1 arms (section 4.4 of `REPORT.md`), which predate the exact column
and are therefore Monte Carlo throughout; that table says so. The two differ
systematically -- MC runs about 0.0005-0.0007 high on these distributions, well
inside the 0.0029 seed sigma but enough to matter if mixed within a table. The
machine-readable exports in `results/paper/` carry both columns side by side.

Unless stated otherwise all runs share: `facebook/esm2_t12_35M_UR50D`, fold-0
reward table, uniform position sampling, batch size 256, lr 1e-5, AdamW, no
schedule, no clipping, bf16 rollouts, fp32/fp64 evaluation by exact
enumeration over all 6,916 single mutants.

---

## 0. Phase 2: how far can the two objectives be pushed?

### Research question

The ICML draft reports E[best-of-10] = 1.438 and E[HV@10] = 0.49214, both at
eta = 3. How much of that is the objective and how much is under-tuning?

### Setup

Screening runs of 500 steps, selected on the objective being optimised --
exact E[best-of-10] for best-of-N, E[HV@10] for hypervolume -- never on mean
reward. eta first, then learning rate, then duration, then batch/M.

### Main result -- **verified, three seeds**

The headline numbers are the **three-seed means**, not the screening values
that selection was run on:

| | previous best | Phase 2 (3 seeds) | config | gain |
|---|---:|---:|---|---:|
| E[best-of-10] | 1.438 | **1.5588 ± 0.0197** | eta=100, lr 1e-5, 500 steps | **+8.4%** |
| E[HV@10] | 0.49214 | **0.50955 ± 0.00289** | eta=60, lr 1e-5, 500 steps | **+3.7%** |

Individual seeds (42 / 43 / 44), identical checkpoint protocol:

| config | seed 42 | seed 43 | seed 44 | mean ± std | base ESM2 |
|---|---:|---:|---:|---:|---:|
| `bon_eta100`, E[best-of-10] | 1.57898 | 1.53954 | 1.55784 | **1.5588 ± 0.0197** | 1.00491 |
| `hv_eta60`, E[HV@10] | 0.51284 | 0.50744 | 0.50835 | **0.50955 ± 0.00289** | 0.45338 |

Over the base generator that is +55.1% on expected best-of-10 and +12.5% on
expected hypervolume.

**The screening values were optimistic, and by more than the seed spread
suggests.** Selection quoted 1.592 and 0.5131; the three-seed means are 1.559
and 0.5102. Re-running the *same config at the same seed* gave 1.59222 and
1.57898 -- a 0.013 gap with identical config, seed, torch build and GPU model,
because `train.py` set only `torch.manual_seed` and CUDA reductions are
non-deterministic by default. So two thirds of the apparent "seed variance" is
run-to-run non-determinism. The std above is still the right error bar -- it
is what a reader re-running this would see -- but it should not be called seed
variance, and a single screening run should not be quoted as a result. An
opt-in `deterministic: true` flag now exists (§7); it is off by default so
that existing results stay comparable.

eta sweep at step 500, single seed (`scripts/sweep_table.py`). Read these as
*screening* values with roughly ±0.02 (best-of-10) and ±0.003 (hypervolume) of
run-to-run noise, which is the same size as several of the gaps between
adjacent eta -- the broad plateau above eta ≈ 20 is well supported, the exact
argmax within it is not:

| eta | 3 | 5 | 10 | 20 | 40 | 60 | 100 |
|---|---|---|---|---|---|---|---|
| E[best-of-10] | 1.401 | 1.487 | 1.495 | 1.562 | 1.554 | 1.566 | **1.592** |
| E[HV@10] | 0.4867 | 0.4934 | 0.5045 | 0.5097 | 0.5096 | **0.5131** | 0.5102 |

Learning rate at eta = 20, step 500:

| lr | 3e-6 | **1e-5** | 3e-5 |
|---|---|---|---|
| E[best-of-10] | 1.490 | **1.562** | 1.527 |
| E[HV@10] | 0.5009 | **0.5097** | 0.5072 |

Training duration, by resuming the step-500 checkpoints to 2,000 steps:

| step | 200 | 500 | 800 | 1200 | 1600 | 2000 |
|---|---|---|---|---|---|---|
| E[best-of-10], eta=20 | 1.520 | 1.562 | 1.575 | 1.577 | 1.587 | **1.587** |
| E[best-of-10], eta=60 | 1.524 | 1.566 | 1.573 | 1.572 | 1.575 | **1.583** |

### Interpretation

Three observations, stated at the strength the evidence supports.

1. **The eta = 3 numbers in the draft were substantially under-tuned.** Most
   of the gain is already reached by eta = 20; going to 60-100 adds little and
   the ordering between 20, 40, 60 and 100 is within what one seed can
   resolve. The honest summary is a **broad plateau above eta ~ 20**, not a
   peak at 100.
2. **lr 1e-5 is correct for both.** It was not tuned to these objectives
   originally, so this is a coincidence rather than a prior result.
3. **Training is essentially converged by step 500.** Quadrupling the budget
   to 2,000 steps buys ~1.7% on best-of-N. Note the consequence for the
   headline: eta = 100 at **500** steps (1.592) is at least as good as eta = 20
   at **2,000** steps (1.587), which is further evidence that everything above
   eta ~ 20 is one plateau rather than an ordering.

### Why eta behaves this way -- see §6

Experiment 6 shows eta is not a learning rate but a signal-to-noise knob, and
that it should therefore be expected to saturate. That prediction matches the
plateau measured here.

### Limitations

Single seed per cell, 500 steps. The plateau is wide enough that seed noise
could reorder its interior; the claim that survives is the *shape* (steep
below 20, flat above), not the argmax. Three-seed confirmation of the selected
configuration is pending.

---

## 1. Experiment 1: post-training for a specified screening budget

### Research question

Can the downstream screening budget be specified at training time, and does
doing so control the statistical properties of the learned distribution?

### Setup

Best-of-N training with `N_train` in {1, 5, 10, 20, 50}, everything else held
at the Phase 2 configuration (eta = 20, lr 1e-5, M = 32, B = 256, 500 steps,
seed 42). `N_train = 1` reduces *exactly* to mean-reward maximisation --
`best_of_n_reward` returns `mean_reward` at N = 1 -- so it is the conventional
expected-reward baseline rather than an approximation of one. Evaluation is by
exact enumeration at `N_eval` in {1, 2, 5, 10, 20, 50, 100}.

### Main result -- **verified** (all five arms, matched 500 steps)

Cross-budget matrix: improvement in exact expected best-of-`N_eval` over the
pretrained model. Every arm read at step 500 from `metrics.csv`.

| N_train \ N_eval | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| **1** (= mean reward) | **+0.690** | +0.538 | +0.413 | +0.364 | +0.342 | +0.352 | +0.399 |
| **5** | +0.607 | **+0.629** | **+0.589** | **+0.539** | +0.506 | +0.509 | +0.541 |
| **10** | +0.291 | +0.414 | +0.519 | +0.533 | **+0.520** | **+0.518** | **+0.542** |
| **20** | +0.182 | +0.263 | +0.396 | +0.471 | +0.501 | +0.516 | +0.542 |
| **50** | +0.064 | +0.138 | +0.291 | +0.401 | +0.472 | +0.513 | +0.542 |
| *(replicate of N_train=10)* | *+0.310* | *+0.417* | *+0.534* | *+0.557* | *+0.548* | *+0.544* | *+0.560* |

base E[best-of-N]: -0.976, -0.197, +0.565, +1.005, +1.392, +1.891, +2.292

Supporting statistics at step 500:

| N_train | E[best-of-10] | mean activity | joint entropy | frac. g = 0 |
|---|---:|---:|---:|---:|
| 1 (= mean reward) | 1.369 | **-0.286** | 6.289 | **0.000** |
| 5 | **1.544** | -0.369 | 6.300 | 0.363 |
| 10 | 1.538 | -0.685 | 6.505 | 0.637 |
| 20 | 1.476 | -0.794 | 6.621 | 0.813 |
| 50 | 1.406 | -0.912 | 6.715 | 0.930 |

### The noise floor, measured directly -- **this bounds everything below**

The last row of the matrix is **the same configuration as `N_train=10`, run
twice**: identical config apart from `num_steps` (both read at step 500),
identical seed, same GPU model, same software versions. The only difference is
CUDA non-determinism (see README, "the seed is not enough"). The two replicates
differ by:

| N_eval | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| replicate gap | 0.019 | 0.003 | 0.015 | **0.024** | **0.028** | **0.026** | 0.018 |

This is a **same-configuration** noise estimate, which is stricter and more
relevant than the across-seed standard deviation of 0.0197 reported in
section 0. It is also **as large as most of the column-winner margins in the
right half of the matrix**, and that governs which claims below are safe.

### Interpretation -- what survives the noise floor

**The budget is controllable, and the control is monotone** -- *safe*. Reading
down the first column, specifying a larger training budget costs progressively
more at `N_eval=1`: +0.690 / +0.607 / +0.291 / +0.182 / +0.064. That span is
roughly **30x** the 0.019 replicate gap at `N_eval=1`. Reading across rows, the
maximum moves rightward as `N_train` grows. This is a clean trade of mean for
tail, selected by one integer, and it is far too large to be noise.

A **double dissociation** anchors it -- *safe*. `N_train=1` gives the best mean
activity (-0.286) and the worst tail (+0.364 at `N_eval=10`); `N_train=10`
gives a much worse mean (-0.685) and a far better tail (+0.533). Both gaps are
an order of magnitude above the replicate gap. All five arms share one
configuration, so this is not a tuning artefact.

### Unexpected finding -- the diagonal does **not** win, and the correction

The brief asked not to assume each model is best at its own budget. It is not,
and the departure is large enough to be real: `N_train=20` and `N_train=50` win
**no column at all**, including their own, losing at `N_eval=20` by 0.019-0.048
and at `N_eval=50` by 0.002-0.005. The `N_train=50` deficit at its own budget
is marginal; the `N_train=20` one at `N_eval=20` is about 0.7 replicate gaps,
so even this should be read as "the high-budget arms do not win their own
columns" rather than as a precise ranking.

**Correction.** An earlier version of this section reported `N_train=10` as the
winner of columns 10, 20, 50 and 100, using the 2,000-step `bon_eta20` run
(read at step 500) as the `N_train=10` arm. Re-reading the matrix from the
dedicated 500-step `bon_N10_eta20` arm **flips the `N_eval=10` column to
`N_train=5`** (+0.539 vs +0.533) and compresses `N_eval=100` into a four-way
tie (+0.541 / +0.542 / +0.542 / +0.542). The two runs are the same
configuration, so neither reading is more correct than the other -- which is
the point. **The identity of the column winner for `N_eval >= 10` is not
determined by these data.** It was never a safe claim and is now retracted.
What replaces it:

* `N_train` in {5, 10} beats `N_train` in {1, 20, 50} for every `N_eval >= 5`,
  by margins of 0.03-0.23 -- above the floor, and this holds under both
  replicates.
* Within {5, 10} the two are **indistinguishable** across the whole right-hand
  side; their largest separation (0.019 at `N_eval=50`) is below the floor.
* `N_train=1` is the unique and decisive winner at `N_eval=1`.

So the practical statement is: **the training budget selects an operating
region of the mean-versus-tail trade-off, coarsely and reliably, but the data
do not resolve the budget to better than a factor of ~2.**

**Hypothesis (not tested).** The high-`N_train` arms may be under-trained
rather than mis-aimed. The fraction of each batch with `g = 0` rises
0.00 / 0.36 / 0.64 / 0.81 / 0.93 across `N_train`, so at `N_train=50` only 7%
of the batch carries signal. Directly testable by running `N_train=50` to
2,000 steps; not run. A competing explanation that cannot be excluded: beyond
some point a higher bar selects the same few extreme mutations regardless of
`N_train`, in which case the arms converge rather than cross -- the four-way
tie at `N_eval=100` is consistent with exactly that, and is the reading I now
think more likely.

### Limitations

Single seed per arm, one replicate for one arm only, 500 steps, eta fixed at 20
for all five. Since larger `N_train` makes the reward sparser, a fair
comparison might give each arm its own eta; that was not done, so the
"eta held constant" comparison is the one reported and the "each arm tuned"
comparison is unknown. The replicate gap is measured on a single pair of runs
at one configuration, so it is an order-of-magnitude estimate of the floor,
not a calibrated standard error; a proper floor needs replicates per arm.

## 2. Experiment 2: on-policy versus fixed marginal rewards

### Research question

Why are on-policy, distribution-dependent rewards useful? The hypothesis is
that an on-policy marginal reward is *self-limiting*: once the generator
covers a region of the trade-off, further candidates from that region stop
being worth much, and the reward redirects the generator toward complementary
candidates. A fixed reference distribution cannot do this.

### The mechanism, isolated from training -- **verified**

The training arms are still running, but the mechanism itself can be measured
without them, and more cleanly. `scripts/reward_feedback.py` takes the base
generator's exact categorical law and *synthetically* concentrates it toward
the high-reward region,

$$p_t(x) \propto p_0(x)\,e^{t\,s(x)}, \qquad s = \tfrac12(\hat r_{\mathrm{act}} + \hat r_{\mathrm{exp}}),$$

then recomputes each candidate's **exact population** marginal hypervolume
contribution at every $t$. Nothing is trained. Every change in a candidate's
reward is therefore caused purely by what the *rest* of the distribution is
doing -- there is no optimisation, no finite-sample noise and no checkpoint
selection to confound it.

Marginal reward relative to the base generator, as probability mass on the top
2% of the landscape rises:

| mass on top 2% | 0.051 | 0.062 | 0.075 | **0.109** | 0.236 | 0.807 |
|---|---:|---:|---:|---:|---:|---:|
| E364L (high act + high exp) | 1.000 | 0.953 | 0.900 | **0.766** | 0.342 | 0.031 |
| V175D (high act, low exp) | 1.000 | 0.941 | 0.878 | **0.728** | 0.294 | 0.000 |
| G198D (low act, high exp) | 1.000 | 0.932 | 0.860 | **0.695** | 0.258 | 0.000 |
| V293I (mid-range, balanced) | 1.000 | 0.623 | 0.375 | **0.121** | 0.006 | 0.000 |
| **population mean** | 1.000 | 1.101 | 1.254 | **1.776** | 2.981 | 0.006 |

Figure: `results/figures/exp2_reward_feedback.pdf`.

**Finding 1: the reward is self-limiting per candidate but not in aggregate.**
Every individual candidate's marginal reward falls monotonically as the
distribution concentrates, while the population mean *rises* (1.00 → 2.98).
These are not in tension: mass is moving into the high-reward region, so the
average candidate is worth more even though each specific candidate is worth
less. This is the behaviour the brief asked to test, and it is confirmed.

**Finding 2: the decay rates differ sharply, and that is the useful part.**
The mid-range candidate -- whose trade-off the generator covers first -- falls
to 12% of its initial value, while the extreme non-dominated candidate holds
77%. So the reward does not merely shrink; it **re-ranks**. E364L's share of
the four candidates' total reward rises from 0.71 to 1.00 as concentration
increases. A distribution-dependent reward keeps paying for candidates that
extend the front and stops paying for candidates that duplicate it.

**Finding 3: the effect is in the operating regime, not an artefact of the
extreme tilt.** The trained runs reach mass 0.106-0.155 on the top 2%
(`full_base_esm2` 0.051, `hv_eta60` 0.146, `bon_eta100` 0.154; the eta = 0
null moves the wrong way, to 0.025). That band is shaded on the figure. Within
it the relative re-ranking between the mid-range and the extreme candidate is
already about 6x, so this is a force actually acting during training. The
final column (mass 0.81) is far beyond anything training reaches and is shown
only to indicate where the whole objective saturates.

### Corroboration from a real trajectory -- **verified**

`scripts/track_marginal_rewards.py` recomputes the same exact quantities along
an actual run (no GPU; ~2 min per checkpoint on CPU). Run on all five
snapshots of the completed `hv_ref_onpolicy` arm, relative to the base
generator:

| region | step 100 | 200 | 300 | 400 | **500** | synthetic tilt predicts |
|---|---:|---:|---:|---:|---:|---:|
| high act + high exp | 0.810 | 0.779 | 0.770 | 0.767 | **0.765** | 0.766 |
| high act, low exp | 0.763 | 0.731 | 0.722 | 0.718 | **0.715** | 0.728 |
| low act, high exp | 0.679 | 0.602 | 0.579 | 0.575 | **0.572** | 0.695 |
| mid-range, balanced | 0.277 | 0.207 | 0.171 | 0.177 | **0.164** | 0.121 |
| population mean | 1.096 | 1.085 | 1.071 | 1.064 | **1.056** | 1.776 |

Figure: `results/figures/exp2_tracked_rewards.pdf`.

The per-candidate agreement with the synthetic tilt is close -- 0.765 vs 0.766
and 0.715 vs 0.728 for the two high-activity candidates -- and the **ordering
is reproduced exactly**: the mid-range candidate decays by far the fastest,
the extreme non-dominated one slowest. The synthetic calculation never saw
this run, so the decay is a generic property of the reward landscape under
concentration, not something the optimiser introduces.

Meanwhile the top high-activity/high-expression candidate's own probability
rose **9.4x** (2.90e-4 → 2.74e-3) while its exact marginal contribution fell
23.5%. That is the self-limiting feedback operating with the real optimiser in
the loop.

Two honest caveats on this table:

- The population mean rises only 1.056x against the synthetic 1.776x at
  matched top-2% mass. The real run does not move as far through the
  landscape as the tilt at that nominal concentration, so the synthetic
  calculation predicts *per-candidate ratios* well and the aggregate less well.
- The fifth tracked region ("low on both") is excluded from the comparison
  above. Its marginal rewards are ~1e-16, so its relative trajectory is
  numerically meaningless and its apparent non-monotonicity in the figure
  should not be read as a finding.

### Does the feedback improve the objective? -- **no. Verified at three seeds; this is a negative result**

The mechanism being real does not mean it helps, and it does not. Four arms at
eta = 60 on the hypervolume objective, identical but for the reference
distribution, all pinned at step 500 (seed 42):

| arm | E[HV@10] | mean act | mean exp |
|---|---:|---:|---:|
| base ESM2 | 0.45338 | -0.9759 | -0.7793 |
| on-policy (ours) | 0.51254 | -0.5390 | -0.2919 |
| periodic, every 100 | 0.51053 | -0.5415 | -0.2765 |
| periodic, every 25 | 0.50843 | -0.4775 | -0.3084 |
| fixed (drawn once) | 0.50774 | -0.4253 | -0.2006 |

At one seed this looked like a clean monotone ordering in how closely the
reference tracks the generator. **It was noise.** Repeating the decisive
contrast at three seeds:

| | seed 42 | seed 43 | seed 44 | mean ± std |
|---|---:|---:|---:|---:|
| on-policy | 0.51254 | 0.50744 | 0.50835 | 0.50945 ± 0.00272 |
| fixed | 0.50774 | 0.50799 | 0.51218 | 0.50930 ± 0.00249 |
| **paired difference** | **+0.00480** | **-0.00055** | **-0.00382** | **+0.00014 ± 0.00435** |

On-policy wins in **1 of 3 seeds**, and the mean paired difference is
0.00014 against a paired std of 0.00435 (t = 0.06, p = 0.96). **There is no
measurable hypervolume advantage to the on-policy reference at this budget.**
The seed-42 gap of 0.0049 that the single-seed table showed is entirely
within run-to-run variation.

### But the mechanism does leave a consistent distributional signature -- **verified**

The same three seeds, every tracked quantity (paired, n = 3; the t-tests have
df = 2 and are weak, so the sign consistency is the stronger statement):

| quantity | on-policy | fixed | paired difference | on-policy higher in | p |
|---|---:|---:|---:|---:|---:|
| E[HV@10] | 0.5094 ± 0.0027 | 0.5093 ± 0.0025 | **+0.0001 ± 0.0044** | 1/3 | 0.96 |
| mean activity | -0.5191 ± 0.0288 | -0.4283 ± 0.0059 | **-0.0908 ± 0.0347** | **0/3** | 0.045 |
| mean expression | -0.2893 ± 0.0084 | -0.2039 ± 0.0107 | **-0.0854 ± 0.0191** | **0/3** | 0.016 |
| joint entropy | 6.4043 ± 0.0171 | 6.2798 ± 0.0387 | **+0.1245 ± 0.0538** | **3/3** | 0.057 |

Unanimous in sign on all three secondary quantities, and in exactly the
direction the feedback predicts: the on-policy reward stops paying for
candidates whose trade-off is already covered, so the generator spreads out
(**+0.12 nats**) instead of piling onto one high-reward region, which costs
it marginal means (**-0.09 activity, -0.09 expression**).

So the feedback **does** change the learned distribution, measurably and
reproducibly. It simply does not convert that change into hypervolume here.

### Interpretation, and what this does not say

Taking §2 as a whole: the self-limiting feedback is real (established exactly,
without training, and confirmed along a real trajectory to within 0.013 on the
two high-activity candidates), and it demonstrably reshapes the learned
distribution. The claim it does **not** support is the one that would have
been most useful to the paper -- that on-policy marginal rewards produce a
better Pareto front than a fixed reference.

Honest limits on the negative result:

- It is a null at **one budget** (500 steps), **one eta** (60), **one
  objective** (hypervolume) and **n = 3**. With a paired std of 0.0044,
  three seeds can only exclude effects larger than roughly 0.007 -- about 12%
  of the total gain over the base generator. A smaller real effect would not
  have been detected.
- The fixed arm's reference pool is drawn from the *pretrained* generator,
  which on this landscape is already a reasonable reference. A worse or
  adversarially chosen fixed reference might well separate the two.
- Entropy differing while hypervolume does not means the two arms reach
  *different distributions of equal front quality*. That may matter for
  downstream use even though the metric does not see it, and it is not
  captured by either objective.

## 3. Experiment 3: reward strength and optimisation dynamics

### Research question

Why do best-of-N and hypervolume benefit from much larger eta than the direct
objectives?

### The two identities this experiment is built on -- **verified**

For exact on-policy categorical sampling, at the current parameters
(verified numerically on an enumerated 7-way categorical, agreement 3.2e-8 and
1.5e-8):

```
E_{x~p}[ grad CE(x) ]      = 0
E_{x~p}[ g(x) grad CE(x) ] = Cov( g(x), grad CE(x) )
```

The first says the uniform `1` in `1 + eta*g` has **zero population gradient**:
it is not a harmful direction, and eta = 0 drift must come from finite-sample
noise plus the optimizer. The second says the **mean of g is irrelevant** and
only its *variation* carries signal. Together they rule out reading
`weight_mean` as signal strength.

### Measured shape of the normalised marginal reward -- **verified**

`scripts/reward_shape.py` draws batches from each run's exported exact
categorical law and pushes them through the real `marginal_reward` estimator.
No GPU and no forward pass are involved. 48 batches of 256, seed 777:

| run | objective | eta | std(gn) | mean(gn) | frac. g=0 | skew(gn) | top-5% weight | effN/B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full_mean_activity | mean activity | 1 | **0.172** | 0.496 | 0.000 | **-0.22** | 0.062 | 0.99 |
| bon_N1_eta20 | best-of-1 (= mean) | 20 | 0.163 | 0.469 | 0.000 | -0.04 | 0.083 | 0.91 |
| full_mean_expression | mean expression | 1 | 0.158 | 0.443 | 0.000 | +0.12 | 0.062 | 0.99 |
| full_scalarized | scalarized | 1 | 0.148 | 0.459 | 0.000 | +0.04 | 0.061 | 0.99 |
| bon_N5_eta20 | best-of-5 | 20 | 0.127 | 0.064 | 0.379 | +4.07 | 0.236 | 0.45 |
| bon_eta20 | best-of-10 | 20 | 0.111 | 0.036 | 0.642 | +6.01 | 0.270 | 0.39 |
| full_best_of_n | best-of-10 | 1 | 0.108 | 0.034 | 0.641 | +6.10 | 0.069 | 0.99 |
| bon_eta100 | best-of-10 | 100 | 0.108 | 0.032 | 0.642 | +6.28 | **0.491** | **0.13** |
| hv_eta60 | hypervolume | 60 | 0.095 | 0.031 | **0.004** | **+8.29** | 0.353 | 0.20 |
| full_hypervolume | hypervolume | 1 | 0.094 | 0.029 | **0.004** | +8.01 | 0.065 | 0.99 |
| bon_N20_eta20 | best-of-20 | 20 | 0.093 | 0.019 | 0.810 | +8.53 | 0.257 | 0.36 |
| hv_eta20 | hypervolume | 20 | 0.091 | 0.030 | 0.005 | +8.21 | 0.220 | 0.44 |
| bon_N50_eta20 | best-of-50 | 20 | 0.086 | 0.012 | 0.921 | +10.32 | 0.223 | 0.35 |

Figure: `results/figures/exp3_reward_shape.pdf`.

### Finding 1: sparsity is **not** the mechanism -- **verified, falsifies an earlier hypothesis**

An earlier version of this analysis proposed that marginal-reward objectives
need large eta because their reward is sparse. **Hypervolume has essentially no
sparsity** -- 0.4% of the batch has `g = 0`, against 64% for best-of-10 -- yet
it needs the same large eta, and it has the *highest* skew of any arm (8.3).

Sparsity and skew are independent axes, and the table separates them: the
hypervolume rows sit at `frac0 ~ 0` with `skew ~ 8`, directly alongside the
direct objectives at `frac0 = 0` with `skew ~ 0`. Sparsity is a property of
best-of-N specifically (its reward is a hinge), not of marginal rewards.

(Best-of-N *is* sparse, so the hypothesis looked right until the second
objective was measured. That is why it was measured.)

### Finding 2: the "14x less signal" reading was wrong, and now directly so -- **verified**

`std(gn)` is the quantity that enters `Cov(g, grad CE)`. Across all 13 arms it
spans **0.086 to 0.172 -- a factor of 2**, not the 14x implied by the ratio of
means (0.496 vs 0.036). This is a direct measurement of the error corrected in
`REPORT.md` §4.3 on theoretical grounds.

### Finding 3: what large eta buys is weight concentration -- **verified**

At **eta = 1 every objective weights almost uniformly**: the top 5% of the
batch takes 0.061-0.069 of the total CE weight, against 0.05 for exactly
uniform. That holds for the skewed objectives too -- `full_best_of_n` at
eta = 1 has skew 6.1 and still only 0.069. The weight range `[1, 2]` is simply
too narrow for skew to express itself.

Raising eta is what converts skew into selection. The *same* best-of-10
reward gives:

| eta | 1 | 3 | 20 | 100 |
|---|---|---|---|---|
| top-5% weight share | 0.069 | 0.101 | 0.270 | **0.491** |
| effective N / B | 0.99 | 0.92 | 0.39 | **0.13** |

At eta = 100 the top 5% of the batch carries half the gradient and the
effective batch is 13% of its nominal size. Reward-weighted CE at large eta is
close to **elite reweighting**.

This also predicts the plateau: shrinking the effective batch raises gradient
variance, so the gains should stop rather than continue. They do (§0), and
Experiment 6 gives the same prediction from a different direction.

What this finding does **not** say -- see Finding 4 -- is that *marginal*
objectives are special in needing large eta. They are not.

### Finding 4: the confound is resolved, and it falsifies the hypothesis -- **verified**

eta had been swept only for the marginal objectives, so "marginal objectives
need large eta" was indistinguishable from "everything needs large eta". The
control `meanact_eta{1,20,100}` -- the dense, symmetric, zero-skew
`mean_activity` objective, configs identical except for `eta` -- has now run,
and it tested the sharp prediction that this objective would *not* be helped
by large eta.

**That prediction was wrong.** At 500 steps:

| objective | eta | E[best-of-10] | mean activity | entropy |
|---|---:|---:|---:|---:|
| base ESM2 | -- | 1.0049 | -0.9759 | 8.114 |
| mean activity | 1 | 0.9756 | -1.0535 | 8.077 |
| mean activity | 20 | 1.3478 | -0.3053 | 6.397 |
| mean activity | 100 | **1.3805** | **-0.2886** | 6.303 |
| best-of-10 | 3 | 1.4013 | -0.8905 | 7.272 |
| best-of-10 | 20 | 1.5620 | -0.6661 | 6.554 |
| best-of-10 | 100 | **1.5922** | -0.4989 | 6.529 |

The zero-skew direct objective gains **+0.76 mean activity** going from
eta = 1 to eta = 100, and at eta = 1 it does not improve over the base
generator at all (-1.054 against -0.976; entropy barely moves, 8.08 against
8.11). Large eta is required by every objective tested, skewed or not.

The correct reading is the one Experiment 6 reaches independently: **eta is a
signal-to-noise knob, not a property of the reward's shape.** At eta = 1 the
weights lie in `[1, 2]`, the update is dominated by the zero-mean
self-training term, and no objective gets meaningful selection pressure.
Finding 3's measurements stand -- eta does control weight concentration, and
skew does determine *where* that weight lands -- but skew does not determine
*whether* large eta is needed.

### Finding 5: with the confound removed, the objective still matters -- **verified**

This is the comparison the paper actually needs, and it is now clean: both
objectives tuned, matched eta, matched 500 steps.

| at matched eta | E[best-of-10] | mean activity |
|---|---|---|
| **eta = 20** | best-of-10 **1.5620** vs mean-act 1.3478 (**+0.214**) | mean-act **-0.3053** vs best-of-10 -0.6661 (**+0.361**) |
| **eta = 100** | best-of-10 **1.5922** vs mean-act 1.3805 (**+0.212**) | mean-act **-0.2886** vs best-of-10 -0.4989 (**+0.210**) |

A **double dissociation**: each objective wins on its own metric, at both
values of eta, by margins far larger than the eta-to-eta variation within
either. Training on the marginal best-of-N reward buys +0.21 expected
best-of-10 over training on mean reward; training on mean reward buys
+0.21 to +0.36 mean activity over training on best-of-N.

This is the direct answer to research question 1 -- the learned distribution
*is* controllable through the objective -- and unlike the earlier version of
this comparison it is not an artefact of leaving the baseline untuned.

### Finding 6: the self-training gradient is measurably pure noise -- **verified at full parameter resolution**

`scripts/gradient_diagnostics.py` measures `grad(loss_self)` and
`grad(loss_reward)` separately over **all 33,501,394 trainable parameters** --
no parameter subset was needed, so no subset choice has to be defended -- across
16 independent on-policy batches of 256, seed 9191, at six checkpoints.

The statistic is `SNR = ||E[g]|| / sqrt(tr Cov[g])`, the mean over `n` batches
against the per-batch noise scale. **This has a known null.** If a component's
population mean is exactly zero, the `n`-batch mean is pure sampling error with
`E||mean||^2 = tr(Cov)/n`, so the measured SNR should land at `1/sqrt(n)`,
here `1/4 = 0.25`. That makes the population identity a falsifiable prediction
rather than an interpretation.

| checkpoint | objective | self SNR | / null | reward SNR | / null | self RMS | reward RMS | cos |
|---|---|---|---|---|---|---|---|---|
| base ESM2 | best-of-10 | 0.2445 | **0.98** | 0.4642 | 1.86 | 2.8944 | 0.2184 | 0.222 |
| `bon_N1_eta20` | best-of-1 | 0.2554 | **1.02** | 0.2510 | 1.00 | 2.7949 | 1.1812 | 0.892 |
| `bon_eta20` | best-of-10 | 0.2342 | **0.94** | 0.4579 | 1.83 | 2.5045 | 0.0095 | 0.204 |
| `bon_N50_eta20` | best-of-50 | 0.2632 | **1.05** | 0.6435 | 2.57 | 3.9340 | 0.0055 | 0.048 |
| `hv_eta60` | hypervolume | 0.2528 | **1.01** | 0.3022 | 1.21 | 2.7567 | 0.0097 | 0.217 |
| `full_eta0_null` | mean activity | 0.2601 | **1.04** | 0.3746 | 1.50 | 0.9236 | 0.4911 | 0.911 |

**The self component sits on the null at every single checkpoint**: mean SNR
0.2517 +- 0.0107 against a predicted 0.2500, a ratio of 1.007. Across trained
and untrained models, dense and sparse objectives, eta from 0 to 60, it is
statistically indistinguishable from a zero-mean quantity. The population
identity `E_p[grad CE] = 0` is now measured on the real 33.5M-parameter model,
not only verified analytically and on small enumerated problems.

**The reward component is not on the null** in five of six arms (ratio 1.21 to
2.57), so it carries genuine population signal. The exception is `N_train = 1`
at ratio 1.00, which is consistent with mean-reward training having the least
concentrated weights, though 16 batches cannot resolve a weak signal and this
should not be read as "no signal".

**The magnitudes are the point.** The self component's per-batch noise is 250x
to 700x larger than the reward component's entire per-batch magnitude in the
sparse arms (RMS 2.50 vs 0.0095 at `bon_eta20`; 3.93 vs 0.0055 at
`N_train = 50`). So the term that contributes **nothing** in population
dominates what any single batch actually computes. That is the noise floor,
measured: eta does not strengthen a weak signal so much as raise it out of a
very loud zero-mean background, which is precisely the signal-to-noise reading
sections 3 and 6 reached independently.

Two smaller observations. The cosine between components tracks reward density
exactly as expected -- 0.89 at `N_train = 1` and 0.91 at the eta = 0 null,
where nearly every sample carries reward so the weighted update resembles plain
CE, falling to 0.048 at `N_train = 50` where 93% of the batch is zero. And the
`eta = 0` null has a much smaller self RMS (0.92 vs ~2.5-3.9), because its
distribution stayed near the pretrained model.

**Limitations.** Sixteen batches gives a coarse null test; it can confirm the
self component sits at the noise floor but cannot bound a small non-zero mean
tightly. One seed, one batch size, and the diagnostic runs outside the training
loop, so it does not perturb normal training -- as the brief required -- but it
also measures gradients at a checkpoint rather than along the trajectory.

## 4. Experiment 4: exact versus approximate marginal rewards

### Research question

How accurate does the marginal reward estimate have to be?

### Setup

`exact_rewards.py` computes the population marginal reward in closed form on
the enumerated landscape:

* best-of-N: `E[max(0, r - max of N-1 draws)] = integral_0^r F(s^-)^(N-1) ds`,
  a finite sum over the distinct support values, since `F` is a step function.
* hypervolume: a 2-D prefix sum of `dx dy (1 - S_ab)^(N-1)` over the same
  survival grid `metrics.exact_expected_hypervolume` builds, giving every
  candidate in one pass rather than one solve each.

Both verified against Monte Carlo: agreement < 5e-3 at moderate sample counts,
with the best-of-N residual falling as `1/sqrt(T)` to **3.1e-5 at T = 1.6e6**
-- so MC converges *to* the closed form rather than merely sitting near it.
Both reduce exactly to the N = 1 case.

Scoring is done by `scripts/estimator_accuracy_offline.py`, which needs no GPU:
a run's exported distribution *is* its exact categorical law, so batches are
drawn from it on the CPU and pushed through the real `marginal_reward` code,
with ground truth taken from the same law. 32 batches of 256, seed 4242, on the
`bon_eta20` and `hv_eta60` distributions.

### Main result -- **verified**

| best-of-10 | M=1 | M=2 | M=8 | **M=32** | M=128 | M=512 |
|---|---|---|---|---|---|---|
| Spearman vs exact | 0.247 | 0.345 | 0.546 | **0.708** | 0.812 | 0.880 |
| Pearson vs exact | 0.796 | 0.873 | 0.962 | **0.985** | 0.993 | 0.995 |
| relative RMSE | 0.780 | 0.568 | 0.287 | **0.174** | 0.123 | 0.105 |
| ms / batch | 0.15 | 0.17 | 0.31 | **0.95** | 4.17 | 12.09 |

| hypervolume | M=1 | M=2 | M=8 | **M=32** | M=128 | M=512 |
|---|---|---|---|---|---|---|
| Spearman vs exact | 0.509 | 0.661 | 0.853 | **0.937** | 0.971 | 0.985 |
| Pearson vs exact | 0.921 | 0.958 | 0.988 | **0.995** | 0.997 | 0.998 |
| relative RMSE | 0.446 | 0.306 | 0.160 | **0.101** | 0.074 | 0.066 |
| ms / batch | 0.45 | 0.97 | 1.70 | **5.21** | 17.08 | 66.09 |

### Finding 1: min-max normalisation adds no meaningful error -- **verified**

The brief flagged batchwise min-max as a possible extra error source between
the exact and approximate rewards. It is not: correlations before and after
normalisation are nearly identical (best-of-N at M = 32: Spearman 0.7080 raw
vs 0.7047 normalised; hypervolume 0.9368 vs 0.9380). A clean negative result.

### Finding 2: rank agreement is poor exactly where the reward is sparse -- **verified**

Best-of-N at the default M = 32 has **Spearman 0.71 but Pearson 0.985**. The
gap is the 64% of samples whose marginal reward is exactly zero: they tie, and
ties destroy rank agreement while leaving the linear fit on the non-zeros
intact. Hypervolume, which has essentially no zeros (0.4%), shows no such gap
(0.937 vs 0.995). This connects Experiment 4 directly to Experiment 3: the
same sparsity that makes best-of-N's reward skewed also makes its rank
estimate the noisier of the two.

### Finding 3: cost is roughly linear in M

M = 32 -> 512 is a 16x increase in reference groups and a ~13x increase in
wall clock, for a Spearman gain of 0.708 -> 0.880. Whether that buys anything
downstream is the open part of this experiment.

### Finding 4: the downstream effect of estimator accuracy is **not resolvable** -- **verified**

The accuracy numbers above are properties of the estimator. The question that
matters is whether they propagate into training. They largely do not.

All eight arms are eta = 60, N = 10, pinned at step 500, one seed:

| M | frac zero (bon) | E[best-of-10] | frac zero (hv) | E[HV@10] |
|---|---|---|---|---|
| 1 | 0.918 | 1.54454 | 0.648 | 0.50801 |
| 8 | 0.746 | 1.57211 | 0.148 | 0.50792 |
| **32** | 0.652 | **1.56558** | 0.000 | **0.51306** |
| 128 | 0.547 | 1.54932 | 0.000 | 0.50677 |

The full range across a **128-fold** span of reference groups is 0.028 on
best-of-10 and 0.0063 on hypervolume. The three-seed standard deviations
measured in section 0 are 0.0197 and 0.0029. So the entire M axis spans about
1.4 seed-sigma on one objective and 2.2 on the other, from a single seed each.
**No ordering here is resolvable**, including the fact that M = 32 happens to
hold the best hypervolume value.

Put against Finding 2, this is the striking part. At M = 1 the best-of-N
estimator has **Spearman 0.247** against exact -- it barely ranks candidates
at all, and 92% of samples get exactly zero reward -- yet it trains to within
1.3% of the M = 32 arm, itself inside seed noise.

### Interpretation (hypothesis, not established)

Two readings are consistent with this, and these data do not separate them:

1. The weighting only needs the reward's *coarse* structure. Min-max
   normalisation followed by `1 + eta * g` cares about which samples land in
   the upper tail, and Pearson -- which stays above 0.79 even at M = 1 -- is
   the statistic that governs that, not Spearman.
2. Averaging over 500 steps x 256 samples washes out per-sample estimation
   noise, as long as it is roughly unbiased. 128,000 weighted samples is a lot
   of chances to average.

Reading 2 predicts the gap would widen at short budgets or small batches,
which is a cheap follow-up and has not been run.

### What this does *not* say

It does not say estimation accuracy is irrelevant in general. It says that
**over the range M = 1 to 128, at this budget, batch size, eta and landscape**,
the downstream differences are smaller than seed noise. A landscape with a
different reward shape, or a budget short enough that per-step noise does not
average out, could easily behave differently. The practical consequence for
this codebase is narrower and solid: **M = 32 is not load-bearing**, so the
~13x wall-clock premium of M = 512 buys nothing measurable, and M = 8 would
have done.

## 5. Experiment 5: ablation of reward weighting

### Research question

Is the affine form `1 + eta * g` doing anything that the alternatives are not?

### Setup, and the matching problem

The brief warns not to assume identical eta implies equivalent reward
strength. It does not. Worse, the three forms are not even on a common scale:
AdamW is invariant to a global rescale of the loss (verified in section 6, max
parameter difference 5.96e-8 under a 1000x rescale), so `pure` -- whose mean
weight is ~0.03 -- is not "33x weaker" than affine. What is *not* invariant is
how unevenly the weight is spread across the batch.

`scripts/match_weighting.py` therefore matches on the **share of total CE
weight carried by the top 5% of samples**, bisecting eta for the `exp` arm
against the affine reference. `pure` has no free parameter, so it lands where
it lands:

| objective | affine reference | its top-5% share | pure | exp (matched) |
|---|---|---|---|---|
| best-of-10 | eta = 20 | 0.2695 | 0.5925 | eta = **3.561** |
| hypervolume | eta = 60 | 0.3447 | 0.5562 | eta = **4.382** |

All arms: N = 10, M = 32, 500 steps, seed 42, otherwise identical.

One caveat that belongs with the setup rather than the results: the matching
target is read off a *snapshot* of some run's exported distribution, so it
depends on which snapshot. Re-running the matcher today against `bon_eta20`'s
current (2,000-step) export gives a target share of 0.2630 and eta = 3.637,
against the 0.2695 and eta = 3.561 that the arms were actually configured
with. The arms below use the as-run values. This drift is small, but it is the
same phenomenon that Finding 2 turns out to be about.

### Main result -- **verified**

| objective | weighting | E[best-of-10] | E[HV@10] | mean act | entropy |
|---|---|---|---|---|---|
| best-of-10 | **affine** (eta 20) | **1.56196** | 0.49749 | -0.666 | 6.554 |
| best-of-10 | pure | 1.57547 | 0.50142 | -0.435 | 6.676 |
| best-of-10 | exp (eta 3.561) | 1.42001 | 0.48224 | -0.836 | 6.939 |
| hypervolume | **affine** (eta 60) | 1.54937 | **0.51306** | -0.555 | 6.475 |
| hypervolume | pure | 1.55513 | 0.51055 | -0.450 | 6.540 |
| hypervolume | exp (eta 4.382) | 1.44274 | 0.50013 | -0.821 | 6.736 |
| --- | eta = 0 null | 0.95837 | -- | -1.134 | 8.229 |

Two findings, with very different confidence.

### Finding 1: `pure` and `affine` are indistinguishable -- **verified**

On each objective's own metric, pure is +0.0135 on best-of-10 and -0.0025 on
hypervolume against affine. Both are inside the three-seed standard deviations
(0.0197 and 0.0029). **The `+1` does nothing measurable here.** Given the
population identity `E_p[grad CE] = 0`, that is the expected outcome and not a
surprise: in population the constant-one component contributes nothing, so
dropping it should change nothing but finite-sample noise. This is the
cleanest direct confirmation of that identity anywhere in these ablations.

Worth noting for implementers: the all-zero-batch skip path the brief asked
for is implemented and **never fired** -- `skipped` is 0.0 in every pure run,
because with 256 samples per batch at least one always had non-zero reward,
even at 65% sparsity.

### Finding 2: `exp` is worse, and the match did not hold -- **verified result, confounded explanation**

Exponential weighting loses 0.14 on best-of-10 and 0.013 on hypervolume --
7x and 4x the respective seed noise. That part is solid.

The explanation is not, and the confound is one I introduced. The match was
computed on a *snapshot* of the base reward distribution; it did not survive
training. Averaged over the 500 training steps:

| objective | weighting | mean weight | mean max weight | max/mean |
|---|---|---|---|---|
| best-of-10 | affine | 1.685 | 21.0 | 12.5 |
| best-of-10 | exp | 1.402 | 35.2 | **25.1** |
| hypervolume | affine | 2.866 | 61.0 | 21.3 |
| hypervolume | exp | 1.661 | 80.0 | **48.2** |

The exp arms ran at roughly **2x the concentration** of their affine
references, not at matched concentration. As the generator sharpens, the
reward distribution's right tail stretches, and the exponential amplifies that
stretching while the affine form cannot exceed `1 + eta`. Matching at
initialisation is not matching during training.

So the honest statement is: **exp as deployed here is worse, and it is worse at
a concentration ~2x higher than intended.** Whether a correctly matched exp arm
would match affine is untested. The forward-looking point survives intact and
is arguably the more useful one: the affine form's bounded weight `[1, 1+eta]`
makes eta a *stable* concentration knob, whereas exp's effective concentration
drifts upward over training on its own. Re-running exp with online
concentration matching is the obvious follow-up and has not been done.

### Limitations

One seed per arm, one budget, one eta per objective. Finding 1 leans on
three-seed noise estimates borrowed from section 0 rather than measured for
these arms. Finding 2's effect is large enough to clear that bar comfortably;
Finding 1's null is a null at `n = 1` against `sigma` from elsewhere, so it
establishes "no large effect", not "no effect".

---

## 6. Experiment 6: relation to exact policy-gradient optimisation

### Research question

What is reward-weighted CE, in policy-gradient terms?

### Main result -- **verified**

Verified on an enumerated categorical by exact summation rather than sampling
(`scripts/policy_gradient_check.py`). Writing `gn = (g - a)/(b - a)` for the
min-max constants and keeping the weights detached as training does:

```
grad L = E[ w * grad(-log p) ]
       = Cov( w, grad(-log p) )          since E[grad(-log p)] = 0
       = -(eta / (b - a)) * grad E_p[g]  (REINFORCE)
```

Measured over K in {5, 12, 40} and eta in {1, 3, 20, 100}:

* `cos(-grad L, grad E_p[g]) = 1.000000` in every cell;
* `||grad L|| / ||grad E_p[g]||` matches `eta/(b - a)` to 5e-9 - 4e-7 relative;
* `||grad L at eta = 0|| = 3.0e-8`.

**So the unified post-training algorithm *is* REINFORCE on the marginal
reward.** The uniform `1` is a baseline contributing exactly nothing, and
min-max supplies a positive scale factor.

### Finding: eta is a signal-to-noise knob, not a learning rate -- **verified**

If eta merely multiplies the policy gradient, the eta sweep ought to be a
learning-rate sweep in disguise. It is not, and the reason is specific to the
optimizer:

* **AdamW is invariant to a global rescaling of the loss** -- verified
  directly: scaling by 1000 moves the parameters by 6e-8.
* But eta scales only the second term of `g_self + eta * g_reward`, and
  `g_self` has **zero population mean with non-zero per-batch variance**. Adam
  does not normalise that *ratio* away.

Simulated with a pure-noise term standing in for `g_self`, the alignment of
the final parameters with the true signal direction is:

| eta | 0 | 1 | 3 | 20 | 100 |
|---|---|---|---|---|---|
| cos(params, signal) | -0.30 | +0.88 | +0.98 | +0.95 | +0.94 |

It rises steeply and then saturates -- the shape the real eta sweep shows
(§0). This also explains the eta = 0 null control in `REPORT.md` §4.2 without
any appeal to a "harmful" baseline: at eta = 0 the update is pure zero-mean
noise shaped by Adam, which is exactly the regime that gives cos = -0.30 here.

### Limitations

The categorical check is exact but tiny; it establishes the identity, not that
a 35M-parameter ESM2 behaves like the toy. The SNR simulation is an analogy
with hand-chosen noise levels -- it reproduces the *shape* of the eta curve,
not its location. A direct measurement on the real model
(`scripts/gradient_diagnostics.py`) is implemented and awaiting a GPU slot.

### Trained comparison on a tabular policy -- **verified, and the result is not the expected one**

The ESM2 runs confound the *update rule* with the *generator's capacity*.
`scripts/tabular_optimizers.py` removes the generator: the policy is a plain
softmax over the same 6,916 mutations, initialised at the pretrained
generator's exact categorical law, on the same exact landscape. Three arms,
matched in optimiser, step count, batch size and with the learning rate swept
per arm so none is penalised by a step size that suits another:

- `exact` -- ascend the exact population objective directly, no sampling
- `rwce` -- the method, `mean((1 + eta*minmax(g)) * CE(x))`
- `reinforce` -- `-mean((g - mean g) * log p(x))`, centred

The differentiable exact objective is validated against `metrics.exact_expected_max`
(agreement < 1e-9 over base, tilted and random distributions at every N),
against Monte Carlo (5.2e-4 at T = 400k), against its own finite differences
(cosine 1.0000000000), and it reduces to the mean at N = 1. Four tests pin all
of this.

**Finding 1: the unconstrained optimum of E[best-of-N] is a point mass, so the
final value compares nothing.** All three arms converge to 3.745-3.753, and
3.7532 is *exactly the activity of the single best mutation* (E364L). With no
constraint, "maximise the expected best of 10 draws" is solved by drawing the
same variant ten times. This is a property of the objective, not a bug, and it
is worth stating plainly in the paper: the metric is only meaningful because
the generator cannot collapse. Measured entropies after 500 steps are 3.05
(exact), 2.07 (rwce) and 4.17 (reinforce), against 8.11 at initialisation.

**Finding 2: at matched entropy -- the regime the real system is in -- the
sampled methods beat the exact population gradient.** Exact
`E[best-of-10]` at the first crossing of each entropy level, mean ± std over 3
seeds:

| policy entropy | exact | reward-weighted CE | centred REINFORCE |
|---|---|---|---|
| 7.5 | 2.1136 | 2.3818 ± 0.0832 | **2.7672 ± 0.0949** |
| 7.0 | 2.8798 | 3.2512 ± 0.0732 | **3.3419 ± 0.1108** |
| **6.5** (the ESM2 runs' regime) | 3.2904 | 3.5403 ± 0.0322 | **3.5578 ± 0.0222** |
| 6.0 | 3.5428 | **3.6094 ± 0.0297** | 3.6076 ± 0.0068 |
| 5.0 | **3.6864** | 3.6423 ± 0.0010 | 3.6402 ± 0.0002 |

The gaps at 6.5-7.5 are 8-20x the seed std, so the ordering is real. The exact
gradient is the fastest route to the *unconstrained* optimum, but it spends
entropy greedily on the single best candidate; the sampled updates spread
improvement over many good candidates and buy more objective per nat. Exact
only overtakes below about entropy 5.7, by which point the distribution is
already near-degenerate. Figure: `results/figures/exp6_tabular.pdf`.

To be fair to the exact arm: it is maximising the unconstrained objective and
is not *trying* to be entropy-efficient. The matched-entropy comparison is a
diagnostic of how each update rule spends its budget, not a claim that the
exact gradient fails at its own task.

**Finding 3: reward-weighted CE is not better than centred REINFORCE here --
a negative result.** At the operating entropy (6.5) the two are within one
standard deviation of each other (3.540 ± 0.032 vs 3.558 ± 0.022). At high
entropy REINFORCE is clearly *ahead* (2.767 vs 2.382 at entropy 7.5, a gap of
0.385 against stds of ~0.09). Only below entropy 6 does reward-weighted CE
edge in front, and then by ~0.002.

This is consistent with the identity in this section rather than surprising:
the two are the same population gradient up to the constant `eta/(b-a)`, so
they *should* agree, and any difference is finite-sample variance plus the
different implied step size. It does mean the case for reward-weighted CE in
this setting is **not** that it optimises better than REINFORCE. Its advantages
are that it reuses the pretraining loss unchanged, requires no separate
baseline, and keeps the generator anchored to plausible sequences -- none of
which this tabular experiment measures.

### Limitations of the tabular experiment

- Best-of-N only. The exact expected hypervolume needs a 2-D grid over all
  distinct support values (~5e7 cells here); fine to evaluate once, not to
  backpropagate through 500 times, so the exact arm has no hypervolume
  counterpart and the comparison would no longer be matched.
- A tabular softmax has no inductive bias toward plausible sequences, which is
  most of what the ESM2 generator contributes. The ceiling of 3.75 is **not** a
  target the ESM2 runs should be expected to approach, and the gap between it
  and the measured 1.59 is not evidence that the ESM2 post-training is
  leaving performance on the table.
- Entropy is a crude stand-in for "how much the generator has been distorted".
  KL from the base distribution would be a better axis and is not used here.

### Still not done

Centred versus **uncentred** REINFORCE. Given the identity above, that is the
comparison that isolates the finite-sample variance effect, since centring
changes nothing in population (`Cov` is invariant to a shift).

## 7. Reproducing this

```bash
# Phase 2 eta sweep
./env/bin/python scripts/gen_sweep.py bon eta=5,10,20,40,60,100
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/bon_eta*.yaml

# Experiment 1
./env/bin/python scripts/gen_sweep.py bon N=1,5,10,20,50 eta=20
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/bon_N*_eta20.yaml

# Experiment 2
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/hv_ref_*.yaml

# Experiment 4 -- estimator accuracy (no GPU) and the downstream M axis
./env/bin/python scripts/estimator_accuracy_offline.py --run results/bon_eta20 \
    --objective best_of_n --N 10 --m-values 1 2 8 32 128 512 --batches 32 \
    --seed 4242 --out results/estimator_accuracy_bon.json
./env/bin/python scripts/gen_sweep.py bon M=1,8,128 eta=60
./env/bin/python scripts/gen_sweep.py hv  M=1,8,128 eta=60
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/{bon,hv}_M*_eta60.yaml

# Experiment 5 -- pick the matched eta first, then run the arms
./env/bin/python scripts/match_weighting.py --run results/bon_eta20 --eta 20
./env/bin/python scripts/match_weighting.py --run results/hv_eta60  --eta 60
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/{bon,hv}_w{pure,exp}.yaml

# tables and figures
./env/bin/python scripts/sweep_table.py --metric bon --step 500 --markdown results/bon_*
./env/bin/python plot_ablations.py eta --runs results/bon_eta* --metric bon
./env/bin/python plot_ablations.py budget --step 500 \
    --base results/full_base_esm2 \
    --runs results/bon_N1_eta20 results/bon_N5_eta20 results/bon_N10_eta20 \
           results/bon_N20_eta20 results/bon_N50_eta20
```

Note the budget figures take the dedicated 500-step `bon_N10_eta20` arm, not
the 2,000-step `bon_eta20` run of the same configuration. Both are valid; using
one consistently is what matters, and the gap between them is the noise floor
reported in section 1.
