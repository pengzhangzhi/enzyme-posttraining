# Experiment C: Multi-Objective Best-of-N Under Unknown Preferences

**Status: retrospective evaluation complete and verified; the proposed
objective has now also been trained.** Sections 1-5 are the retrospective
study, in which no model was trained, retrained or modified -- every number
there comes from re-scoring candidate distributions already exported by
earlier runs. Section 4c reports the *new* training results for the
preference-averaged objective. The distinction is kept explicit throughout, as
the brief requires.

The headline has three parts:

* At the original matched `eta = 1`, **the hypervolume generator is the worst
  trained method under unknown preferences** -- below equal-weight
  scalarization, below both single-property baselines.
* At each objective's tuned `eta`, **the ordering inverts and hypervolume is
  the best** among the pre-existing objectives, with the lowest regret at
  every preference. The `eta` confound, not the objective, drives the flip.
* **Training `J_N` directly gives a small, marginally significant improvement
  over hypervolume: +0.00083 at `n = 8` seeds per arm (paired `p = 0.034`,
  unpaired `p = 0.20`).** Ours is ahead in 7 of 8 paired seeds. This is a
  modest win, not a decisive one, and the honest reading is that hypervolume
  is already a very good proxy for `J_N` -- which is what §5.4 hypothesised
  before the objective was trained.

A note on how that last number moved, because it is the most important
methodological lesson here: at `n = 3` the gap looked like **+0.00159**, and
at `n = 8` it is **+0.00083**. The early estimate was optimistic, in the
textbook way -- the first seed (42) happens to be a high draw for *both* arms.
No conclusion should have been drawn from the three-seed number, and the
`n = 3` figures are retained in §4c only to show the drift.

Everything here is in *predictor* units on the shared normalisation. A
predictor gain is not a biological gain; see `REPORT.md` §5.

---

## 1. Setting and objective

Two properties matter, but their relative importance is unknown when the
candidates are generated. A downstream user screens `N` candidates, *then*
reveals a preference `alpha`, and keeps the best candidate under

    s_alpha(x) = alpha * R_activity(x) + (1 - alpha) * R_expression(x)

giving the preference-specific utility `V_N(alpha) = E[max_i s_alpha(X_i)]`
and the distribution-level objective

    J_N(p) = E_{alpha ~ Uniform(0,1)}[V_N(alpha)]
           = integral_0^1 V_N(alpha) d alpha

`alpha` is uncertainty, not a hyperparameter. The candidate distribution is
committed before it is revealed, so **one fixed checkpoint per method is used
across all preferences**; no checkpoint is selected per `alpha`. Selecting per
`alpha` would answer a much easier question and is not done anywhere here.

`R_activity` and `R_expression` are the fixed table-wide min-max normalised
predictor scores. All 68 runs were verified to share one reward table
(`sha256 c84565a0...`) and one set of normalisation bounds, so a given `alpha`
means the same thing for every method. That was checked, not assumed.

## 2. Implementation

`metrics.preference_averaged_best_of_n` (plus `preference_curve_best_of_n`,
`preference_scalarized_values` and `preference_grid`). The curve reuses the
existing `exact_expected_max` identity

    E[max] = sum_i s_(i) * (F_i^N - F_{i-1}^N)

evaluated for all 101 preferences at once -- the sort order is the only thing
that changes with `alpha`. A test asserts the vectorised curve equals the
scalar `exact_expected_max` alpha by alpha, so this is a speedup and not a
reimplementation.

Evaluation grid `alpha = 0.00, 0.01, ..., 1.00`; the integral is a trapezoid,
which for uniform `alpha` *is* the expectation. Endpoints are included because
they are the interpretable extremes.

## 3. Mathematical validation -- **all verified**

`tests/test_preference.py`, 13 tests, all passing.

| Property | How it is checked | Result |
|---|---|---|
| `N = 1` reduces to equal-weight expected scalarization | vs `E[0.5 R1 + 0.5 R2]` on random categoricals | exact to 1e-12 |
| ... and `V_1(alpha)` is exactly affine in `alpha` | vs `alpha E[R1] + (1-alpha) E[R2]` | exact to 1e-12 |
| `R1 = R2` reduces to ordinary best-of-N | vs `exact_expected_max`, `N` in {1,2,5,10,50} | exact to 1e-12, curve flat to 1e-12 |
| `V_N` non-decreasing in `N` | pointwise in `alpha`, `N` up to 100 | holds |
| Bounded by the best attainable scalarization | `N = 1000` vs `max_x s_alpha(x)` | holds |
| Pool beats any single candidate | `E_alpha[max_i] >= max_i E_alpha`, 25 random pools | holds, strict in 25/25 |
| ... with equality when one candidate dominates | constructed case | exact to 1e-12 |
| Integration converges as the grid refines | vs `n_alpha = 20001` | error falls monotonically to 1e-5 at 321 points |
| Exact agrees with Monte Carlo | 400k pools, 5 preferences | within 5 standard errors |
| ... on the integral too | 200k pools | within 3e-3 |
| Zero-probability entries ignored | wild-type entries with extreme rewards | exact to 1e-12 |

On the **real** distributions the 101-point grid is converged to `1.7e-6`
against a 10,001-point reference -- roughly **1,200x below** the seed-to-seed
noise of any trained model, so grid resolution is not a source of error in any
comparison below:

| `n_alpha` | 11 | 21 | 51 | **101** | 201 | 501 |
|---|---|---|---|---|---|---|
| &#124;J(n) - J(10001)&#124; | 1.7e-4 | 4.3e-5 | 6.9e-6 | **1.7e-6** | 4.3e-7 | 6.9e-8 |

Monotonicity in `N` was additionally confirmed on every real distribution for
`N` in {1, 2, 5, 10, 20, 50, 100}.

## 4. Results

`N = 10`. Each row is one fixed checkpoint evaluated at every preference.
Methods with three seeds show mean ± std of `J`; the per-`alpha` columns are
the first seed. **Regret** is the shortfall against the best method at each
preference, as mean and worst over `alpha`. **Option value** is how much the
pool gains from choosing a *different* candidate per preference rather than
committing to one, `J_10 - E[max_i (0.5 R1 + 0.5 R2)(x_i)]`, both over the
same pools.

### 4a. Matched `eta = 1` -- the original four-objective study

| Method | α=0 | α=0.25 | α=0.5 | α=0.75 | α=1 | **Average J** | Worst | @α | Regret mean/max | Option value |
|---|---|---|---|---|---|---|---|---|---|---|
| Equal-weight scalarization | 0.6451 | 0.6480 | 0.6746 | 0.7091 | 0.7468 | **0.6808** | 0.6422 | 0.10 | 0.0004 / 0.0063 | +0.0062 |
| Mean activity | 0.6393 | 0.6443 | 0.6706 | 0.7046 | 0.7425 | **0.6767 ± 0.0020** | 0.6373 | 0.08 | 0.0046 / 0.0096 | +0.0060 |
| Best-of-N activity | 0.6326 | 0.6436 | 0.6742 | 0.7112 | 0.7508 | **0.6746 ± 0.0065** | 0.6320 | 0.04 | 0.0067 / 0.0171 | +0.0049 |
| Mean expression | 0.6514 | 0.6440 | 0.6654 | 0.6958 | 0.7296 | **0.6726** | 0.6416 | 0.16 | 0.0086 / 0.0172 | +0.0072 |
| Expected hypervolume | 0.6434 | 0.6426 | 0.6643 | 0.6962 | 0.7319 | **0.6716** | 0.6395 | 0.13 | 0.0096 / 0.0149 | +0.0073 |
| Base ESM2 (untrained) | 0.6358 | 0.6348 | 0.6555 | 0.6845 | 0.7175 | **0.6618** | 0.6313 | 0.13 | 0.0195 / 0.0294 | +0.0063 |
| `eta = 0` null control | 0.6199 | 0.6128 | 0.6303 | 0.6567 | 0.6873 | **0.6372** | 0.6115 | 0.18 | 0.0440 / 0.0595 | +0.0069 |

### 4b. Each objective at its tuned `eta`

| Method | α=0 | α=0.25 | α=0.5 | α=0.75 | α=1 | **Average J** | Worst | @α | Regret mean/max | Option value | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Expected hypervolume (η=60) | **0.6746** | **0.6712** | **0.6985** | 0.7345 | 0.7746 | **0.7035 ± 0.0020** | **0.6670** | 0.14 | **0.0003 / 0.0015** | +0.0073 | 3 |
| Best-of-N activity (η=100) | 0.6495 | 0.6637 | 0.6965 | **0.7346** | **0.7765** | **0.6996 ± 0.0013** | 0.6494 | 0.02 | 0.0042 / 0.0226 | +0.0045 | 3 |
| Equal-weight scalarization (η=100) | 0.6555 | 0.6563 | 0.6816 | 0.7168 | 0.7561 | **0.6893 ± 0.0004** | 0.6520 | 0.12 | 0.0145 / 0.0198 | +0.0073 | 3 |
| Mean activity (η=100) | 0.6492 | 0.6530 | 0.6790 | 0.7154 | 0.7561 | **0.6870 ± 0.0006** | 0.6477 | 0.09 | 0.0168 / 0.0220 | +0.0075 | 3 |
| Base ESM2 (untrained) | 0.6358 | 0.6348 | 0.6555 | 0.6845 | 0.7175 | **0.6618** | 0.6313 | 0.13 | 0.0420 / 0.0569 | +0.0063 | 1 |

Four of the five arms now carry three seeds. The two that were added
(scalarization and mean activity) turn out to be **far more reproducible**
than the two distribution-dependent objectives -- std 0.0004 and 0.0006
against 0.0020 and 0.0013. That is not surprising in hindsight: their rewards
do not depend on the sampled batch, so they carry no reference-group noise.
It does mean the gaps below them are decisive. Hypervolume beats scalarization
by **0.0142**, roughly 7 pooled sigma, and best-of-N beats it by 0.0103. The
**only** marginal comparison left in this table is hypervolume versus
best-of-N.

**Not available:** mean expression was never swept over `eta`, so the tuned
family has no single-property expression arm.

**Every row above is an existing objective scored under the new metric.** The
proposed objective's own training results are in §4c.

**Figure:** `results/figures/expC_preference_curves.pdf` / `.png`,
bands = min-max over seed replicates (drawn only where `n > 1`).

### 4c. Training the proposed objective -- new results

Everything in this subsection is a **new training run**, not a re-scoring.

**The objective.** The per-sample reward is the expected marginal contribution
of `x` to a pool of `N`, averaged over preferences:

    g(x) = E_alpha E_ref[ max(0, s_alpha(x) - max_j s_alpha(ref_j)) ]

estimated with `M = 32` reference groups of `N - 1 = 9` drawn from the same
batch, on a `n_alpha = 16` deterministic preference grid, then fed through the
unchanged `w = 1 + eta * minmax_norm(g)` weighting. The method is not modified:
only the reward changes.

**This is an exact policy gradient, not a heuristic.** On an enumerated
categorical, with reference-pool expectations summed exactly from the order
statistics rather than sampled:

    grad J_N(p) = N * grad E_p[g]

to cosine `1.000000`, with norm ratio 1.9986 / 5.015 / 10.009 / 20.04 at
`N = 2 / 5 / 10 / 20`. The residual falls as `O(1/n_alpha)` -- 1.39e-2,
7.03e-3, 1.77e-3, 4.44e-4 at `n_alpha` 51/101/401/1601 -- confirming the only
error is grid discretisation. Combined with the weighting identity already
verified in Experiment 6 (`grad L = -(eta/(b-a)) * grad E_p[g]`, for any
detached `g`), a descent step on the weighted CE loss is an ascent step on
`J_N` itself, up to the scalar `N` that Adam's scale invariance absorbs.
Script: `scripts/pref_gradient_check.py`; six tests pin it.

**`eta` sweep** (500 steps, one seed, `J_N@10` at step 500):

| `eta` | 5 | 20 | 60 | 100 | **200** | 400 | 800 |
|---|---|---|---|---|---|---|---|
| `J_N@10` | 0.69526 | 0.70159 | 0.70256 | 0.70374 | **0.70711** | 0.70434 | 0.70260 |

The grid was extended past the original maximum because it had not saturated
at 100; `eta = 200` is an interior optimum. Since Adam is scale invariant,
large `eta` approaches **pure** reward weighting (the `+1` becomes negligible),
so pure weighting is the `eta -> infinity` end of the same axis, not a separate
method -- the pure arms are therefore included in the selection below.

**Selection is symmetric.** Phase 2 chose each baseline's `eta` on *that
objective's own* eval metric. Selecting ours on `J_N@10` while the baselines
were tuned on something else would hand the new objective an advantage
unrelated to the objective. `scripts/pref_eta_selection.py` therefore re-selects
`eta` for **every** objective on `J_N@10` under one rule, and refuses to
compare across training budgets (several early `eta` runs were later resumed to
2,000 steps and export at their final step; four 500-step replicates --
`bon500_eta20/60`, `hv500_eta20/100` -- were run to fill the grid without
touching the 2,000-step results).

**How much is a single-seed `eta` point worth?** Less than the gaps being
selected on. While racing mirrored jobs across partitions to beat queue waits,
`hv500_eta100` was run twice -- same config, same seed, different GPU -- and
the two complete runs scored **0.70371** and **0.70617**. That 0.0025 spread
is larger than the gap between hypervolume's best two `eta` values (0.0004)
and larger than the headline gap below (0.00083).

This is why the `eta` points in the sweep table above should not be read as
precise, and why the two arms in contention are seeded eight deep rather than
compared at their single-seed optima.

That re-seeding was also run as a fairness check on hypervolume, whose
single-seed optimum moved to `eta = 100` after the duplicate run. With eight
seeds each the two candidates are indistinguishable -- `eta = 100` gives
**0.70361 ± 0.00083** and `eta = 60` gives **0.70366 ± 0.00116** -- so the
single-seed 0.70617 was noise, hypervolume is not being reported at a
handicapped `eta`, and the headline comparison is unchanged. (The duplicate run was an accident:
`submit_sweep.sh` launched `train.py` directly without the completion guard
that `run_batch.sh` has carried since the `hv_ref_periodic100` incident, so a
slower mirror could overwrite a finished result. The guard is now in both
paths, and all 102 run directories were checked for internal coherence --
`final_metrics.json` against the last eval row of `metrics.csv` -- with no
partial writes found. The affected runs are complete runs, just a different
CUDA draw than first read.)

**Headline, every arm's `eta` chosen on `J_N@10`, 500 steps:**

| Method | `J_N@10` | seeds | worst case |
|---|---|---|---|
| **Preference-averaged best-of-N (ours, η=200)** | **0.70449 ± 0.00132** | 8 | **0.66524** |
| Expected hypervolume (η=60) | 0.70366 ± 0.00116 | 8 | 0.66470 |
| Best-of-N activity (pure weighting) | 0.70090 ± 0.00142 | 6 | 0.65165 |
| Equal-weight scalarization (η=100) | 0.68933 ± 0.00042 | 3 | 0.65352 |
| Mean activity (η=100) | 0.68697 ± 0.00057 | 3 | 0.64850 |
| Base ESM2 (untrained) | 0.66176 | 1 | 0.63130 |

Pairwise, unpaired Welch:

| comparison | gap | `t` | `p` |
|---|---|---|---|
| ours vs best-of-N | **+0.00359** | 4.825 | **0.0006** |
| hypervolume vs best-of-N | **+0.00276** | 3.880 | **0.0033** |
| ours vs hypervolume | +0.00083 | 1.339 | 0.20 |

Both pool-shaping objectives clear the single-property best-of-N decisively.
Only the gap *between* them is in doubt.

**Ours versus hypervolume, the only comparison in doubt** (8 seeds each):

| statistic | value |
|---|---|
| gap | **+0.00083** |
| seeds favouring ours | **7 of 8** |
| paired `t` (by seed) | 2.621, `p = 0.034` |
| unpaired Welch `t` | 1.339, `p = 0.20` |
| Mann-Whitney | `p = 0.19` |
| paired 95% CI on the gap | `[+0.00008, +0.00158]` |
| Cohen's `d` | 0.670 |
| seed correlation between arms | +0.745 |

The paired test is the more appropriate one -- the two arms' seeds are
genuinely correlated (+0.745), so pairing removes a real shared noise term --
but it is also the one that reaches significance, and that asymmetry should be
stated rather than buried. **The defensible claim is a small positive effect
of roughly +0.0008, about 0.6 seed standard deviations.**

Three further observations, all of which cut against over-claiming:

1. **The gap shrank with more seeds**: +0.00159 at `n = 3`, +0.00083 at
   `n = 8`. Seed 42 is a high draw for both arms. Had this stopped at three
   seeds it would have reported roughly double the true effect.
2. **It is not a diversity collapse artefact.** Ours has the *highest* joint
   entropy of the trained arms (6.498 nats, against hypervolume 6.413 and
   best-of-N 6.483) and the best mean expression (-0.235, against -0.260 and
   -0.455). It is not winning by concentrating on a few good sequences.
3. **Ours is above hypervolume at 100% of preferences**, with a stable margin,
   and its worst case is also better (0.66524 against 0.66470). Uniform
   dominance is a more robust pattern than the single-crossing one that
   separates hypervolume from best-of-N -- but it is computed from
   seed-averaged curves and is not an independent significance test.

## 5. Interpretation

### 5.1 The `eta` confound inverts the ranking -- **this is the main caveat**

Hypervolume goes from **last among trained methods** at `eta = 1` (0.6716) to
**first** at its tuned `eta` (0.7035). Scalarization goes the other way, from
first to third.

This is the same confound that has already been documented twice in this
project (`REPORT.md` §4.4, `ABLATIONS.md` §3): at `eta = 1` the update is
dominated by the zero-mean self-training term and **no** objective gets
meaningful selection pressure, so a matched-`eta`-1 comparison ranks how much
each arm happened to move rather than what its objective targets. Experiment 3
falsified the idea that this was specific to sparse rewards -- the dense,
symmetric mean-activity control gains +0.76 from `eta` 1 to 100.

The practical consequence for this experiment: **4a should not be read as
evidence about objectives.** It is reported because it is the only family in
which all six requested methods exist, and because the inversion is itself the
finding.

### 5.2 Which objectives generalise across preferences?

In the tuned family, **hypervolume generalises best and it is not close on the
robustness measures.** Its mean regret is 0.0003 and its *worst* regret over
the whole preference range is 0.0015 -- below the 0.0020 seed sigma. It is
never meaningfully the wrong choice for any downstream user.

Best-of-N activity has a comparable mean regret (0.0042) but a **max regret of
0.0226 at `alpha = 0`**, 11x the seed sigma. A user who turns out to care only
about expression is measurably worse off having been handed the best-of-N pool.

### 5.3 How specialised are the single-objective generators?

Curve range (max minus min over `alpha`) measures tilt across the preference
axis:

| | best-of-N (η=100) | mean activity (η=100) | scalarized (η=100) | hypervolume (η=60) | base |
|---|---|---|---|---|---|
| range | **0.1257** | 0.1084 | 0.1041 | 0.1083 | 0.0862 |

(Seed-averaged curves, as everywhere in §5. The per-seed values in the §4
tables differ in the last digit.)

Best-of-N activity is the most tilted, as expected: it is the only tuned arm
whose training signal ignores expression entirely. Note the base generator is
*also* tilted (0.0862) -- the preference axis is not symmetric to begin with,
because the two predictor score distributions differ, so tilt should be read
relative to base rather than against zero.

The difference between hypervolume and best-of-N is strikingly **asymmetric**:

| `alpha` | 0.00 | 0.10 | 0.25 | 0.50 | 0.75 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|---|
| hypervolume − best-of-N | **+0.0226** | +0.0143 | +0.0058 | +0.0012 | −0.0004 | −0.0011 | −0.0015 |

The curves cross once, at `alpha = 0.68`. Hypervolume gives up at most 0.0015
where best-of-N is strongest -- *below the seed sigma, i.e. nothing measurable*
-- and gains up to 0.0226 where it is weakest. Best-of-N wins only the narrow
activity-dominated corner, and only by an amount that three seeds cannot
resolve.

### 5.4 Does hypervolume already approximate the preference-averaged objective?

**Yes, very nearly -- and this is now a measured result rather than a
hypothesis.** When this section was first written, `J_N` had never been
trained on, and the honest statement was that hypervolume was merely the best
of the objectives we happened to try. That gap is now closed (§4c).

Training `J_N` directly -- with a weighting that is provably an exact ascent
direction on `J_N`, and with `eta` selected under the same rule as every
baseline -- beats hypervolume by **+0.00083** at 8 seeds per arm, about 0.6
seed standard deviations (paired `p = 0.034`, unpaired `p = 0.20`).

The interpretation worth taking seriously is **not** "the new objective wins".
It is that **hypervolume captures almost all of what `J_N` targets**. The
mechanism proposed here originally survives the test: both objectives reward
spread across the trade-off surface rather than central tendency, and the
Pareto front is exactly the set of candidates optimal for *some* `alpha`, so
improving expected hypervolume improves preference-averaged utility nearly as
efficiently as optimising it directly. A practitioner already using a
hypervolume objective is leaving very little on the table.

Two caveats in the other direction, so this is not read as a null result:

* The effect is small but **consistent in sign** -- 7 of 8 seeds, uniform
  across all preferences, and better in the worst case too.
* Both arms were tuned over `eta` on a single seed each, which adds selection
  noise to *both* and plausibly understates a small true effect in either
  direction.

What would settle it is a larger seed budget or a longer training horizon, not
a cleverer analysis of these runs; see §7.

### 5.5 How much is lost when preferences differ from the training objective?

For the tuned family, measured as the drop from each method's best preference
to its worst, and as regret at `alpha = 0` against the best method there:

| Method | regret at α=0 | regret at α=1 |
|---|---|---|
| Expected hypervolume (η=60) | **0.0000** | 0.0015 |
| Best-of-N activity (η=100) | 0.0226 | **0.0000** |
| Equal-weight scalarization (η=100) | 0.0159 | 0.0183 |
| Mean activity (η=100) | 0.0223 | 0.0183 |
| Base ESM2 (untrained) | 0.0357 | 0.0569 |

A mismatch costs an activity-trained generator **0.0226** at the opposite
extreme -- **63%** of the entire gain post-training buys over the base model at
that preference (the base generator's own regret at `alpha = 0` is 0.0357). So
the cost of guessing the preference wrong is the same order as the benefit of
post-training at all, which is the argument for an objective that does not
require guessing.

Note the two single-property-ish arms (scalarization and mean activity) are
roughly *symmetric* in regret, losing a similar amount at both extremes, while
best-of-N is sharply asymmetric. Scalarization is not mis-aimed at either
extreme; it is simply weaker everywhere.

### 5.6 Does the candidate pool provide complementary options?

Yes, but the effect is small, and the contrast matters more than the number.
Both terms below average over the same pools of 10 draws:

| | option value (pick per α) | selection value (`J_10 − V_1`) |
|---|---|---|
| hypervolume (η=60) | +0.0073 | +0.155 |
| best-of-N (η=100) | **+0.0045** | +0.157 |
| scalarized (η=100) | +0.0073 | +0.126 |
| base ESM2 | +0.0063 | +0.152 |

Pools do carry genuine option value -- `J_10 >= commit >= V_1` holds for every
run, as it must -- but it is roughly **20x smaller** than the value of having
any selection at all. Most of what a screening budget buys is simply screening,
not preference-contingent screening.

The one informative difference: best-of-N activity has the **lowest** option
value (+0.0045) despite being competitive on the average. Its pool is less
complementary in trade-off terms -- consistent with the specialisation in §5.3,
and a second, independent signature of the same thing.

### 5.7 Does the result depend on assuming uniform preferences?

The objective specifies `alpha ~ Uniform(0,1)`. That is an assumption about
downstream users, so it is worth asking whether the ranking survives other
preference priors. This is a pure re-weighting of curves already computed --
no model, no extra evaluation -- using Beta densities:

| Method | uniform | centred Beta(5,5) | expression-leaning Beta(2,5) | activity-leaning Beta(5,2) | polarised Beta(0.5,0.5) |
|---|---|---|---|---|---|
| Expected hypervolume (η=60) | **0.7035** | **0.6978** | **0.6764** | 0.7279 | **0.7073** |
| Best-of-N activity (η=100) | 0.6996 | 0.6961 | 0.6696 | **0.7280** | 0.7020 |
| Equal-weight scalarization (η=100) | 0.6890 | 0.6834 | 0.6630 | 0.7125 | 0.6924 |
| Mean activity (η=100) | 0.6865 | 0.6808 | 0.6596 | 0.7110 | 0.6899 |
| Base ESM2 (untrained) | 0.6618 | 0.6570 | 0.6404 | 0.6811 | 0.6648 |

Hypervolume leads under four of the five priors, and the exceptions are
informative rather than incidental:

* Under an **activity-leaning** prior the two methods are a **dead tie**
  (0.7280 vs 0.7279, a gap of 0.0001). If you already know users will lean
  toward activity, training for activity directly is just as good -- which is
  what it should be.
* Under a **centred** prior the hypervolume margin falls to **+0.0017, below
  the 0.0020 seed sigma**. Concentrating users near `alpha = 0.5` removes the
  advantage, because that is exactly where the curves nearly touch (§5.3).
* The margin is **largest** under the polarised and expression-leaning priors
  (+0.0052, +0.0067), i.e. precisely when users are spread out or lean the way
  the activity-trained generator does not.

So the sharper claim is not "hypervolume is better" but **"hypervolume is
better the less you know about downstream preferences, and ties when you know
them."** That is a more useful statement for the framework and it is what the
data support. It also means the headline advantage is contingent on the
uniform assumption in a way the specified objective alone does not reveal.

### 5.8 No method dominates everywhere

As the brief anticipated. Best-of-N activity holds `alpha = 0.75` and
`alpha = 1`; hypervolume holds `alpha <= 0.68`; in the matched family
scalarization holds most of the range. Expected performance and worst-case
robustness also disagree: hypervolume's lead on the average is marginal
(+0.0039, ~2 sigma) while its lead on the worst case is decisive (+0.0176,
~9 sigma). A paper claim should say which of the two it means.

## 6. Limitations

* **Retrospective and prospective parts are separate.** §§1-5 score existing
  generators under a new metric and train nothing. §4c is the only section
  with new training runs. Conclusions drawn from one are not transferred to
  the other without saying so.
* **The headline margin is small and only marginally significant.** Ours beats
  hypervolume by +0.00083 at `n = 8`: paired `p = 0.034`, but unpaired
  `p = 0.20` and Mann-Whitney `p = 0.19`. The paired test is defensible (seed
  correlation +0.745) yet it is also the only one that clears 0.05. This is
  reported as a small positive effect, not a demonstrated superiority.
* **The three-seed estimate was nearly double the eight-seed one** (+0.00159
  against +0.00083). Any future arm added to this table needs a comparable
  seed budget before being ranked.
* **Budget families, not a single comparison.** 4a is 1,000 steps at `eta = 1`;
  4b is 500 steps at tuned `eta`. Families are internally matched and must not
  be compared across. The 2,000-step runs are excluded from both.
* **Seeds.** Eight each for ours and hypervolume in the `J_N`-selected family;
  three for scalarization and mean activity; the matched family still has one
  seed for scalarization, mean expression and hypervolume. The hypervolume-vs-best-of-N average comparison rests on
  `n = 3` per arm and is only `p` around 0.06 -- it is the one comparison in
  4b that three seeds do not settle.
* **One preference model.** Linear scalarization. Non-uniform `alpha` priors
  are now tested (§5.7) and do reorder the top two in one case; other
  preference families (Chebyshev scalarization, more than two properties)
  remain untested and could reorder these methods further.
* **One training length.** Every arm in §4c is 500 steps. Training longer
  changes `J_N` materially -- the 2,000-step `hv_eta60` reaches 0.70706, above
  every 500-step arm here -- so the ranking is established at one budget only,
  and whether it survives at 2,000 steps is untested.
* **One landscape, one predictor fold.** Fold-0 predictions throughout.
* **Predictor units.** Held-out experimental labels were not used anywhere in
  this experiment, for scoring or for checkpoint selection.

## 7. Recommended follow-ups

1. ~~Train on `J_N` directly.~~ **Done, see §4c.** The marginal-reward form
   turned out to be an *exact* ascent direction (`grad J_N = N * grad E_p[g]`),
   not the approximation anticipated here. Result: +0.00083 over hypervolume
   at `n = 8`, paired `p = 0.034`.
2. **Settle the ours-versus-hypervolume margin.** It is the one comparison
   these runs leave open: significant paired, not significant unpaired, at
   `n = 8`. Roughly 25-30 seeds per arm would resolve an effect this size
   unpaired, and that is ~4 min of compute per run. This is the single highest
   value follow-up and it is cheap.
3. **Repeat §4c at 2,000 steps.** Every arm there is 500 steps, and training
   length moves `J_N` by more than the gap being measured (2,000-step
   `hv_eta60` reaches 0.70706). A ranking that holds at one budget may not
   hold at another -- Experiment 1 already produced exactly that surprise.
4. ~~Seed the two single-seed tuned arms.~~ **Done.** Scalarization and mean
   activity now have three seeds each; both are far tighter (std 0.0004,
   0.0006) than the distribution-dependent objectives, and the gaps below
   best-of-N are decisive.
5. **Sweep mean expression over `eta`**, closing the one gap in the tuned
   family.
6. ~~Non-uniform preference priors.~~ **Done, see §5.7.** The prediction held:
   concentrating users near `alpha = 0.5` shrinks the hypervolume margin to
   +0.0017, below the seed sigma.

## 8. Reproducing this

```bash
# Retrospective evaluation (CPU only, ~1 min; no model is loaded)
./env/bin/python scripts/preference_eval.py --N 10 --out results/preference

# eta selected on J_N@10 for every objective under one rule (CPU only)
./env/bin/python scripts/pref_eta_selection.py

# The gradient identity, enumerated exactly (CPU only, seconds)
./env/bin/python scripts/pref_gradient_check.py --K 8 --N 2 5 10 20 --trials 4

# Primary figure
./env/bin/python plot_ablations.py preference \
    --preference results/preference/preference_curves.json \
    --families matched oracle_eta \
    --stem expC_preference_curves

# Validation
./env/bin/python -m pytest tests/test_preference.py -q
```

Training the proposed objective (GPU; 500 steps is about 4 min on one H200):

```bash
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/pref_eta200.yaml
# seed replicates
for s in 43 44 45 46 47 48 49; do
    STEPS=500 SEED=$s bash scripts/submit_sweep.sh configs/sweep/pref_eta200.yaml
done
```

Outputs: `results/preference/preference_curves.json` (full curves, per-seed,
budgets, regret, complementarity, grid convergence),
`results/preference/table_preference.csv` and
`results/preference/table_eta_selection_jn.csv` (machine-readable),
`results/pref_gradient_check.json`,
`results/figures/expC_preference_curves.{pdf,png}`.
