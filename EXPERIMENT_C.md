# Experiment C: Multi-Objective Best-of-N Under Unknown Preferences

**Status: retrospective evaluation complete and verified.** No model was
trained, retrained or modified for this experiment. Every number below comes
from re-scoring candidate distributions that were already exported by earlier
runs, using a new evaluation metric.

The headline is a **split verdict with an important caveat**, and the caveat
comes first because it changes the answer:

* At the original matched `eta = 1`, **the hypervolume generator is the worst
  trained method under unknown preferences** -- below equal-weight
  scalarization, below both single-property baselines.
* At each objective's tuned `eta`, **the ordering inverts and hypervolume is
  the best**, with the lowest regret at every preference.
* The *average* advantage over best-of-N is marginal (+0.0039, `t = 2.76`,
  `n = 3` per arm). The **worst-case** advantage is not (+0.0176, ~9x the seed
  sigma). These are different claims and this report keeps them apart.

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
family has no single-property expression arm. The proposed training objective
`J_N` itself has **never been trained on** -- every row above is an existing
objective scored under the new metric.

**Figure:** `results/figures/expC_preference_curves.pdf` / `.png`, both panels,
bands = min-max over seed replicates (drawn only where `n > 1`).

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

**Empirically it is the best available proxy, and the mechanism is plausible.**
Both objectives reward spread across the trade-off surface rather than central
tendency, and the Pareto front is exactly the set of candidates that are
optimal for *some* `alpha`, so improving expected hypervolume should improve
the preference-averaged utility.

**But this is not established, and two things argue for caution.** First, the
average-case advantage over best-of-N is +0.0039 with `t = 2.76` at `n = 3`
per arm (`p` around 0.06) -- suggestive, not decisive. Second, and more
fundamentally, `J_N` has never been trained on, so the real question --
*does optimising `J_N` directly beat optimising hypervolume?* -- is untouched.
Hypervolume being the best of the objectives we happened to try is weak
evidence that it is near-optimal. The honest statement is that **`J_N` is a
newly proposed training objective with no training results yet**, and the
retrospective finding is that hypervolume is a good proxy among existing
options.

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

* **Retrospective only.** The proposed objective `J_N` has not been trained on.
  Everything here scores existing generators under a new metric. All
  interpretation in §5.4 about whether hypervolume is *near-optimal* is
  hypothesis, explicitly not a result.
* **Budget families, not a single comparison.** 4a is 1,000 steps at `eta = 1`;
  4b is 500 steps at tuned `eta`. Families are internally matched and must not
  be compared across. The 2,000-step runs are excluded from both.
* **Seeds.** Three for all four trained arms in the tuned family; the matched
  family still has one seed for scalarization, mean expression and
  hypervolume. The hypervolume-vs-best-of-N average comparison rests on
  `n = 3` per arm and is only `p` around 0.06 -- it is the one comparison in
  4b that three seeds do not settle.
* **One preference model.** Linear scalarization. Non-uniform `alpha` priors
  are now tested (§5.7) and do reorder the top two in one case; other
  preference families (Chebyshev scalarization, more than two properties)
  remain untested and could reorder these methods further.
* **One landscape, one predictor fold.** Fold-0 predictions throughout.
* **Predictor units.** Held-out experimental labels were not used anywhere in
  this experiment, for scoring or for checkpoint selection.

## 7. Recommended follow-ups

1. **Train on `J_N` directly.** This is the experiment that converts §5.4 from
   hypothesis to result. `J_N` is differentiable in the categorical law by the
   same argument `scripts/tabular_optimizers.py` already uses for
   `exact_expected_max`, so a marginal-reward form should be straightforward.
2. ~~Seed the two single-seed tuned arms.~~ **Done.** Scalarization and mean
   activity now have three seeds each; both are far tighter (std 0.0004,
   0.0006) than the distribution-dependent objectives, and the gaps below
   best-of-N are decisive.
3. **Sweep mean expression over `eta`**, closing the one gap in the tuned
   family.
4. ~~Non-uniform preference priors.~~ **Done, see §5.7.** The prediction held:
   concentrating users near `alpha = 0.5` shrinks the hypervolume margin to
   +0.0017, below the seed sigma.

## 8. Reproducing this

```bash
# Retrospective evaluation (CPU only, ~1 min; no model is loaded)
./env/bin/python scripts/preference_eval.py --N 10 --out results/preference

# Primary figure, both families
./env/bin/python plot_ablations.py preference \
    --preference results/preference/preference_curves.json \
    --stem expC_preference_curves

# Validation
./env/bin/python -m pytest tests/test_preference.py -q
```

Outputs: `results/preference/preference_curves.json` (full curves, per-seed,
budgets, regret, complementarity, grid convergence),
`results/preference/table_preference.csv` (the tables above, machine-readable),
`results/figures/expC_preference_curves.{pdf,png}`.
