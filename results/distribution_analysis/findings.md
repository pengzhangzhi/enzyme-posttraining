# Findings — how discovery objectives shape the learned distribution

Retrospective analysis of completed runs. No training, no checkpoints, no
sampling. Six targets, five methods, matched 500-step checkpoints, seeds
42/43/44. Everything is exact over the complete `19L` candidate space and
weighted by the learned probabilities. Setup, protocol and caveats: `README.md`.

**Headline.** Both headline hypotheses are supported on 6/6 targets, but the
mechanism is not the one the hypotheses imply. Best-of-N and hypervolume do
not shift the reward distribution upward — **they make it worse on average and
buy a heavier upper tail with the difference.** And most of what looks like a
*multi-objective* benefit in research question 2 is reproduced by a
single-objective method that never sees the second property at all.

---

## 1. Validation of the pipeline

Recomputing the published headline numbers from the exported distributions
reproduces `results/cross_enzyme/method_metrics.csv` **to float64 round-off**
(max |Δ| ≈ 1.1e-16) on `bon10_mean`, `hv10_mean`, `mean_activity_norm` and
`joint_entropy_nats`, for all 30 (target, method) cells. The single exception
is the OXDA hypervolume cell, where the published aggregate pools 8 seeds and
this analysis reports the matched 3 (Δ = 5.0e-4); that is a seed-set
difference, not a disagreement, and is recorded as such.

Two artifact problems were found and are described in `README.md` §6: the
second property is **mislabelled `expression`** in every
`mutation_distribution.csv` (it is `abundance` on four targets and
`dasatinib_binding` on SRC — values correct, column name wrong), and
`final_metrics.json`'s `expected_max_activity_*` keys are in **raw predictor
units**, not normalized ones (OXDA pretrained: 1.00491 raw vs 0.71745
normalized). Mixing those two scales is an easy error; the normalized values
live in `method_metrics.csv`.

---

## 2. Research question 1 — Best-of-N vs mean reward

### 2.1 The improvement is entirely a tail effect, paid for out of the mean

`E[max_{i≤N} A_i]` at `N = 1` *is* the mean, so the budget curve decomposes the
advantage: the gain at `N=1` is the mean shift, and everything above it is tail.

| target | Δmean (N=1) | ΔE[max@10] | ΔE[max@100] | tail@10 | tail@100 |
|---|---|---|---|---|---|
| OXDA_RHOTO | **−0.02449** | +0.01979 | +0.01331 | +0.04428 | +0.03780 |
| CP2C9_HUMAN | **−0.00874** | +0.02152 | +0.01582 | +0.03026 | +0.02455 |
| HXK4_HUMAN | **−0.01626** | +0.02313 | +0.03119 | +0.03939 | +0.04745 |
| PTEN_HUMAN | **−0.00183** | +0.03235 | +0.02008 | +0.03418 | +0.02191 |
| VKOR1_HUMAN | **−0.03344** | +0.01901 | +0.02877 | +0.05245 | +0.06221 |
| SRC_HUMAN | **−0.00439** | +0.03263 | +0.02291 | +0.03701 | +0.02730 |

(Δ = best-of-N − mean reward, matched-seed means. tail@N = ΔE[max@N] − Δmean.)

**Δmean is negative on 6/6 targets.** Best-of-N post-training produces a
*lower* expected reward than mean-reward post-training — the objective
mean-reward training directly optimizes — and still wins at every screening
budget `N ≥ 2`. The tail term exceeds the total advantage on every target,
i.e. the tail effect more than pays for a negative mean shift.

This is the behaviour the objective should produce, and it is what the
experiment was built to test, but it is **not** "a more favourable upper tail"
layered on top of an equal or better mean. It is a trade.

### 2.2 The CCDFs cross — there is no stochastic dominance

If best-of-N simply shifted the distribution up, its CCDF would lie above
mean-reward's everywhere. It does not:

| target | fraction of thresholds where CCDF_BoN ≥ CCDF_mean | largest deficit (at `a`) | largest surplus (at `a`) |
|---|---|---|---|
| OXDA_RHOTO | 0.41 | −0.146 (a=0.47) | +0.081 (a=0.70) |
| CP2C9_HUMAN | 0.29 | −0.081 (a=0.59) | +0.091 (a=0.79) |
| HXK4_HUMAN | 0.43 | −0.115 (a=0.46) | +0.090 (a=0.66) |
| PTEN_HUMAN | 0.30 | −0.072 (a=0.57) | +0.145 (a=0.81) |
| VKOR1_HUMAN | 0.32 | −0.150 (a=0.58) | +0.078 (a=0.73) |
| SRC_HUMAN | 0.44 | −0.070 (a=0.47) | +0.094 (a=0.66) |

On every target the best-of-N CCDF sits **below** mean-reward's through the
middle of the reward range and **above** it in the upper tail, with a single
crossing. Mass is relocated from the middle of the distribution to the right
tail. Best-of-N is worse than mean-reward at producing a merely good variant
and better at producing an excellent one.

Quantiles say the same thing (OXDA, matched-seed means): median 0.578 vs
0.587 (worse), q0.90 0.747 vs 0.723 (better), q0.99 0.864 vs 0.829 (better),
and standard deviation 0.158 vs 0.112 — higher on 6/6 targets.

### 2.3 The gain is *not* increased concentration

The obvious alternative explanation — that best-of-N merely sharpens the
distribution, equivalent to a lower sampling temperature or a larger η — is
**contradicted**. Best-of-N has *higher* entropy and a *larger* effective
support than mean reward on 5 of 6 targets:

| target | entropy, mean reward | entropy, best-of-N | eff. support, mean | eff. support, BoN |
|---|---|---|---|---|
| OXDA_RHOTO | 6.335 | **6.492** | 564 | **660** |
| CP2C9_HUMAN | 6.780 | **6.946** | 880 | **1039** |
| HXK4_HUMAN | 6.859 | **6.907** | 958 | **1000** |
| PTEN_HUMAN | 6.733 | 6.723 | 844 | 833 |
| VKOR1_HUMAN | 5.518 | **5.587** | 249 | **267** |
| SRC_HUMAN | 7.107 | **7.216** | 1226 | **1361** |

PTEN is effectively tied (Δ = −0.010 nats). Total-variation distance from the
pretrained model is also comparable or *smaller* for best-of-N on 4/6 targets
(OXDA 0.685 vs 0.709), so it is not simply travelling further from the
initialisation either. Best-of-N is the more diverse distribution *and* the
one with the better tail — concentration does not explain the result.

### 2.4 The frozen position prior is the binding constraint

`generator.sample` draws the mutated position uniformly over `0..L-1` and that
prior never changes during training, so post-training can only reshape
`p(aa | position)`. Putting all conditional mass on the best amino acid at
every position therefore first-order stochastically dominates every reachable
distribution, and so maximizes `E[max_{i≤N} A_i]` at **every** `N`. That is an
exact ceiling. Scaling `E[max@10]` so pretrained = 0 and ceiling = 1:

| target | mean reward | best-of-N | scalarized | hypervolume | ceiling `E[max@10]` |
|---|---|---|---|---|---|
| OXDA_RHOTO | 0.55 | **0.84** | 0.55 | 0.82 | 0.78506 |
| CP2C9_HUMAN | 0.38 | **0.85** | 0.35 | 0.79 | 0.87556 |
| HXK4_HUMAN | 0.44 | **0.82** | 0.44 | 0.80 | 0.73311 |
| PTEN_HUMAN | 0.39 | **0.86** | 0.36 | 0.75 | 0.90497 |
| VKOR1_HUMAN | 0.61 | **0.92** | 0.70 | 0.89 | 0.83263 |
| SRC_HUMAN | 0.28 | **0.71** | 0.31 | 0.67 | 0.76284 |

Best-of-N captures **71–92%** of all reachable headroom; mean reward captures
28–61%. Two consequences for the manuscript:

1. **The objective is close to saturating what this generator class can do.**
   At most 8–29% of the reachable gain is left for any better single-objective
   method at `N=10`. Reporting a new objective's margin without this
   denominator will overstate how much room remains.
2. **The uniform position prior, not the objective, is the dominant
   limitation.** The whole reachable band on OXDA is `E[max@10] ∈ [0.518,
   0.785]` while the candidate space's best variant scores 1.0. Nine of ten
   draws land at positions whose best substitution is mediocre. Letting the
   position distribution adapt is a far larger lever than refining the reward
   weighting, and it is untested here.

**Verdict on hypothesis A: supported on 6/6 targets, mechanism revised.** The
upper tail does improve, consistently and well beyond seed noise, but via a
mean-for-tail trade with a single CCDF crossing, not a distributional shift,
and not by concentrating the distribution.

---

## 3. Research question 2 — hypervolume vs scalarization

### 3.1 Same signature: a tail effect, not a location shift

| target | ΔE[HV@1] | ΔE[HV@10] | ΔE[HV@100] | tail@10 |
|---|---|---|---|---|
| OXDA_RHOTO | **−0.01233** | +0.02035 | +0.01585 | +0.03269 |
| CP2C9_HUMAN | **−0.00657** | +0.03096 | +0.02790 | +0.03753 |
| HXK4_HUMAN | **−0.00091** | +0.03223 | +0.03108 | +0.03314 |
| PTEN_HUMAN | +0.00527 | +0.04883 | +0.03271 | +0.04356 |
| VKOR1_HUMAN | **−0.03035** | +0.02008 | +0.00804 | +0.05043 |
| SRC_HUMAN | +0.00205 | +0.04126 | +0.04807 | +0.03921 |

(Δ = hypervolume − scalarization.) Negative or negligible at `N=1` on 4/6
targets, decisively positive from `N=2` on all six. The single-draw expected
hypervolume — the "average quality" reading — is *not* what hypervolume
training improves.

### 3.2 Coverage of the objective plane

Scalarization with fixed 0.5/0.5 weights optimizes only the sum direction
`(a+b)/2`, and it visibly compresses the orthogonal trade-off direction
`(a−b)/2` relative to the pretrained model on 5/6 targets. Hypervolume keeps
or expands it on 6/6:

| target | diff-axis sd: pretrained → scalarized → hypervolume | eff. occupied bins: pre → scal → HV | mass both > q0.90: pre → scal → HV |
|---|---|---|---|
| OXDA_RHOTO | 0.0659 → 0.0596 → **0.0698** | 240 → 139 → **189** | 0.057 → 0.105 → **0.140** |
| CP2C9_HUMAN | 0.0392 → 0.0383 → **0.0427** | 205 → 148 → **192** | 0.129 → 0.191 → **0.241** |
| HXK4_HUMAN | 0.0730 → 0.0659 → **0.0754** | 305 → 172 → **227** | 0.040 → 0.078 → **0.126** |
| PTEN_HUMAN | 0.0707 → 0.0716 → **0.0840** | 345 → 211 → **257** | 0.033 → 0.073 → **0.106** |
| VKOR1_HUMAN | 0.0571 → 0.0511 → **0.0590** | 257 → 109 → **140** | 0.090 → 0.216 → **0.252** |
| SRC_HUMAN | 0.0248 → 0.0230 → **0.0262** | 113 → 88 → **114** | 0.109 → 0.180 → **0.248** |

Hypervolume also preserves the pretrained correlation between the two
properties while scalarization erodes it on 6/6 (OXDA 0.425 → 0.283 under
scalarization, 0.423 under hypervolume). Both post-trainings concentrate
relative to the pretrained model — every method occupies fewer bins than
pretrained — but **scalarization concentrates roughly twice as hard**, and
preferentially along the one direction its weights reward.

**The Pareto frontier is the wrong instrument here, and is reported only to
say so.** The exact non-dominated set of the shared candidate space is
degenerate: 2 candidates of 6,916 on OXDA, 1 of 3,097 on VKOR1, 9 of 8,835 on
HXK4 — a single variant very nearly dominates the whole space. Learned mass on
it is ≤0.016 for every method on every target and does not separate them. The
coverage conclusions rest on the binned occupancy and the trade-off-axis
spread, which are well defined; `mass_on_pareto_front` is exported for
completeness, not used as evidence.

### 3.3 The important negative result: most of this is not multi-objective

Best-of-N is a **single-objective** method. It optimizes activity alone and
never observes the second property. It should be a null control for research
question 2. It is not:

| target | E[HV@10]: pretrained | mean | scalarized | **best-of-N** | hypervolume | share of the HV−scal gap already reached by BoN |
|---|---|---|---|---|---|---|
| OXDA_RHOTO | 0.4510 | 0.4851 | 0.4892 | **0.4984** | 0.5096 | 45% |
| CP2C9_HUMAN | 0.6869 | 0.7103 | 0.7132 | **0.7366** | 0.7442 | 75% |
| HXK4_HUMAN | 0.5229 | 0.5611 | 0.5682 | **0.5789** | 0.6004 | 34% |
| PTEN_HUMAN | 0.6491 | 0.6811 | 0.7026 | **0.7130** | 0.7515 | 21% |
| VKOR1_HUMAN | 0.5771 | 0.6339 | 0.6506 | **0.6604** | 0.6707 | 49% |
| SRC_HUMAN | 0.4800 | 0.5062 | 0.5112 | **0.5479** | 0.5525 | 89% |

A method that is blind to the second property recovers **21–89% (median ≈47%)**
of hypervolume's advantage over scalarization on hypervolume's own metric. The
same holds for coverage: best-of-N's effective-bin count and diff-axis spread
track hypervolume's closely and beat scalarization's on 6/6 (OXDA: 188 bins vs
hypervolume's 189 and scalarization's 139).

So the comparison that the manuscript frames as *multi-objective vs
scalarized* is substantially a comparison of **tail-seeking vs mean-seeking**.
Most of the gap is explained by the fact that hypervolume, like best-of-N, is a
function of a *set* of draws and therefore rewards spread, while equal-weight
scalarization — like mean reward — is linear in a single draw and rewards
location. The 0.5/0.5 scalarization baseline is weak not mainly because it is
scalarized but because it is pointwise.

**What is genuinely multi-objective, and survives the control:** hypervolume
still beats best-of-N on `E[HV@10]` on **6/6** targets (margins +0.005 to
+0.039), and on joint high-quality mass on 6/6. Symmetrically, best-of-N beats
hypervolume on `E[max activity@10]` on **6/6** (margins +0.002 to +0.008).
Each objective wins on its own metric on every target — so the objectives are
not interchangeable, and optimizing the one you intend to report does matter.
But the effect specific to multi-objective structure is roughly half the
headline gap, not all of it.

**Verdict on hypothesis B: supported on 6/6 targets, but substantially
over-attributed.** Hypervolume does capture complementary trade-offs better
than a fixed 0.5/0.5 scalarization. Roughly half of that advantage, however, is
generic tail-seeking available from a single-objective objective, and the
reported comparison does not isolate the multi-objective contribution.

---

## 4. Consistency across targets, and seed dependence

**Consistent on all six targets** (no exceptions): negative-or-negligible mean
shift with positive budget gain for both comparisons; single CCDF crossing;
higher standard deviation for the distributional objectives; best-of-N and
hypervolume beating mean reward and scalarization at `N ≥ 2`; hypervolume >
best-of-N on `E[HV@10]`; best-of-N > hypervolume on `E[max@10]`; hypervolume >
scalarization on coverage; degenerate candidate-space Pareto front.

**Consistent on 5 of 6**: higher entropy for best-of-N than mean reward (PTEN
tied at −0.010 nats); scalarization compressing the trade-off axis below
pretrained (PTEN marginally above, 0.0716 vs 0.0707).

**Nothing here depends on a single seed.** Every per-seed comparison at `N=10`
goes the same way for all three matched seeds on all six targets, for both
best-of-N > mean reward and hypervolume > scalarization — 36/36 pairwise
seed-level comparisons. Seed spreads are 0.001–0.013 against margins of
0.019–0.049, i.e. margins are 3–15× the spread. OXDA's eight hypervolume seeds
give `E[HV@10] = 0.50995 ± 0.00175`, and the matched-3 subset (0.50955) sits
within that; using 8 seeds instead of 3 changes the number by 4e-4 and no
conclusion.

The one quantity that *is* seed-sensitive in sign is the mean shift on the two
targets where it is near zero: PTEN (−0.00183) and SRC (−0.00439) for
best-of-N, and PTEN (+0.00527) and SRC (+0.00205) for hypervolume at `N=1`.
Those magnitudes are comparable to the 0.0025 CUDA-nondeterminism floor
documented for this repository, so **"the mean decreases" should be claimed as
a 6/6 pattern but as individually significant only on OXDA, HXK4, VKOR1 and
CP2C9.**

---

## 5. Confounds and alternative explanations

### 5.1 The η mismatch does not explain the hypervolume result

The transferred protocol uses η = 100 for mean reward, best-of-N and
scalarization but η = 60 for hypervolume. Research question 1 is unconfounded
(both arms at η = 100); research question 2 is not. The development target
also has eight hypervolume runs at η = 100, which makes the matched comparison
possible (`tables/confound_eta.csv`, OXDA):

| arm | n | E[HV@10] | sd | E[max@10] | eff. bins | mass both > q0.90 |
|---|---|---|---|---|---|---|
| pretrained | 1 | 0.45101 | — | 0.71745 | 240.2 | 0.0573 |
| mean reward, η=100 | 3 | 0.48514 | 0.00019 | 0.75460 | 144.6 | 0.0923 |
| scalarized, η=100 | 3 | 0.48919 | 0.00036 | 0.75456 | 138.5 | 0.1051 |
| best-of-N, η=100 | 3 | 0.49844 | 0.00213 | 0.77439 | 187.7 | 0.1328 |
| **hypervolume, η=60** | 3 | **0.50955** | 0.00289 | 0.77285 | 189.4 | 0.1398 |
| **hypervolume, η=100** | 3 | **0.50973** | 0.00056 | 0.77298 | 188.4 | 0.1411 |

The two hypervolume settings are indistinguishable: ΔE[HV@10] = 1.8e-4 between
them, an order of magnitude below the seed standard deviation (0.0029), and
their coverage statistics agree to within 1%. The hypervolume-minus-scalarization
margin is **+0.02035 at η = 60 and +0.02054 at η = 100** (+0.02076 and +0.02091
using all eight hypervolume seeds). **The confound is ruled out on the
development target**, and η should be regarded as saturated in this range
rather than as a tuning advantage. It remains formally untested on the other
five targets, where no η-matched hypervolume arm exists and none was trained
for this analysis.

**Alternative explanations considered.**

| explanation | verdict |
|---|---|
| Best-of-N just sharpens the distribution (equivalent to lower temperature / higher η) | **Contradicted** — best-of-N has higher entropy and larger effective support than mean reward on 5/6 targets, and equal or smaller TV distance from pretrained on 4/6. |
| Best-of-N just moves further from the pretrained model | **Contradicted** — TV distance is comparable or smaller on 4/6. |
| The improvement is a uniform upward shift of the reward distribution | **Contradicted** — the mean *falls* on 6/6 and the CCDFs cross once. |
| Hypervolume's advantage is specifically multi-objective | **Partly contradicted** — a single-objective control recovers a median 47% of it. |
| Hypervolume's advantage is an η artifact (η=60 vs 100) | **Contradicted on OXDA** (§5.1): η=60 and η=100 hypervolume differ by 1.8e-4, well inside seed noise. Untested on the other five targets. |
| The methods differ because they faced different candidate spaces or normalizations | **Excluded by construction** — a sha256 fingerprint over the candidate set and its normalized rewards is identical across all methods within each target (`provenance.json`). |
| The gains are predictor artifacts rather than real improvements | **Not testable here, and not claimed.** All rewards are frozen-predictor scores (ρ = 0.41–0.88 on unseen variants; OXDA, the illustrative target, is second-weakest at 0.55). Comparisons between methods are valid — same predictor, same support, same normalization — but no result here is evidence about biology. |

---

## 6. Which figure for the main manuscript

**Recommendation: `figure_C_main`.** The evidence says the story is a
*decomposition*, not a level comparison, so the panels were chosen to carry
the four claims that survived scrutiny — and panel (d) deliberately carries the
negative one.

- **(a) Reward CCDF (OXDA), linear axes.** The crossing is the single most
  informative object in the analysis: one glance shows mass leaving the middle
  and arriving in the tail. **This panel was initially drawn with a log `y`
  axis and that was wrong** — the crossing sits at `Pr ≈ 0.8`, which a log axis
  compresses into an invisible sliver, so the figure hid the very thing it
  existed to show. Linear `y` makes the crossing plain; the far tail is panel
  (b)'s job. A histogram also hides the crossing, and a bar chart of `E[max@10]`
  hides the mechanism entirely.
- **(b) Best-of-N minus mean reward vs budget, all six targets.** Because
  `N=1` *is* the mean, a curve that starts below zero and rises is direct
  evidence of the mean-for-tail trade, and all six targets at once establish
  that the pattern is not OXDA-specific. No substitute.
- **(c) Hypervolume minus scalarization vs budget**, drawn with exactly the
  same construction as (b) — the parallel is the argument: both comparisons
  have the same signature, which is what motivates the control in (d). Shares
  (b)'s target colours.
- **(d) A single-objective control on the hypervolume metric.** Best-of-N never
  sees the second property, yet it recovers 21–89% of hypervolume's advantage
  over scalarization. This is the most important thing the analysis found that
  the current manuscript framing would miss, so it belongs in the main figure
  rather than an appendix. Plotted as gain over pretrained so the bars start at
  a true zero.

**What I would not put in the main text: `figure_B_joint_panels`.** The mass
spans several decades, so it needs a log colour scale to show anything, and
once log-scaled readers reliably over-read small differences in the sparse
tail. It is honest and useful as supplementary material (`figure_S3` extends it
to all six targets), but the coverage claim is carried more safely by the
numbers in `joint_summary.csv`.

`figure_A_reward_distribution` is the cleaner teaching figure for RQ1 alone, if
RQ1 gets its own figure. Of the supplements, **`figure_S2`** (budget curves
against the reachable ceiling, all six targets) is the most valuable, because
the ceiling reframes every margin in the paper; **`figure_S4`** (the CCDF
difference on all six targets) is the crispest single piece of evidence that
the crossing is universal.

---

## 7. What should change in the manuscript

1. Describe the best-of-N effect as a **mean-for-tail trade with a single CCDF
   crossing**, and report Δmean alongside ΔE[max@N]. Presenting only `E[max@10]`
   is accurate but obscures that the expected reward goes *down*.
2. Report the **reachable ceiling**. Best-of-N already captures 71–92% of it,
   which both strengthens the result and bounds what any further objective
   engineering can deliver for this generator class.
3. Add **best-of-N as a control arm in the RQ2 table.** Its omission is what
   lets a largely tail-seeking effect read as a multi-objective one. The
   honest claim is "hypervolume > best-of-N > scalarization on `E[HV]`, 6/6".
4. Name the **frozen uniform position prior** as the dominant structural
   limitation, and say that adapting it is untested.
5. Either re-run hypervolume at η = 100 on the five evaluation targets, or
   state the η mismatch in the RQ2 table caption and cite the OXDA matched
   check.
6. Fix the `expression` column name in `evaluate.export_distribution`, which is
   wrong on five of six targets.
