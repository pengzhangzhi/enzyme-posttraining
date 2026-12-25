# Experiment F — Understanding experimental mean reward transfer

**Status:** complete. Retrospective only: no training job launched, no checkpoint
modified, no candidate generated, no GPU used.
**Reference commit:** `1e29f19` (Experiment E).
**Target:** OXDA_RHOTO. **Evaluation population:** fold-0 test, n = 1278 — the only
population independent of the reward predictor the generators optimised.
**Verification:** `results/experimental_mean_analysis/verify.py` → 49 passed, 0 failed.

Every reward in this repository is a frozen predictor score. **No biological
improvement is claimed anywhere below.** "Measured" means a published
ProteinGym / Vanella et al. 2023 DMS value, used retrospectively as ground truth
for the predictor — not a new experiment.

---

## Executive summary

**1. Where does the observed experimental mean improvement come from?**

Overwhelmingly from **removing probability mass from poor variants**, not from
concentrating it on exceptional ones. For the mean-reward objective, which has
the largest measured gain (+0.0196 over the pretrained model), the bottom two
measured-activity quintiles contribute **+0.0175, or 89.3% of the total**, while
the top quintile contributes **+0.0022, or 11.3%**. Across all 322 frozen runs
the bottom two quintiles contribute **61%** of the mean gain and the top quintile
**13%**.

The mechanism is visible in the raw masses: mean-reward post-training moves the
bottom quintile from 0.158 to **0.069** — it more than halves the chance of
proposing a variant in the worst fifth of the measured population — while the
top quintile rises only from 0.262 to 0.306.

This is an exact identity, not a model fit. The mean is linear in the proposal
distribution, so its change decomposes exactly over any partition, and the
region terms sum to the total to 1.2e-16.

**2. How reliable is coarse versus fine-grained ranking?**

The gap is large. Asked to order a variant from the bottom measured quintile
against one from the top, the predictor is right **89.7%** of the time. Asked to
order two variants from *adjacent* quintiles, **62.3%**. Asked to rank *within* a
quintile, the mean Spearman is **+0.115**, against a global Spearman of +0.551;
9 of 10 within-decile correlations have confidence intervals containing zero.

The same pattern holds whether groups are defined by measured activity or by
predicted score (0.893 and 0.626 respectively), so it is not an artifact of
conditioning on the noisy variable.

**3. Is there statistically meaningful evidence of saturation?**

Yes, and it survives the correct null. Mean measured activity rises
monotonically across predicted-score deciles 1 → 9 (0.115 → 0.302) and then
stops: decile 10 − decile 9 = **+0.007, 95% CI [−0.022, +0.036]** — flat within
sampling variability. Because conditioning on a decile restricts range, *some*
flattening is automatic, so the observed profile is compared against a
Gaussian-copula null matched to the same global Spearman and rank-mapped onto
the measured margin. The null expects **+0.064**; the observation is **3.5 SD
below it**. The flattening is therefore specific to the top of the predicted
range, not an arithmetic consequence of imperfect correlation.

The nuance that stops this from being "the top decile is noise": within the top
30% by predicted score, Spearman is **+0.150, CI [+0.054, +0.251], permutation
p = 0.004**. Weak, less than half the null's +0.307 — but not zero.

**4. Which findings are supported, inconclusive, or contradicted?**

*Supported.* Improvement comes mostly from the bottom (F1). Coarse
discrimination is reliable while fine-grained ranking is not (F3). Saturation at
the top of the predicted range is real and beyond the tail-neutral null (F2).
Predicted and measured *mean* changes are strongly associated: Spearman
**+0.741**, cluster CI **[+0.660, +0.799]** over 86 configuration families (F4).

*Inconclusive.* Whether any objective or algorithm transfers better: the
by-group Spearmans span +0.52 to +0.85 but every interval overlaps every other.
Whether residual top-tercile signal (+0.150) is enough to support selection at
realistic budgets — F4 cannot answer it and Experiment E found the transfer gone
by N = 10.

*Contradicted / qualified.* The clean form of the hypothesis — "the predictor
cannot tell good from bad at the top at all" — is not supported; it retains
real, weak signal there. And the mechanism is not uniform across objectives:
hypervolume gets **36.4%** of its gain from the top quintile and 37.3% from the
bottom two, roughly balanced, against 89.3%/11.3% for mean reward. The headline
is a property of how most objectives behave, not a law.

*Negative result worth stating.* **20.5%** of the 322 frozen runs improve the
predicted mean and *worsen* the measured mean. The association in F4 is strong
but it is not a guarantee for any individual run.

**5. What limitations prevent stronger conclusions?**

The decisive one is methodological: **observation classes B and D coincide**.
The only population independent of the fold-0 reward predictor is the fold-0
test set, which Experiment D already reported on. There is no untouched
confirmatory split in these artifacts, so every analysis here is labelled
exploratory, in every exported row. Further: one target, one predictor, one
fold; identical measurements across all 322 runs, so across-run intervals do not
cover measurement uncertainty; 15–24% measurement coverage, so every
experimental number is conditional on a draw landing in the measured set;
quintile boundaries are a choice, not an estimated changepoint.

**The insight this supports, stated at the strength the evidence allows:** for
this reward model on this target, *the predictor is substantially more reliable
at identifying failures than at identifying exceptional outcomes, and the
measured gain from post-training is correspondingly a failure-avoidance effect
rather than a discovery effect.* Whether that generalises to other predictors or
targets is not tested here.

---

## 1. Design

Everything is read from artifacts that existed at `1e29f19`. The run set is the
same 322 OXDA fold-0 runs Experiment E used, selected by the identical filter
(`verify.py` asserts the two sets are equal).

Four discovery objectives have a **seed-matched triple at exactly the same
setting** — η = 100, 500 steps, lr = 1e-5, affine RWR, seeds {42, 43, 44} — so
Table 1 compares objectives with every other knob held fixed. Experiment D's
table only had matched triples for two of them; this is a strict superset and
reproduces its shared rows (pretrained 0.2286, mean-reward 0.2482, uniform
0.2080).

`preference_best_of_n` has only one seed at that setting and is reported in the
all-runs analyses but not as a Table 1 row.

### The analytical core

The experimental mean is **linear** in the proposal distribution. Writing `q` for
the pretrained law and `p` for a post-trained law, both restricted to the
evaluation population and renormalised, `v` for normalised measured activity,
and `{r}` for any partition of the candidate space:

```
mean(p) - mean(q) = Σ_i (p_i - q_i) v_i = Σ_r [ Σ_{i∈r} (p_i - q_i) v_i ]      (F1.1)
```

exactly — no approximation, no interpolation, no Monte Carlo, because the
candidate space is the 6916 enumerable single mutants and every law is a complete
categorical over it. (Contrast Experiment E5, where the Best@N gap needed a
functional derivative because `E[max]` is *not* linear in `p`.)

**Decomposition convention.** (F1.1) is exact but not interpretable: mass is
conserved, so draining the bottom quintile — the mechanism in question — shows
up as a *negative* term purely because mass left. The reported decomposition is
therefore centred on the reference mean `v̄`:

```
mean(p) - mean(q) = Σ_r [ d_r (v̄_r - v̄) + W_r ],   W_r = Σ_{i∈r}(p_i - q_i)(v_i - v̄_r)   (F1.2)
```

which is identical in total (because `Σ_r d_r = 0`) and in which removing mass
from a below-average region and adding it to an above-average region *both*
contribute positively. `W_r`, the within-region reshuffling term, is reported
separately because neither mechanism in the research question accounts for it.

Both identities are verified to < 1e-15 for all 324 laws.

---

## 2. F1 — where the improvement comes from

**Table 1. Experimental reward distribution** (held-out fold-0 test, n = 1278;
probability mass per fixed measured-activity quintile; three seeds averaged)

| Method | Bottom 20% | 20–40% | 40–60% | 60–80% | Top 20% | Mean |
|---|---|---|---|---|---|---|
| Uniform draw | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.208 |
| Pretrained | 0.158 | 0.155 | 0.199 | 0.227 | 0.262 | 0.229 |
| Mean reward | **0.069** | 0.118 | 0.246 | 0.261 | 0.306 | **0.248** |
| Best-of-N | 0.147 | 0.130 | 0.197 | 0.255 | 0.271 | 0.237 |
| Scalarization | 0.097 | 0.129 | 0.211 | 0.264 | 0.299 | 0.246 |
| Hypervolume | 0.137 | 0.142 | 0.193 | 0.245 | 0.284 | 0.239 |

Boundaries are quintiles of the evaluation population, fixed once and shared by
every method, so the uniform row is 0.200 by construction — which `verify.py`
checks, and which makes every other row readable as a departure from uniform.

**Decomposition (F1.2), contribution to the change in experimental mean:**

| Method | total Δ | bottom two quintiles | top quintile | within-region |
|---|---|---|---|---|
| Mean reward | +0.0196 | **+0.0175 (89.3%)** | +0.0022 (11.3%) | −0.0055 |
| Scalarization | +0.0176 | +0.0115 (65.1%) | +0.0046 (25.9%) | −0.0022 |
| Hypervolume | +0.0107 | +0.0040 (37.3%) | +0.0039 (36.4%) | +0.0012 |
| Best-of-N | +0.0080 | +0.0040 (49.7%) | +0.0007 (8.7%) | +0.0010 |
| **All 322 runs** | +0.0091 | **+0.0056 (60.9%)** | +0.0012 (13.0%) | −0.0006 |

245 of 322 runs (76.1%) raise the experimental mean above the pretrained model.
The bottom quintile's contribution is positive in 76.1% of runs; the top
quintile's in 59.0%.

Figure A. The three panels are mass per quintile, change in mass, and
contribution to the change in mean.

---

## 3. F2 — predictor reliability across score regions

By decile of predicted activity score, held-out split (full table with SDs,
counts and CIs in `tables/decile_reliability.csv`):

| decile | n | mean measured | 95% CI | within-decile ρ | tail-neutral null mean |
|---|---|---|---|---|---|
| 1 | 128 | 0.115 | [0.103, 0.128] | +0.020 | 0.099 |
| 5 | 128 | 0.195 | [0.178, 0.213] | +0.125 | 0.193 |
| 8 | 128 | 0.272 | [0.250, 0.294] | −0.009 | 0.252 |
| 9 | 128 | 0.302 | [0.283, 0.324] | +0.075 | 0.283 |
| 10 | 128 | **0.310** | [0.288, 0.330] | +0.031 | **0.346** |

Three tests of the saturation:

| test | observed | 95% CI | null | z vs null |
|---|---|---|---|---|
| decile 10 − decile 9 | +0.007 | [−0.022, +0.036] | +0.064 | **−3.47** |
| decile 10 − decile 8 | +0.038 | [+0.007, +0.069] | +0.094 | **−3.66** |
| decile 9 − decile 8 | +0.031 | [−0.000, +0.061] | +0.030 | +0.02 |
| top-30% Spearman | +0.150 | [+0.054, +0.251] | +0.307 | −3.48 |

Read together: the profile is still rising at decile 9 (the 9 − 8 step is
exactly what the null expects, z = +0.02) and stops at decile 10. The negative
control confirms the measurement is working — shuffling the predictions collapses
the decile-mean range from 0.247 to 0.034.

On the contaminated all-measured split (n = 6387) the top deciles still separate
(+0.038, CI [+0.026, +0.050]), but they are 9 SD below that split's own null —
so the saturation is not an artifact of the held-out set's smaller sample,
though its *apparent completeness* there partly is.

Figure B.

---

## 4. F3 — coarse versus fine discrimination

Concordance `AUC(i,j) = P(predictor ranks a member of j above a member of i)`,
computed exactly over all `n_i × n_j` pairs by the Mann-Whitney identity, with
ties at 0.5. Held-out split, groups by **measured** quintile:

|  | Bottom 20% | 20–40% | 40–60% | 60–80% | Top 20% |
|---|---|---|---|---|---|
| **Bottom 20%** | — | 0.611 | 0.748 | 0.829 | **0.897** |
| **20–40%** | 0.389 | — | 0.640 | 0.747 | 0.831 |
| **40–60%** | 0.252 | 0.360 | — | 0.632 | 0.741 |
| **60–80%** | 0.171 | 0.253 | 0.368 | — | 0.609 |
| **Top 20%** | 0.103 | 0.169 | 0.259 | 0.391 | — |

(The matrix is exactly antisymmetric, `AUC(i,j) + AUC(j,i) = 1`, verified to
0.0; the lower triangle is shown for readability, not as independent evidence.)

| scope | measured-quintile grouping | predicted-quintile grouping |
|---|---|---|
| adjacent quintiles | 0.623 [0.611, 0.635] | 0.626 [0.612, 0.638] |
| two or more apart | 0.799 [0.778, 0.820] | 0.801 [0.780, 0.821] |
| bottom vs top | 0.897 [0.870, 0.922] | 0.893 [0.864, 0.919] |
| mean within-quintile ρ | +0.115 | +0.089 |

CIs resample **variants within each group**, never pairs: each variant appears in
hundreds of pairs, so a pair bootstrap would be badly anticonservative.

The two conditionings agree to within 0.005 at every scope — a negative result
that matters, because it rules out the obvious objection that the pattern is an
artifact of grouping on the noisy variable.

Against the tail-neutral null, coarse discrimination is **exactly as good as a
well-behaved predictor with the same global correlation** (bottom-vs-top z =
−0.46, adjacent z = −1.03). So the finding is not "coarse discrimination is
unusually good" — it is that the predictor's known global correlation already
buys reliable coarse separation, and buys nothing at the resolution a Best-of-N
screen actually needs.

Figure C.

---

## 5. F4 — consistency of transfer

Across 322 runs in **86 configuration families** (held-out split):

| quantity | value |
|---|---|
| Spearman(Δ predicted mean, Δ measured mean) | **+0.741**, cluster CI [+0.660, +0.799] |
| Pearson | +0.745, cluster CI [+0.670, +0.798] |
| naive per-run CI (shown for contrast) | [+0.686, +0.784] |
| mean Δ predicted / Δ measured | +0.045 / +0.009 |
| both improve | 0.758 |
| **predicted up, measured down** | **0.205** |
| predicted down, measured up | 0.003 |
| both worsen | 0.034 |

The cluster CI is 43% wider than the naive one. That difference is the cost of
treating seed replicates as independent experiments, and it is why the naive
interval is reported only as a contrast.

By objective and by algorithm (held-out, cluster CIs):

| group | n runs | families | Spearman | CI | Δ pred | Δ meas |
|---|---|---|---|---|---|---|
| best_of_n | 87 | 24 | +0.670 | [+0.526, +0.768] | +0.029 | +0.004 |
| hypervolume | 95 | 24 | +0.559 | [+0.405, +0.729] | +0.038 | +0.005 |
| mean_activity | 64 | 16 | +0.523 | [+0.248, +0.698] | +0.060 | +0.016 |
| scalarized | 61 | 14 | +0.628 | [+0.331, +0.811] | +0.064 | +0.018 |
| preference_best_of_n | 14 | 7 | +0.174 | [−0.758, +0.765] | +0.041 | +0.001 |
| affine_rwr | 135 | 54 | +0.621 | [+0.473, +0.737] | +0.040 | +0.006 |
| dpo | 44 | 8 | +0.679 | [+0.301, +0.807] | +0.051 | +0.016 |
| grpo | 56 | 8 | +0.814 | [+0.481, +0.881] | +0.052 | +0.010 |
| reinforce | 43 | 8 | +0.848 | [+0.591, +0.910] | +0.052 | +0.011 |
| rejection | 44 | 8 | +0.744 | [+0.621, +0.857] | +0.038 | +0.008 |

Every interval overlaps every other. **No objective or algorithm is shown to
transfer better than another.**

On the contaminated all-measured split the same correlation is +0.963 and only
0.0% of runs improve the prediction while worsening the measurement — a
calibration of how much the held-out requirement matters, and the reason
`all_measured` rows are never the headline.

Figure D.

---

## 6. Relation to Experiments D and E

F4's +0.741 is numerically identical to Experiment E's transfer Spearman at
N = 1, because **Best@1 is the mean** — `verify.py` confirms the two exports
agree to 6.5e-15 across all 322 runs. F is the mechanism behind E's single
budget point where transfer is strong; E showed the association is gone by
N = 10.

Those two facts fit together through F2 and F3. The mean is a *global* functional
of the proposal law, and the predictor's reliable coarse discrimination is
exactly what moves it. Best@N at N ≥ 10 depends only on the upper tail — the
region where F2 finds saturation and F3 finds within-quintile Spearman of
+0.115. A predictor that separates failures from successes but cannot order
successes among themselves is precisely a predictor that raises the mean and not
the maximum.

This is an account that fits the observations, not a demonstrated cause. Nothing
here establishes that the saturation *produces* E's budget decay; both are
measured on the same fold-0 artifacts.

---

## 7. Deliverables

```
EXPERIMENT_F.md                                  this file
results/experimental_mean_analysis/
    README.md                                    how to rebuild, and what each table holds
    provenance.json                              inputs (sha256), tables, figures, scripts, limitations
    verify.py                                    49 independent checks
    scripts/   common_f.py f0_run_profiles.py f1_distribution.py
               f2_reliability.py f3_concordance.py f4_transfer.py
               figures_f.py provenance_f.py
    tables/    run_summary.csv run_region_profile.csv
               experimental_distribution.csv mean_decomposition.csv
               region_contributions_all_runs.csv decile_reliability.csv
               saturation_test.csv pairwise_concordance.csv
               concordance_summary.csv mean_transfer.csv
               mean_transfer_by_group.csv run_mean_changes.csv
    figures/   F_A_experimental_distribution.{pdf,png,_source.csv}
               F_B_predictor_calibration.{pdf,png,_source.csv}
               F_C_concordance_heatmap.{pdf,png,_source.csv}
               F_D_mean_transfer.{pdf,png,_source.csv}
```

CSVs carry full numerical precision; manuscript tables above use three decimals.

No individual sequence, mutation identity, per-variant predictor output or
checkpoint is published. `verify.py` scans every export for variant-identifier
tokens and forbidden columns, and `provenance.json` contains no path outside the
repository.
