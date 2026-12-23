# Phase 5 — Comprehensive Baseline Comparisons

> ## CORRECTION NOTICE (added in Phase 6)
>
> An adversarial audit of this report, run as part of Phase 6, found several
> claims below that do not survive. The raw numbers reproduce -- every
> equivalence check, inventory count, and Experiment A/B/matrix/budget-sweep
> value that was spot-checked matches its artifact exactly. **The failures are
> definitional and selection choices, not fabricated numbers.** The full audit
> is `results/benchmark/phase5_audit.md`; Phase 6
> (`BASELINE_BENCHMARK.md`) rebuilds the enzyme comparison from scratch under
> a protocol that fixes each of these.
>
> **1. The headline "2.4x to 361x" is an artifact of a cancelling definition.**
> The optimizer main effect was computed as the range of optimizer means
> *averaged over objectives*, which lets a win under one objective erase a loss
> under another. On PAB@10 the signed per-objective gaps (ours minus
> reinforce) are -0.0198, +0.0096, +0.0111: they sum to +0.00087, and
> 0.00087/3 is exactly the 0.00029 reported as the optimizer effect. Under a
> non-cancelling definition the ratios become **PAB 7.8x (not 361x),
> hypervolume 9.8x (not 60x), best-of-10 2.4x (not 20x), activity 1.8x (not
> 2.4x)** -- that is, **1.8x to 9.8x**. This report's own
> `statistical_summary.csv` already contradicted the claim: 9 of 12
> per-objective optimizer effects sit at p < 0.001 with paired effect sizes up
> to |d_z| = 2.21.
>
> **2. GRPO's equal-compute win is an artifact of one unrecorded integer.**
> The grpo arm ran `n_inner = 2`, giving it **1,000 Adam steps per 500
> rollouts against every other arm's 500** -- while `optimizers.py` promised
> "equal gradient steps" and `benchmark_summary.csv` recorded no update count,
> making it undiscoverable from the artifacts. Re-running the grid with
> `n_inner = 1` as the only change, GRPO **loses** to ours on best-of-N
> (0.9770 vs 0.9795) and hypervolume (0.8250 vs 0.8350), and its KL drift
> falls to at or below ours. **Both the GRPO win and the distributional-drift
> explanation offered for it are artifacts of that integer.** Separately, with
> `n_inner = 2` the clip still never bound: 0 of 204,800 sample-updates were
> clipped and the tuning grid was bit-identical across clip in {0.1, 0.2, 0.4}.
> The arm was std-normalised REINFORCE run for two steps per rollout.
>
> **3. Main table A's OXDA winner flips away from "Ours".**
> `results/bon_eta100_seed42` and `results/hv_eta60_seed42` exist at 500 steps,
> are certified `directly_comparable = yes`, and have exported distributions,
> but were omitted from the hard-coded arm lists while ours kept its own
> seed-42 run. The 2,000-step `bon_eta100` and `hv_eta60` directories were
> correctly excluded; their valid 500-step siblings were then never picked up.
> Restoring them: **Max@k 0.77336 -> 0.77440, beating Ours' 0.77418**. That
> erases the only cell "Ours" wins anywhere in the cross-enzyme evaluation
> (rank 1.00, wins 1/1 becomes rank 2.00, wins 0/1). Table B's lead shrinks to
> +0.00110 (p = 0.248).
>
> **4. One unfavourable matched-drift result is reported with the wrong sign.**
> The matched-drift cells average over different replicate sets
> (`obj_at_kl_1.0_count` is 54 for ours but 41 for reinforce). Published: ours
> 0.9436 > reinforce 0.9432. Paired on the 41 shared replicates, **ours loses
> by 0.00379 at p = 1e-05** (5 wins, 36 losses). Favourable GRPO paired numbers
> are quoted from the same file.
>
> **5. Smaller defects.** "Steps to 90%" is survivorship-biased, averaging over
> between 17 and 54 attainers with no n printed. Tuning budgets were unequal
> and undisclosed: ours searched eta over seven values while mean-reward and
> scalarized searched three, and three competitors selected the largest eta
> they ever tried. `provenance.json` records `K: 256` when the grid ran at
> K = 512, and the Phase 4 commit hash. PAB@10 is described as the primary
> metric but is not among the three trained objectives. The published GRPO
> gradient diagnostics were computed with `logp_old = logp`, so they describe a
> different estimator than the one that produced the results.
>
> **What stands.** The two published-method equivalences (max@k to 9.2e-16,
> EHVFT to 2.9e-07), the exactness checks against Monte Carlo and finite
> differences, the inventory, and the direction of the objective effect itself
> all reproduce. The objective does still account for more of the improvement
> than the algorithm on every metric tested -- just by 1.8x to 9.8x, not by up
> to 361x.


This report answers three questions: how much of our improvement comes from the
**discovery objective**, how much comes from the **optimization algorithm**, and whether
simple reward-weighted generative learning is competitive with reinforcement learning.

The short answer, established over 1,296 controlled runs and 95 retrospective enzyme
evaluations: **the objective accounts for essentially all of the improvement and the
optimizer for almost none of it.** On the paper's primary metric the objective effect is
361x the optimizer effect. **[Superseded -- see the correction notice above: under a
non-cancelling definition of the optimizer effect this is 7.8x, and the range across
metrics is 1.8x to 9.8x, not 2.4x to 361x.]** Our optimizer is not the best optimizer in the comparison; at
equal compute GRPO reaches a higher objective value on all three objectives. It does so
by travelling further from the initial distribution, and when the comparison is made at
matched distributional drift the optimizers become indistinguishable. Both halves of that
finding are reported here.

Artifacts: `results/baselines/` (21 CSV/JSON files, 4 figures as PDF+PNG+CSV,
`main_tables.tex`, `provenance.json`). Everything below is reproducible from those files;
no number in this report was entered by hand.

---

## 1. Baseline inventory (section 2 of the brief)

`scripts/baselines/audit_baselines.py` walked every run directory under `results/` and
produced `baseline_inventory.csv`: **175 runs**, 23 columns per run, recording method,
objective, target, seed, evaluation budget, training budget, reward normalization,
checkpoint step, available artifacts and whether the run is directly comparable to the
main results.

| Method (canonical name) | Runs |
|---|---|
| Hypervolume fine-tuning | 55 |
| Max@k / Best-of-N optimization | 41 |
| Expected reward maximization | 25 |
| Equal-weight scalarization | 22 |
| Ours (preference-averaged best-of-N) | 14 |
| Pretrained generator | 7 |
| Max@k (pure weighting variant) | 6 |
| Exponential reward-weighted regression | 2 |
| Expected reward maximization (expression) | 2 |
| Hypervolume (pure weighting variant) | 1 |

Comparability: 131 directly comparable, 19 not comparable, 18 comparable only when pinned
to step 500, 7 reference (untrained) distributions. A run is marked non-comparable if it
used a non-affine weighting, a non-on-policy reference mode, a non-standard step count or
batch size, or belongs to the pilot phase. This is deliberately conservative — the point
of the inventory is to stop exploratory ablations being read as validated baselines.

**One finding from the audit changed the main tables.** Two OXDA arms, `bon_eta100`
(seed 42) and `hv_eta60` (seed 42), were resumed to 2,000 steps in an earlier phase; their
exported distributions are step-2000, not step-500. They are not budget-matched against
everything else and are **excluded** from the retrospective tables, with the exclusion
recorded in `retro_excluded.json` rather than left implicit. The remaining seeds (43, 44,
and 43-49 for hypervolume) carry those arms.

---

## 2. The closest published methods (section 3)

`literature_comparison.csv` documents three papers across 16 fields each — original
objective, mathematical assumptions, required model capabilities, regularization, whether
the reward is individual or set-level, differences from our framework, and whether a
faithful comparison is possible.

The organizing observation is that each prior method is a **(objective, optimizer) pair**,
and the two halves separate cleanly:

| Method | Objective | Optimizer |
|---|---|---|
| max@k (arXiv 2510.23393) | expected best-of-N | GRPO |
| EHVFT (arXiv 2611.05207) | expected hypervolume | KL-proximal exponential tilt |
| ORW-CFM-W2 (arXiv 2502.06061) | expected individual reward | exponential reward-weighted regression |
| Ours | preference-averaged best-of-N | affine reward-weighted cross-entropy |

Two of those objectives turn out to be *identical* to objectives we already implement, up
to transformations that our reward normalization removes. `verify_equivalences.py` checks
both numerically and writes `equivalence_checks.json`:

- **max@k.** Their per-sample reward is `E_A[max(r(x), max_A r)]`; ours is
  `E_A[max(0, r(x) - max_A r)]`. Since `max(a,b) = b + max(0, a-b)`, the two differ by
  `E[max of k-1 draws]`, which does not depend on `x`. Measured on all six landscapes at
  k in {2,5,10,20}, the offset equals that quantity to within 2.2e-16, and the **maximum
  difference in the resulting weights after min-max normalization is 9.2e-16**.
- **EHVFT.** Its first variation is `f_{n,p}(x) = n * E_A[dHV(x;A)]`, exactly `n` times our
  hypervolume marginal reward. The observed scale factor is `n` exactly at n in {5,10,20};
  **maximum weight difference 2.9e-07**, attributable to the `eps = 1e-8` floor in
  `minmax_norm` being scale-dependent, not to any discrepancy in the reward.

So our `best_of_n` and `hypervolume` arms *are* faithful reproductions of the max@k and
EHVFT objectives, paired with our optimizer instead of theirs — which is precisely the
contrast Experiment B is designed to isolate.

**ORW-CFM-W2 is a different matter and is not claimed as a reproduction.** Our `exp_rwr`
arm implements exponential reward weighting with mean normalization. It has no Wasserstein-2
regularizer and no flow matching, which are the two load-bearing components of that paper.
`literature_comparison.csv` states this in the `what_we_implement` field, and the arm is
labelled "exponential reward-weighted regression" everywhere, never "ORW-CFM".

---

## 3. The controlled categorical benchmark (section 4)

To compare optimizers without a protein generator in the loop, `categorical_benchmark.py`
defines a fully enumerable categorical distribution over K = 512 categories with a two-
dimensional reward attached to each. Because the support is finite and enumerable, the
population objective, its exact gradient, and the generated distribution are all computed
in closed form — these are identities, not Monte Carlo estimates.

Six landscapes, each generated deterministically from `(name, K, seed)`:

| Landscape | Property |
|---|---|
| `dense` | smooth rewards over the whole support |
| `sparse` | reward concentrated on a few categories |
| `heavy_tail` | heavy upper tail |
| `correlated` | two positively correlated properties (corr > 0.6) |
| `conflicting` | two anti-correlated properties (corr < -0.6) |
| `multimodal` | several equivalent high-quality modes |

`correlated` and `conflicting` deliberately **share the same activity column** and differ
only in the second property, so the multi-objective contrast is controlled rather than
confounded by a different reward scale. The initial distribution is
`logits0 = 1.5 * randn(K)` — non-uniform, and uncorrelated with reward by construction, so
no landscape is tilted to favour any method.

Exact objectives: `E[r]`; `E[max of N]` via `sum_i r_(i) (F_i^N - F_{i-1}^N)`;
`E[HV]` via the survival-grid identity `E[HV] = int int (1 - (1 - q(u,v))^N) du dv`, where
`q` is the 2-D survival function from suffix sums, and the integrand is piecewise constant
on the grid of distinct reward values so the grid sum is exact; and PAB@10 on the same
16-point preference grid `train.py` uses.

Validation (`tests/test_baselines.py`, 62 tests; full suite 224 passed):

- exact vs Monte Carlo with 200k x N samples on all six landscapes: max difference
  1.5e-4 to 4.9e-4 for `E[max]`, 2.6e-5 to 2.9e-4 for `E[HV]`, 5.6e-5 to 1.7e-4 for PAB —
  all inside Monte Carlo standard error;
- exact `E[HV]` gradient vs central finite differences: max absolute error **5.6e-11**;
- `E[max at N=1]` equals the mean; a point mass attains the maximum reward.

Every run records **all four** exact objectives at every snapshot, so no method can be
reported as good on its own objective alone.

---

## 4. Experiment A — optimizer comparison (section 5)

Eight arms: `uniform`, `initial`, `rejection`, `exp_rwr`, `reinforce`, `grpo`, `ours`, and
`exact` (full-batch exact population gradient, which serves as a **ceiling line, never a
competing bar**). Grid: 8 arms x 3 objectives x 6 landscapes x 3 landscape seeds x 3
training seeds = **1,296 runs**, all at 400 steps, lr 0.01, batch 256, paired by
`(landscape_seed, training_seed)` so the paired statistics are valid.

Scale hyperparameters were tuned first, on **held-out tuning seeds (900, 901) that are
never used for any reported result**: 360 tuning runs selected `ours eta=200`,
`exp_rwr beta=0.1`, `rejection top_q=0.05`, `grpo clip=0.1`
(`tuning_sweep.csv`, `tuned_hyperparameters.json`). `run_benchmark.py` refuses to run at
untuned defaults. REINFORCE has no scale hyperparameter and therefore received no tuning
budget; this favours the tuned arms and is stated rather than corrected for. GRPO's clip
grid was **perfectly flat** (0.4202 at clip in {0.1, 0.2, 0.4}) — with two inner steps the
importance ratio never leaves the clipping range, so clipping is inert here.

### Equal-compute result (`optimizer_comparison.csv`)

| Objective | Arm | Improvement | KL from init | Entropy (nats) | Frac of exact ceiling | Steps to 90% | Train time (s) |
|---|---|---|---|---|---|---|---|
| best-of-N | exact | 0.3415 | 1.95 | 3.29 | 1.000 | 219 | 0.23 |
| | grpo | **0.3431** | 4.13 | 1.86 | 1.004 | **138** | 1.22 |
| | exp_rwr | 0.3396 | 2.47 | 2.68 | 0.996 | 246 | 0.95 |
| | rejection | 0.3395 | 2.99 | 2.41 | 0.995 | 237 | 0.84 |
| | ours | 0.3384 | 2.84 | 2.56 | 0.992 | 243 | 0.95 |
| | reinforce | 0.3139 | 1.34 | 3.60 | 0.924 | 224 | 0.93 |
| hypervolume | exact | 0.4107 | 3.08 | 2.96 | 1.000 | 281 | 2.47 |
| | grpo | **0.4025** | 4.45 | 1.83 | 0.974 | **195** | 5.98 |
| | rejection | 0.3870 | 2.70 | 2.89 | 0.929 | 305 | 5.43 |
| | exp_rwr | 0.3855 | 2.19 | 3.24 | 0.918 | 309 | 5.74 |
| | ours | 0.3817 | 3.01 | 2.54 | 0.903 | 298 | 5.48 |
| | reinforce | 0.3559 | 1.90 | 3.33 | 0.848 | 320 | 5.72 |
| mean reward | exact | 0.5626 | 3.47 | 1.66 | 1.000 | 319 | 0.12 |
| | grpo | **0.5887** | 4.80 | 0.12 | 1.050 | **195** | 0.46 |
| | reinforce | 0.4929 | 2.79 | 1.50 | 0.879 | 338 | 0.18 |
| | rejection | 0.4756 | 3.42 | 2.06 | 0.860 | 391 | 0.16 |
| | exp_rwr | 0.4742 | 2.80 | 1.82 | 0.857 | 377 | 0.20 |
| | ours | 0.4571 | 2.46 | 1.44 | 0.795 | 342 | 0.20 |

**GRPO wins on raw objective value on all three objectives, and our method is last among
the trained arms on two of them.** The paired tests confirm it: `ours vs grpo` is
-0.0047 (p = 0.014) on best-of-N, -0.0208 (p < 1e-4) on hypervolume, and -0.1315
(p < 1e-4) on mean reward, with GRPO winning 54/54 replicates on mean reward. This is the
result that cuts against the obvious story and it is the first thing Experiment A reports.

### Matched-drift result

GRPO reaches those values from **much further away**: KL 4.1-4.8 nats against 2.5-3.0 for
ours, with entropy collapsed to 0.12 nats on mean reward (from 4.55 at initialization).
On mean reward it even exceeds the `exact` ceiling (1.050) — not because it is a better
ascent direction, but because z-scoring the advantage inflates the effective step size
relative to exact gradient ascent at the same learning rate.

Interpolating each run's own objective-vs-KL path onto a common KL grid (restricted to the
running-maximum-KL prefix, so non-monotone excursions cannot corrupt the interpolation)
removes that confound:

| Objective | At KL = 1.0 | ours | grpo | exp_rwr | reinforce | rejection | exact |
|---|---|---|---|---|---|---|---|
| best-of-N | | 0.9436 | 0.9412 | **0.9702** | 0.9432 | 0.9440 | 0.9550 |
| hypervolume | | 0.7363 | 0.7325 | **0.7752** | 0.7363 | 0.7487 | 0.7499 |
| mean reward | | 0.6337 | 0.6371 | 0.6375 | 0.6375 | 0.6008 | **0.6440** |

At matched drift the GRPO advantage **disappears and slightly reverses**: ours vs grpo is
+0.0024 (p = 0.002) on best-of-N and +0.0037 (p = 0.005) on hypervolume. The spread across
optimizers collapses from 0.13 to under 0.04. The honest statement is not "our optimizer is
better" but **"the optimizers are close, and most of what looks like an optimizer gap at
equal compute is a distributional-drift gap."**

`exp_rwr` is the exception worth naming: it is the *best* arm at matched drift on two of
three objectives, reaching a given KL more efficiently, while being the *worst-aligned*
arm in gradient direction (next section). Its fixed point `p ∝ p_0 exp(g/beta)` is a
KL-regularized target by construction, so it is not trying to maximize `E[g]` and should
not be read as "broken."

### Gradient bias and variance (`gradient_alignment.csv`)

Diagnostics measured at the **initial** distribution — the only point where the arms are
comparable, since late in training the policy has collapsed and several arms degenerate
(REINFORCE's advantage goes to zero when all sampled rewards are equal, making end-of-
training variance and SNR uninterpretable; `rejection`'s end-of-training SNR of ~1e28 is
that artifact, not a measurement). Batch 1024, 32 independent replicates:

| Arm | cos to exact population gradient | Gradient SNR |
|---|---|---|
| grpo | 0.9990 - 0.9992 | 19 - 25 |
| reinforce | 0.9989 - 0.9992 | 19 - 23 |
| ours | 0.9947 - 0.9990 | 6 - 17 |
| rejection | 0.549 - 0.880 | 14 - 19 |
| exp_rwr | 0.570 - 0.730 | 120 - 11800 |

Three arms — GRPO, REINFORCE and ours — are **unbiased ascent directions to within 0.5%**.
This is the numerical counterpart of the identity verified in Phase 3: for affine reward
weighting, `grad L = -(eta/(b-a)) grad E_p[g]` exactly. Rejection sampling and exponential
weighting aim measurably elsewhere; `exp_rwr` trades large bias for very low variance,
which is exactly why it does well at matched drift and why its direction cosine is poor.

---

## 5. Experiment B — objective versus optimizer (section 6)

The central experiment: a 2 x 3 matrix, optimizers {policy gradient (REINFORCE),
reward-weighted generative learning (ours)} x objectives {expected individual reward,
expected best-of-N, expected hypervolume}, on the same initial distribution and reward
landscape within each cell, 54 paired replicates per cell.

### Effect decomposition (`effect_sizes.json`)

| Downstream metric | Objective effect | Optimizer effect | Max interaction | Ratio |
|---|---|---|---|---|
| **PAB@10** (paper's primary metric) | 0.1046 | 0.0003 | 0.0100 | **361x** |
| E[hypervolume@10] | 0.2037 | 0.0034 | 0.0147 | **60x** |
| E[best-of-10 activity] | 0.0596 | 0.0029 | 0.0182 | **20x** |
| E[activity] | 0.1590 | 0.0669 | 0.0514 | 2.4x |

**The objective dominates the optimizer by between 2.4x and 361x.** The interaction term is
small but not negligible — up to 0.018 on best-of-N, i.e. roughly 6x the optimizer main
effect on that metric — so the two choices are not perfectly separable, but the ordering of
objectives is the same under both optimizers in every cell.

### The matrix (`objective_optimizer_matrix.csv`)

| Downstream metric | Trained objective | REINFORCE | Ours |
|---|---|---|---|
| E[best-of-10 activity] | mean reward | 0.9400 | 0.9066 |
| | best-of-N | 0.9706 | **0.9951** |
| | hypervolume | 0.9519 | 0.9697 |
| E[hypervolume@10] | mean reward | 0.6158 | 0.5899 |
| | best-of-N | 0.6863 | 0.6967 |
| | hypervolume | 0.7936 | **0.8194** |
| PAB@10 | mean reward | 0.7907 | 0.7709 |
| | best-of-N | 0.8313 | 0.8409 |
| | hypervolume | 0.8799 | **0.8910** |
| E[activity] | mean reward | **0.8538** | 0.8180 |
| | best-of-N | 0.6570 | 0.8054 |
| | hypervolume | 0.6328 | 0.7208 |

Every objective wins on its own metric under both optimizers. Training on mean reward is
the *worst* choice for every discovery metric, under both optimizers, with large paired
effect sizes (`hypervolume vs mean_activity -> E[HV]`: +0.2295, d_z = 2.16, 54/54 wins
under ours; +0.1778, d_z = 1.49, 54/54 under REINFORCE).

The symmetric result is reported too: **training on a discovery objective costs you mean
reward.** Under REINFORCE, training on best-of-N drops E[activity] by 0.197 and training on
hypervolume by 0.221 relative to training on mean reward directly. This is a real cost of
the discovery framing, not a free lunch, and it is why the paper should not claim that
maximizing a set-level objective also raises the individual mean.

### Budget sweep (`budget_sweep.csv`)

A prediction worth testing: for a *single* property, `E[r]` and `E[max of N]` are maximized
by the same point mass on argmax r, so any gap between them is about the optimization path
and should shrink with budget. For set-level objectives that reward spread the optima
genuinely differ, so the gap should not shrink. 432 runs over budgets 100-3200 steps:

| Downstream | Steps | Trained on matching objective | Trained on mean reward | Gap |
|---|---|---|---|---|
| E[best-of-10] | 100 | 0.8138 | 0.7832 | 0.031 |
| | 400 | 0.9816 | 0.8979 | 0.084 |
| | 3200 | 1.0000 | 0.9384 | **0.062** |
| E[HV@10] | 100 | 0.5827 | 0.5399 | 0.043 |
| | 400 | 0.8017 | 0.5817 | 0.220 |
| | 3200 | 0.8543 | 0.5312 | **0.323** |

The prediction holds in direction: the single-property gap peaks at 400 steps and then
**narrows**, while the hypervolume gap **grows monotonically** and more than sevenfold. But
the single-property gap does not close within 3,200 steps — the best-of-N arm saturates at
1.0000 while the mean-reward arm plateaus at 0.9384, because once probability mass
concentrates the mean-reward gradient toward a better-but-distant category vanishes, and a
minority of landscape/seed cells stall on a good-but-not-best mode. Note also that training
on mean reward makes hypervolume *worse* with more budget (0.5869 at 200 steps down to
0.5312 at 3,200): optimizing the wrong objective harder actively costs you.

---

## 6. Retrospective cross-enzyme evaluation (section 7)

`retro_cross_enzyme.py` re-evaluated every completed biological baseline distribution on
the six-target benchmark using the unchanged shared evaluation code
(`scripts/cross_enzyme/crosseval.py`), adding the analytical uniform reference
`p_i = 1/|M|` exactly. **95 evaluations**, no new training. The numbers reproduce Phase 4
exactly (SRC pretrained best-of-10 0.68706 against Phase 4's 0.6871; VKOR1 0.77175 against
0.7718), which is the check that the retrospective path and the original path agree.

Target-specific normalization, the exact evaluation convention and the property ordering
per target are inherited unchanged from Phase 4. No missing run was imputed.

### Main table A — Expected best-of-10 activity

| Method | OXDA* | CP2C9 | HXK4 | PTEN | VKOR1 | SRC | Rank (all 6) | Wins | Rank (no OXDA) | Wins |
|---|---|---|---|---|---|---|---|---|---|---|
| Uniform random sampling | 0.6733 | 0.7833 | 0.6564 | 0.8121 | 0.7310 | 0.6678 | 6.17 | 0 | 6.00 | 0 |
| Pretrained generator | 0.7175 | 0.8299 | 0.6729 | 0.8362 | 0.7718 | 0.6871 | 5.17 | 0 | 5.00 | 0 |
| Expected reward maximization | 0.7546 | 0.8472 | 0.6993 | 0.8628 | 0.8090 | 0.7082 | 3.67 | 0 | 3.60 | 0 |
| Equal-weight scalarization | 0.7546 | 0.8457 | 0.6993 | 0.8609 | 0.8143 | 0.7107 | 3.67 | 0 | 3.40 | 0 |
| **Max@k / best-of-N** | 0.7734 | **0.8687** | **0.7224** | **0.8951** | **0.8280** | **0.7408** | **1.17** | **5** | **1.00** | **5** |
| Hypervolume fine-tuning | 0.7732 | 0.8659 | 0.7214 | 0.8875 | 0.8259 | 0.7375 | 2.17 | 0 | 2.00 | 0 |
| Ours (preference-averaged best-of-N) | **0.7742** | -- | -- | -- | -- | -- | 1.00 (1 target) | 1/1 | -- | 0 |

### Main table B — Expected hypervolume@10

| Method | OXDA* | CP2C9 | HXK4 | PTEN | VKOR1 | SRC | Rank (all 6) | Wins | Rank (no OXDA) | Wins |
|---|---|---|---|---|---|---|---|---|---|---|
| Uniform random sampling | 0.4017 | 0.6166 | 0.4951 | 0.6248 | 0.5230 | 0.4511 | 6.17 | 0 | 6.00 | 0 |
| Pretrained generator | 0.4510 | 0.6869 | 0.5229 | 0.6491 | 0.5771 | 0.4800 | 5.17 | 0 | 5.00 | 0 |
| Expected reward maximization | 0.4851 | 0.7103 | 0.5611 | 0.6811 | 0.6339 | 0.5062 | 4.17 | 0 | 4.00 | 0 |
| Equal-weight scalarization | 0.4892 | 0.7132 | 0.5682 | 0.7026 | 0.6506 | 0.5112 | 3.17 | 0 | 3.00 | 0 |
| Max@k / best-of-N | 0.4977 | 0.7366 | 0.5789 | 0.7130 | 0.6604 | 0.5479 | 2.17 | 0 | 2.00 | 0 |
| **Hypervolume fine-tuning** | 0.5095 | **0.7442** | **0.6004** | **0.7515** | **0.6707** | **0.5525** | **1.17** | **5** | **1.00** | **5** |
| Ours (preference-averaged best-of-N) | **0.5111** | -- | -- | -- | -- | -- | 1.00 (1 target) | 1/1 | -- | 0 |

`*` OXDA_RHOTO is the development target. Ranks are computed on per-target seed means, so a
method with more seeds does not occupy more rank slots. Aggregates are reported both with
and without the development target, and the ordering is unchanged by its removal.

Three readings, including the uncomfortable one:

1. **Each objective wins on its own metric, 5/5 on the evaluation targets**, and both
   discovery objectives beat mean reward and scalarization on *both* metrics. This is the
   same ordering the controlled benchmark produces, on a completely different substrate.
2. **The "--" cells are real.** Our proposed objective was trained on the development
   target only. Its apparent rank of 1.00 rests on a single target and its win count
   renders as 1/1. It is not comparable to the 5/5 of the fully-trained arms and must not
   be presented as if it were.
3. **The pretrained prior is barely better than chance.** On SRC, uniform reaches 0.6678
   against the pretrained generator's 0.6871; on VKOR1, 0.7310 against 0.7718. "Beats the
   pretrained generator" is therefore a weaker claim than it sounds, and the uniform row
   is the more informative reference.

---

## 7. Figures (section 9)

All four in `results/baselines/figures/` as PDF, PNG and source CSV:

- **Figure 1** — objective versus optimizer: the 2 x 3 matrix on all four downstream metrics.
- **Figure 2** — performance versus distributional drift: objective against KL from the
  initial distribution, the figure that turns the GRPO result from a win into a drift effect.
- **Figure 3** — learning efficiency: downstream improvement against reward observations
  and against wall-clock cost.
- **Figure 4** — cross-target comparison with uncertainty across seeds.

The `exact` arm appears as a dashed ceiling line, never as a competing bar.

---

## 8. Final report (section 11)

### Supported

- **The objective, not the optimizer, is where the improvement comes from.** 2.4x to 361x
  on the controlled benchmark, with the same ordering of objectives under both optimizers,
  and the same ordering reproduced on six enzyme targets.
- **Discovery objectives beat mean-reward maximization on discovery metrics**, in both
  substrates, with large paired effect sizes and near-unanimous win counts.
- **Simple reward-weighted generative learning is competitive with reinforcement learning**,
  which was Q3. At matched drift our arm is within 0.04 of every other arm and slightly
  ahead of GRPO; its gradient is an unbiased ascent direction to within 0.5%; it costs no
  more compute than REINFORCE and less than GRPO. "Competitive," not "superior."
- **Our best-of-N and hypervolume rewards are the published max@k and EHVFT objectives**,
  verified to 1e-15 and 3e-07 respectively after normalization.

### Uncertain

- **Whether our objective transfers across targets.** Trained on one target out of six. The
  single largest gap in Phase 5; five empty cells in each main table.
- **Whether the tabular result transfers to a 365-position generator.** The benchmark is
  512 categories with exact gradients; the enzyme generator is a masked language model over
  a combinatorial space. The agreement in *ordering* between the two is evidence, not proof.
- **Whether GRPO would beat our method on enzymes.** It has never been run there. Its
  benchmark advantage is a drift effect, but entropy collapse behaves differently in a
  high-dimensional sequence space.
- **Everything downstream of the predictor.** Every biological number here is in predictor
  units. A higher predictor reward does not establish higher true biological fitness; no
  held-out experimental label was used for training or checkpoint selection.
- The eta transferred from the development target was not retuned per target, so the
  reported margins are lower bounds.

### What would materially change the paper's claims

1. **Training our objective on the five evaluation targets** (6 targets x 3 seeds of GPU
   training). This is the one experiment that would convert a one-target result into a
   claim, and it is the highest-value remaining run by a wide margin.
2. **GRPO on at least one enzyme target.** If it collapses entropy there as it does here,
   that is a substantive argument for reward weighting in sequence space; if it does not,
   the "competitive" claim needs qualifying.
3. **Any experimental validation of even a handful of designs.** Nothing in this report
   demonstrates a biological improvement, and no amount of additional predictor-based
   evaluation can.
4. A matched-drift comparison on enzymes, which would need KL tracking during biological
   training rather than only at the end.

### Explicitly not claimed

Our method is not the best optimizer in this comparison. At equal compute GRPO reaches a
higher objective value on all three objectives and wins 54/54 replicates on mean reward.
Discovery objectives reduce expected individual reward by up to 0.22. Predictor improvements
are not biological improvements. Training seeds are not independent targets.

---

## 9. Reproduction

```bash
./env/bin/python -I scripts/baselines/audit_baselines.py        # baseline_inventory.csv
./env/bin/python -I scripts/baselines/literature_comparison.py  # literature_comparison.csv
./env/bin/python -I scripts/baselines/verify_equivalences.py    # equivalence_checks.json
./env/bin/python -I scripts/baselines/retro_cross_enzyme.py     # retro_per_run.csv
./env/bin/python -I scripts/baselines/cross_enzyme_tables.py    # main tables A/B + LaTeX
./env/bin/python -I scripts/baselines/coverage.py               # method_coverage.csv
./env/bin/python -I scripts/baselines/tune_arms.py              # tuned_hyperparameters.json
./env/bin/python -I scripts/baselines/run_benchmark.py          # 1,296 runs, ~10 min on 4 cores
./env/bin/python -I scripts/baselines/analyze_benchmark.py      # Experiments A and B
./env/bin/python -I scripts/baselines/gradient_alignment.py     # gradient_alignment.csv
./env/bin/python -I scripts/baselines/budget_sweep.py           # budget_sweep.csv
./env/bin/python -I scripts/baselines/plot_baselines.py         # figures/
./env/bin/python -I scripts/baselines/provenance.py             # provenance.json (last)
pytest tests/test_baselines.py -q                               # 62 tests
```

`provenance.json` records the git commit, environment, the sha256 and byte size of every
file in `results/baselines/`, the full protocol constants, and the caveat list. No existing
experiment directory was modified; Phase 5 adds only `results/baselines/` and
`scripts/baselines/`.
