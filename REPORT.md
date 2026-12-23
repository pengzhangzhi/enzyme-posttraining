# Initial report — post-training ESM2 for OXDA_RHOTO discovery objectives

Date: 2026-12-21. Hardware: 1 × NVIDIA H200 (141 GB), Duke DCC
`scavenger-h200`. Code: this repository.

This report separates **verified results** from **hypotheses and speculation**.
Anything not marked as verified is an observation or a guess.

## Summary of findings

1. **Experiment A is supported, with complete seed separation (§4.1).** At step
   500 over three seeds, mean-reward and best-of-10 post-training separate on
   *both* headline metrics in *opposite* directions, with non-overlapping seed
   ranges: mean activity −0.667 ± 0.018 vs −0.956 ± 0.017, expected best-of-10
   1.1708 ± 0.0049 vs 1.2516 ± 0.0306. Best-of-N drives the mean *below* the
   base model while raising the expected maximum. Same model, optimizer and η —
   only the per-sample weight differs.
2. **The best-of-N crossover is clean (Figure B2).** The gain from mean-reward
   training falls monotonically with screening budget (+0.309 → +0.144 from
   N = 1 to 100) while the gain from best-of-N training rises monotonically
   (+0.020 → +0.414). The curves cross at N ≈ 5, just below the N = 10 the
   model was trained for. Neither model dominates across budgets.
3. **The η = 0 null moves the wrong way on every axis (§4.2).** Reward-blind
   self-training degrades activity by −0.396 and *flattens* the distribution
   (9.18 → 16.36 effective substitutions per position). So no part of the gain
   is self-distillation sharpening, the entropy collapse is reward-driven, and
   every base-relative number here understates the effect.
4. **The single most important methodological finding (§4.3, §4.1).** The
   marginal-reward objectives need a much larger η. η = 3 already removes
   best-of-N's instability and reverses Experiment B, and the Phase-2 sweep
   pushes it much further: over three seeds, **η ≈ 20–100 lifts E[best-of-10]
   from 1.438 to 1.5588 ± 0.0197 and E[HV@10] from 0.49214 to
   0.50955 ± 0.00289** (exact; `ABLATIONS.md` §0) — +55.1% and +12.5% over the base
   generator. The single screening runs that selection was performed on read
   higher (1.592, 0.5131); those are screening values, not results, and
   re-running the same config at the same seed moved E[best-of-10] by 0.013
   because the seed alone does not pin a CUDA run.

   η controls **weight concentration**, measured in `ABLATIONS.md` §3: at η = 1
   the top 5% of the batch carries 7% of the CE weight (essentially uniform);
   at η = 100 it carries 49%, and the effective batch shrinks to 14% of
   nominal. Skew determines *where* that weight lands.

   **Three corrections (2026-12-22), all of mechanism, not of measurement.** An
   earlier version blamed the `1` in `1 + η·ĝ` as an "actively harmful null
   update" carrying ~97% of the gradient — wrong, since `E[∇CE] = 0` on-policy
   (§4.3). A second blamed sparsity of ĝ — wrong, since hypervolume has 0.4%
   zeros and still needs large η. A third blamed skew, i.e. that *marginal*
   objectives specifically need large η — **also wrong**, and now falsified by
   the control that was built to test it. The dense, symmetric, zero-skew
   `mean_activity` objective gains **+0.76 mean activity** from η = 1 to
   η = 100, and at η = 1 does not beat the base generator at all. Large η is
   needed by every objective tested.

   What survives is the reading Experiment 6 reaches independently: **η is a
   signal-to-noise knob, not a property of the reward's shape.** At η = 1 the
   update is dominated by the zero-mean self-training term and no objective
   gets meaningful selection pressure.
5. **Hypervolume beats scalarization, and the η confound is now removed
   (§4.4).** Scalarization has been swept over the same η grid. Both arms
   pinned at step 500, E[HV@10]:

   Monte Carlo E[HV@10] throughout this table and the one in section 4.4,
   because the η = 1 arms predate the exact column; the exact values for the
   η >= 20 arms are 0.0005-0.0007 lower and change no ordering.

   | η | hypervolume | 0.5/0.5 scalarized | winner |
   |---|---|---|---|
   | 1 | 0.46225 | 0.47262 | scalarized by 0.0104 |
   | 20 | 0.51041 | 0.48495 | **hypervolume by 0.0255** |
   | 60 | **0.51357** | 0.48946 | **hypervolume by 0.0241** |
   | 100 | 0.51060 | **0.48988** | **hypervolume by 0.0207** |

   At each objective's own best η, hypervolume wins by **0.0237**, about 8x the
   three-seed run-to-run standard deviation of 0.0029. The ordering **reverses
   between η = 1 and η = 20** and is then stable, which is exactly why the
   original η = 1 comparison was the wrong one: it sampled the single point on
   the grid where scalarization wins. Scalarization also saturates earlier
   (0.4849 → 0.4899 from η = 20 to 100) and at a lower ceiling.

   Consistent with the dissociation below, scalarization buys better marginal
   means (mean activity −0.333 vs −0.472 at η = 100) while losing on the
   Pareto-front metric — each objective wins on what it optimises.

   Remaining caveat: one seed per scalarization arm, one weighting (0.5/0.5),
   one budget. The margin clears single-seed noise by ~8x, but a scalarization
   weighting tuned per objective is still untested, so the brief's instruction
   to treat untuned baselines as preliminary continues to apply to the *choice
   of weights*, not to the η axis.

   The one multi-objective comparison that **is** clean is the dissociation
   against mean activity, where both objectives were swept over η
   (`ABLATIONS.md` §3, Finding 5): at matched η = 20 and η = 100, best-of-N
   training buys +0.21 expected best-of-10 over mean-reward training, while
   mean-reward training buys +0.21 to +0.36 mean activity over best-of-N
   training. Each objective wins on its own metric.
6. **The brief's multi-objective caution is vindicated sharply (§4.4).**
   Scalarization has better mean activity *and* better mean expression than
   η = 3 hypervolume, yet loses to it on expected hypervolume. Dominating on
   both means does not imply a larger Pareto-dominated region.
7. **88–97% of the reward gain survives cross-fold evaluation (§5)** under the
   four predictors that never influenced training — and the failures transfer
   too. But the folds share 4/5 of their data and agree at Spearman 0.94, so
   this is a consistency check, **not** evidence about biological fitness.
8. **The biggest caveat is the predictor, not the algorithm (§5).** Per-position
   held-out accuracy has median Spearman 0.25 with 37% of positions *negative*,
   and that within-position signal is exactly what the generator learns. 96% of
   generated mass sits on mutations the predictor was fit on.

The two things to fix before this becomes a paper: **match the mean training
weight across objectives** (or center the marginal reward) so comparisons are
matched-effort, and **re-run Experiment A's headline at matched weight**, where
the measured advantage is probably understated. Both are §9 recommendations 1
and 2.

---

## 1. What has been implemented

| module | status |
|---|---|
| `generator.py` — ESM2 sampling, masked CE, exact enumeration | done |
| `rewards.py` — cached 19L landscape, validation, fixed normalization | done |
| `objectives.py` — mean / best-of-N / scalarized / hypervolume | done |
| `metrics.py` — exact expected reward, best-of-N, discovery, hypervolume, diversity | done |
| `train.py` — shared loop, config, checkpoint/resume, logging | done |
| `evaluate.py` — full checkpoint evaluation, distribution export | done |
| `plot_results.py` — figures A–D (PDF + PNG) | done |
| `scripts/prepare_rewards.py` — predictor integration | done |
| `scripts/predictor_analysis.py` — section 9.7 generalization analysis | done |
| `scripts/run_pilots.sh` — comparable pilots for every objective | done |
| `configs/`, `tests/`, `README.md` | done |

The method itself is three lines in `train.py::train_step`. No KL
regularizer, PPO/GRPO, replay buffer, negative weight, reference anchor or
entropy bonus was added — the simplest form is what was tested.

---

## 2. Predictor integration — **verified**

Real predictor inference was integrated successfully, in the collaborator's own
pinned environment, as a subprocess. Nothing in the post-training code imports
MultiFit.

| check | expected (collaborator's README) | obtained | verdict |
|---|---|---|---|
| fold-0 split sizes | 4087 / 1022 / 1278 | 4087 / 1022 / 1278 | exact |
| `predict.py --mutants A126C --fold 0`, activity | 0.221568 | 0.221565 | agrees to 5 dp |
| same, expression | −1.409374 | −1.409372 | agrees to 5 dp |
| fold-0 held-out Spearman, activity | 0.5513 | **0.5513** | exact |
| fold-0 held-out Spearman, expression | 0.6182 | **0.6182** | exact |

The 5-decimal drift on a single variant is a floating-point difference
(torch 2.5.1+cu121 on an H200 here vs torch 2.14.1+cu130 on an A40 there); the
Spearman reproduction over 1,278 variants is exact to four decimals, so the
pipeline is faithful.

### Recorded provenance

- Target: `OXDA_RHOTO`, wild type 364 residues,
  `sha256 = a0cf235fd832b8038bb819a871c9d7c97d6754b3d18a5563583860d2f23e5d71`
  (independently re-derived from `data/OXDA_RHOTO.csv` and cross-checked against
  the FASTA before scoring).
- Dataset: 6,387 variants — **all single mutants**, no multi-mutants, no NaNs,
  all 364 residues represented. (The brief said "approximately 6,388"; the
  actual count is 6,387.)
- Predictor: MultiFit 2-head joint model, shared `esm2_t33_650M_UR50D` encoder,
  frozen LM heads; head A = activity, head B = expression.
- Checkpoint used as reward: `checkpoints/fold_0/seed_42/best_model.pth`
  (sha256 recorded in `data/predictions_fold0.meta.json`).
- Environment: python 3.10.22, torch 2.5.1+cu121, **transformers 4.42.4**
  (pinned — `model.py` subclasses transformers' internal ESM classes).
- Scoring: masked-marginal log-ratio, higher is better for both heads.
- Preprocessing: all 19L mutants enumerated from the verified wild type and
  passed as a `mutant` column to `code/predict.py` (which independently
  re-checks every reference residue against the wild type).

### The cached landscape — **verified**

All **6,916 / 6,916** mutations scored, zero missing, all finite, full coverage,
no duplicates, correct residue indexing. Fixed normalization bounds:

| | min | max | mean | median |
|---|---|---|---|---|
| activity | −5.9737 | 3.7532 | −1.4515 | −1.3965 |
| expression | −8.8432 | 7.0738 | −1.3582 | −1.1767 |

Spearman(activity, expression) over the predicted landscape = **0.407**; over
the measured labels = **0.246**. Both objectives are therefore positively but
far from perfectly aligned, which is what makes the multi-objective experiment
meaningful rather than degenerate.

---

## 3. Tests — **verified**

`pytest tests/ -q` → **100 passed** (98 before the two tests added for the
batched exact-hypervolume path), on GPU, in ~32 s.

Coverage of the checks required in section 12:

- **Mutation sampling** — every sample exactly one substitution from wild type
  at the annotated position; positions uniform (40,000 draws, within 0.01 of
  1/L); only canonical amino acids; wild-type residue never sampled (1,024
  draws); sampling and loss use the identical allowed distribution (the enumerated
  conditional reproduces `ce_loss` to 1e-4, and the empirical sampling frequency
  matches the enumerated conditional to 0.02 over 200,000 draws).
- **Rewards** — correct (position, amino acid) → reward mapping against 50
  random rows; missing rewards, non-finite values, duplicate ids, off-by-one
  indexing, `wt_aa` mismatch, missing columns and non-canonical residues all
  raise informative errors; constant marginal reward gives weights exactly 1;
  all weights finite, positive and inside [1, 1+η] for η ∈ {0, 0.1, 0.5, 1, 3}.
- **Best-of-N** — N = 1 reduces exactly to mean reward; constant rewards give
  exactly zero improvement; monotone in reward against identical reference
  groups; matches a brute-force recomputation; exact expected best-of-N matches
  Monte Carlo on a toy categorical to <0.01 for N ∈ {1, 2, 5, 10}.
- **Hypervolume** — (0.5, 0.8) → 0.4; dominated point adds zero; duplicates add
  zero; empty set is zero; identical vectors give zero marginal; N = 1 gives the
  individual hypervolume; three hand-computed multi-point cases; non-zero
  reference point; batched equals looped; and **agrees with `pymoo` to 1e-9**
  over 20 random 6-point sets.
- **Training** — gradients finite; weights detached (`grad_fn is None`);
  parameters change after an optimizer step; with η = 0 the gradient is
  *bit-identical* under a reward table with the sign flipped, i.e. the update
  carries no reward-directed signal; gradient accumulation reproduces the full
  weighted batch mean to 1e-5; a synthetic categorical problem moves mass toward
  high reward with η = 1 and does not with η = 0.

Two independent cross-checks worth highlighting: the 2-D hypervolume against
**pymoo**, and the exact expected-hypervolume computation against Monte Carlo on
the **real** 6,916-point landscape (agreement 2.8e-4 with 20,000 groups).

---

## 4. Results

Two budgets were run from the **same** pretrained ESM2-35M with identical
optimizer settings, batch size and η: a 100-step pilot for all five objectives,
and a 1,000-step full budget. Experiment A was additionally replicated across
seeds. Every number is exact (enumerated over the full 19L distribution) unless
marked MC. `±` is the half-range over seeds; a single number is one seed.

### 4.1 Experiment A — a clean double dissociation at matched budget

Mean-reward vs best-of-10 post-training at **step 500**, over **three seeds**
(42, 43, 44). "No overlap" means the worst seed of the winner still beats the
best seed of the loser.

| step 500, 3 seeds | Mean reward | Best-of-10 | |
|---|---|---|---|
| **mean activity** | **−0.6669 ± 0.0177** | −0.9559 ± 0.0169 | no overlap |
| **E[best-of-10 activity]** | 1.1708 ± 0.0049 | **1.2516 ± 0.0306** | no overlap |
| joint entropy (nats) | 6.9390 ± 0.0332 | 7.3446 ± 0.1073 | no overlap |
| activity p99 | 1.9262 ± 0.1395 | 2.0899 ± 0.0000 | overlap |

The two methods separate on **both** headline metrics, in **opposite**
directions, with non-overlapping seed ranges. Each objective wins the quantity
it optimizes and loses the other: mean reward raises the mean by 0.309 over base
while leaving the expected best-of-10 0.081 lower; best-of-N raises the expected
best-of-10 by 0.247 while driving the mean 0.289 lower — in fact to **below the
base model** (−0.956 vs −0.976). Best-of-N also retains measurably more entropy,
which is what a tail-seeking objective should do.

This is the distribution-level claim the manuscript rests on, shown on a real
reward landscape: optimizing `E[max]` is not optimizing `E[r]`, and changing
only the per-sample weight — the same three-line update, same model, same
optimizer, same η — is enough to target one or the other.

Across the whole trajectory, expected best-of-10 (3 seeds):

| step | Mean reward | Best-of-10 | separation |
|---|---|---|---|
| 100 | 1.0695 ± 0.0135 | 1.0695 ± 0.0166 | overlap |
| 200 | 1.1306 ± 0.0446 | 1.1557 ± 0.0254 | overlap |
| 300 | 1.1411 ± 0.0436 | **1.1845 ± 0.0096** | best-of-N |
| 400 | 1.1774 ± 0.0058 | **1.2221 ± 0.0156** | best-of-N |
| 500 | 1.1708 ± 0.0049 | **1.2516 ± 0.0306** | best-of-N |
| 600 | 1.1867 ± 0.0087 | 1.2438 ± 0.0682 | overlap |
| 700 | 1.2085 ± 0.0450 | 1.1537 ± 0.1847 | overlap |
| 800 | 1.2334 ± 0.0235 | 1.1922 ± 0.1140 | overlap |
| 900 | 1.2475 ± 0.0448 | 1.1858 ± 0.1195 | overlap |
| 1000 | 1.2456 ± 0.0181 | 1.2474 ± 0.0973 | overlap |

**The crossover (Figure B2).** Reading the whole best-of-N curve at step 500
across three seeds, gain over base ESM2:

| N | base E[best-of-N] | Mean reward gain | Best-of-10 gain | winner |
|---|---|---|---|---|
| 1 | −0.976 | **+0.3090 ± 0.0177** | +0.0200 ± 0.0169 | mean reward |
| 2 | −0.197 | **+0.2427 ± 0.0101** | +0.0748 ± 0.0169 | mean reward |
| 5 | +0.565 | +0.1856 ± 0.0102 | +0.1748 ± 0.0286 | crossover |
| 10 | +1.005 | +0.1659 ± 0.0049 | **+0.2467 ± 0.0306** | best-of-N |
| 20 | +1.392 | +0.1548 ± 0.0094 | **+0.2994 ± 0.0285** | best-of-N |
| 50 | +1.891 | +0.1459 ± 0.0351 | **+0.3574 ± 0.0316** | best-of-N |
| 100 | +2.292 | +0.1442 ± 0.0598 | **+0.4141 ± 0.0371** | best-of-N |

The two curves cross cleanly, with non-overlapping seed ranges on both ends, and
**the crossover sits at N ≈ 5, just below the N = 10 the best-of-N model was
trained with.** The gain from mean-reward training *decreases* monotonically with
screening budget (+0.309 → +0.144) while the gain from best-of-N training
*increases* monotonically (+0.020 → +0.414). This is the strongest single piece
of evidence here for the distribution-level account: the screening budget the
objective is built around determines where on the best-of-N curve the resulting
model is better, and neither model dominates across budgets.

The natural follow-up — training at several N and checking that the crossover
moves with training-N — is recommendation 6 in §9 and was not run here.

**Best-of-N is unstable under long training** — a real limitation, not a
presentation choice. Its seed spread grows from ±0.010 at step 300 to ±0.185 at
step 700, and seed 43 peaks at 1.220 (step 400) then falls to 1.043 (step 800)
before partially recovering. By step 1,000 the advantage is entirely inside the
noise. An endpoint-only comparison at 1,000 steps would have reported "no
difference", and the 100-step pilot caught only the start of the separation and
understated it; the window where the effect is clean is steps 300–500.

**The instability is a signal-strength pathology, and raising η removes it.**
Re-running best-of-N at η = 3, changing nothing else:

| step | 200 | 400 | 500 | 700 | 1000 |
|---|---|---|---|---|---|
| best-of-N, **η = 3** | **1.391** | **1.427** | **1.401** | **1.392** | **1.438** |
| best-of-N, η = 1 (3 seeds, range) | 1.13–1.18 | 1.21–1.24 | 1.22–1.28 | 0.93–1.30 | 1.14–1.33 |
| mean reward, η = 1 | 1.100 | 1.175 | 1.167 | 1.176 | 1.249 |

η = 3 is both **much better** (final E[best-of-10] 1.4376, against 1.330 for the
best η = 1 seed and 1.249 for mean reward) and **completely stable** — no decay
anywhere, including the step-700 region where η = 1 seed 43 collapsed to 0.928.
It also lifts mean activity to −0.7962, well above every η = 1 best-of-N run.

Two hypotheses in earlier versions of this report are **not supported**:

1. *"The batch's own running maximum is a moving target and causes the
   instability."* Falsified by the η = 3 run: that reference is equally a moving
   target at η = 3, yet the instability vanishes.
2. *"The uniform `1` in `1 + η·ĝ` is the null update, and the null is actively
   harmful, so ~97% of best-of-N's gradient is a harmful baseline."* This is
   **wrong on the mathematics**, and the error mattered enough to state plainly.

For exact on-policy categorical sampling, two identities hold at the current
parameters (both verified numerically on an enumerated 7-way categorical,
agreement to 3e-8 and 1.5e-8):

```
(i)   E_{x~p_θ}[ ∇_θ CE(x) ]      = 0
(ii)  E_{x~p_θ}[ ĝ(x) ∇_θ CE(x) ] = Cov_{x~p_θ}( ĝ(x), ∇_θ CE(x) )
```

Identity (i) says the `1` component contributes **zero population gradient** — it
is not a direction at all, let alone a harmful one. Identity (ii) says the mean
of ĝ also contributes nothing: the entire reward signal is the *covariance*
between the marginal reward and the per-sample score, so only the **variation**
of ĝ across the batch drives learning.

Together these mean **`weight_mean` does not measure signal strength**, and the
"97% of the gradient" arithmetic in §4.3 does not follow from it. A run with
mean weight 1.035 and one with 1.497 can have identical reward-directed
gradients if the *spread* of ĝ is the same.

What survives, and what replaces it:

- The **empirical** facts are unchanged: η = 0 degrades (§4.2), marginal-reward
  objectives at η = 1 are unstable and weak, and η = 3 fixes both. Those are
  measurements, not interpretation.
- The η = 0 degradation cannot be a systematic population-gradient effect. It
  must come from **finite-sample noise plus adaptive-optimizer dynamics**: the
  per-batch gradient of `loss_self` has zero mean but non-zero variance, and
  Adam's per-coordinate normalization does not preserve that zero mean in the
  parameter update. Zero-mean gradient noise driving a distribution toward
  higher entropy is the expected behaviour, and the measured η = 0 drift
  (entropy +0.577, 9.18 → 16.36 effective substitutions per position) is exactly
  that direction. **This is a hypothesis, not yet a measurement.**
- The reason marginal-reward objectives need larger η has now been **measured**
  (`ABLATIONS.md` §3), and it is *not* sparsity. An intermediate version of this
  report proposed sparsity of ĝ; that was falsified by checking the second
  objective. **Hypervolume has essentially no sparsity** (0.4% of the batch has
  ĝ = 0, against 64% for best-of-N) yet needs the same large η.

  What the two share is **extreme right-skew** of ĝ: measured skew is −0.17 for
  mean reward against 5.6–8.3 for the marginal objectives. And the quantity that
  actually enters `Cov(ĝ, ∇CE)` — `std(minmax_norm(ĝ))` — differs between the
  families by only **1.8×** (0.163 vs 0.091–0.115), not the 14× that the ratio of
  *means* suggests. That is a direct measurement of the error corrected above.

  What large η buys is **weight concentration**. The share of total CE weight
  landing on the top 5% of the batch is 0.062 for mean reward at η = 1 and 0.070
  for best-of-N at η = 1 — both essentially uniform — but 0.265 at η = 20 and
  0.485 at η = 100, where the Kish effective sample size falls to 39% and 14% of
  the batch. At η = 1 the weight range [1, 2] is too narrow for a skewed reward
  to express itself; large η is what converts skew into selection pressure.

Caveat: the η = 3 best-of-N run is **one seed**. It is strong evidence that the
instability is signal-strength-driven and removable, but the three-seed
replication in §4.1's main table was done at η = 1, and the headline Experiment A
comparison above should be re-run at matched mean weight before publication.

**Do not use reward quantiles as the headline statistic.** `activity_p99`
overlaps at every budget, and the best-of-N p99 is *identical across all three
seeds* (±0.0000). That is not stability: on a finite landscape a reward quantile
can only take values from the 6,916 actual reward values, so it is a step
function of the distribution and changes only when the mass crosses a landscape
value. `E[best-of-N]` is smooth in the distribution and is the statistic that
should carry the claim.

### 4.2 The η = 0 null control — the gains are reward-driven, and so is the collapse

With η = 0 the weight is identically 1 (verified: `weight_mean` is exactly 1.0
at every logged step), so the update is plain maximum-likelihood training on the
model's own samples with the reward never consulted. This isolates how much of
any result comes from the reward and how much from self-distillation. 1,000
steps, seed 42, identical to the other runs in every other respect.

| vs base ESM2 | Δ mean activity | Δ E[best-of-10] | Δ entropy | Δ eff. subs/position |
|---|---|---|---|---|
| **η = 0 null** | **−0.3958** | **−0.2930** | **+0.577** | **+7.17** |
| mean reward | +0.3226 | +0.2437 | −1.413 | −6.95 |
| best-of-10 | +0.0053 | +0.3247 | −1.131 | −6.22 |

The null moves in the **opposite direction on every axis**. Reward-blind
self-training does not sharpen the model toward anything useful — it *flattens*
it, from 9.18 to 16.36 effective substitutions per position against a ceiling of
19, approaching uniform over the non-wild-type amino acids, and it makes both
properties substantially worse (mean activity −1.3717, below the base −0.9759).

Two consequences, both of which strengthen the rest of this report:

1. **No part of the reward gain is self-distillation sharpening.** There is
   nothing to subtract: the no-reward baseline drifts backwards. Measured
   against the correct control rather than against the base model, mean-reward
   post-training is worth **+0.719** in mean activity, not +0.323. Comparisons
   to base ESM2 throughout this report therefore *understate* every effect,
   because the control itself degrades over 1,000 steps.
2. **The entropy collapse in §4.5 is caused by the reward, not by training on
   self-samples.** η = 0 raises entropy. So the collapse is the reward weighting
   concentrating mass on high-reward substitutions — the method doing its job —
   rather than an artifact of the self-sampling loop. It is a real cost, but it
   is the cost of the thing working.

This is the control the brief asks for before any reward gain is reported, and
it should be rerun alongside any future change to the algorithm. Note also that
it makes the weaker objectives look better than they are: best-of-N's +0.005 on
mean activity is a **+0.40** improvement over the null, not a wash.

### 4.3 The objectives do not get comparable learning signals at matched η

This is the most consequential methodological finding here, and it affects how
the comparison should be framed.

| objective | mean training weight (range [1, 1+η], η = 1) |
|---|---|
| mean activity | 1.497 |
| scalarized | 1.437 |
| best-of-10 | **1.035** |
| hypervolume | **1.032** |

**Correction (2026-12-22).** An earlier version of this report read the table
above as "the marginal-reward objectives receive ~14× less signal", computed as
a ratio of mean weights. **That inference is invalid.** By identity (ii) in §4.3
above, the population reward gradient is `Cov(ĝ, ∇CE)`, which is unchanged if a
constant is added to ĝ — so the *mean* of ĝ, and therefore `weight_mean`, has no
bearing on signal strength. A 14× ratio of mean weights implies nothing about a
ratio of gradients.

What the table does show is a real difference in the **shape** of ĝ after
min-max normalization — though not the one it appears to. A mean weight of
1.035 at η = 1 means `mean(ĝ) ≈ 0.035`, which looks like "ĝ is ~96% zeros".
For best-of-N that happens to be close (64% zeros); for hypervolume it is
flatly wrong (0.4% zeros, same mean). Both are instead strongly **right-skewed**,
so min-max — which divides by the batch maximum — squashes the bulk toward 0
whether or not any of it is exactly 0.

The measured consequence is in `ABLATIONS.md` §3: `std(minmax_norm(ĝ))`, the only
part that enters the population gradient, differs by 1.8× across the families,
not 14×.

So **"identical η" is still not an equal-effort comparison**, but for a reason
that has to be measured rather than read off this table. Two consequences:

1. Best-of-N wins the tail in §4.1 while its ĝ is ~96% zeros. Whether that
   means the result is "understated" depends on the gradient measurement, which
   is pending.
2. The hypervolume result in §4.4 could not be read as a statement about the
   objective until η was raised for it — and when it was, the result reversed.

### 4.4 Experiment B — supported, but only after the confound is removed

The matched-η table first. 1,000 steps, seed 42, exact expected hypervolume of
10 (reference point (0, 0), fixed normalization):

| method | η | mean weight | **E[HV of 10]** | mean activity | mean expression | entropy |
|---|---|---|---|---|---|---|
| base ESM2 | — | — | 0.45216 (MC) | −0.9759 | −0.7793 | 8.114 |
| **scalarized (0.5/0.5)** | 1 | 1.437 | **0.47615** | −0.5573 | −0.4152 | 6.479 |
| best-of-10 | 1 | 1.035 | 0.47069 | −0.9706 | −0.9233 | 6.984 |
| mean activity | 1 | 1.497 | 0.46978 | −0.6532 | −0.6596 | 6.701 |
| hypervolume | 1 | 1.032 | 0.46420 | −1.0089 | −0.9346 | 7.657 |
| η = 0 null | 0 | 1.000 | 0.41940 | −1.3717 | −1.3230 | 8.692 |

At matched η the hypervolume objective finishes last among the post-trained
methods, below fixed 0.5/0.5 scalarization. **But the ordering tracks how much
each model moved at all**: hypervolume has both the weakest signal (1.032) and
the least distributional change (entropy 7.657, nearest the base 8.114). It did
not lose a fair fight so much as barely train.

**The η = 3 re-test settles it.** Raising η only for the hypervolume objective,
changing nothing else:

| | η | mean weight | **E[HV of 10]** | mean activity | mean expression | entropy |
|---|---|---|---|---|---|---|
| hypervolume | 1 | 1.032 | 0.46420 | −1.0089 | −0.9346 | 7.657 |
| **hypervolume** | **3** | **1.098** | **0.49214** | −0.8547 | −0.6166 | 6.657 |
| scalarized | 1 | 1.437 | 0.47615 | **−0.5573** | **−0.4152** | 6.479 |

The hypervolume objective now achieves the **highest expected hypervolume of any
method tested** (0.49214 vs scalarization's 0.47615), and it does so while still
carrying a markedly weaker learning signal (mean weight 1.098 against 1.437). So
**Experiment B's hypothesis is supported** — the earlier reversal was an artifact
of effective learning rate, exactly as the weight diagnostic in §4.3 predicted,
and not a property of the objective.

**The caution in the brief is also vindicated, and sharply.** Scalarization has
better mean activity (−0.5573 vs −0.8547) **and** better mean expression
(−0.4152 vs −0.6166) than η = 3 hypervolume, yet loses to it on expected
hypervolume. One method dominates the other on both individual means and still
has the smaller expected Pareto-dominated region. Maximizing hypervolume
rewards *spread across the trade-off surface*, not central tendency, so
"achieves the best hypervolume" and "raises both property means the most" are
genuinely different objectives and should not be conflated.

Two caveats on this subsection, both real:

- The η = 3 re-test is **one seed and one η value**. It is enough to show the
  matched-η comparison was confounded, which is what it was run for. It is not
  enough to rank the objectives; that needs the signal-matched sweep in §9
  recommendation 1, with seeds.
- At η = 1 hypervolume *lowered* both individual means (−1.0089, −0.9346, both
  below base). At η = 3 it raised both. So whether this objective improves the
  individual means is budget-dependent and should not be assumed either way.

One result that holds across both settings and is not confounded: **best-of-10
post-training reached a higher expected hypervolume than mean-activity
post-training (0.47069 vs 0.46978) despite much worse means on both
properties**, because it preserved more entropy (6.984 vs 6.701). The same
diversity-over-centrality logic applies.

#### Update: the full η sweep, and one retraction

Both objectives have since been swept over the same η grid. Pinned at step 500
(a different budget from the 1,000-step tables above, so compare within this
block only), Monte Carlo E[HV@10] -- the eta = 1 arms predate the exact
column, so this table is MC throughout for internal consistency:

| η | hypervolume | 0.5/0.5 scalarized |
|---|---|---|
| 1 | 0.46225 | 0.47262 |
| 20 | 0.51041 | 0.48495 |
| 60 | **0.51357** | 0.48946 |
| 100 | 0.51060 | **0.48988** |

The η = 3 re-test's conclusion holds and strengthens: the ordering reverses
between η = 1 and η = 20, then stays stable across a 5x further increase, and
hypervolume wins by 0.0237 at each arm's own best η — roughly 8x the
three-seed standard deviation of 0.0029 measured in `ABLATIONS.md` §0. The
η = 1 row is the one point on the grid where scalarization leads.

**Retraction.** The explanation offered above — that hypervolume at η = 1 "has
the weakest signal (1.032)" and so "barely trained" — reasoned from mean
training weight, and Experiment 3 has since shown that reading to be invalid.
For exact on-policy categorical sampling the population self-training gradient
is zero, so a mean weight near 1 does not imply a weak update; the constant-one
component contributes nothing in population either way. The *conclusion* that
η = 1 was a confounded comparison survives — it is confirmed by the sweep above
and by the mean-activity control in `ABLATIONS.md` §3 — but it survives because
large η measurably helps every objective tested, not because of anything the
weight diagnostic showed. The mechanism is weight *concentration* across the
batch, not weight magnitude (`ABLATIONS.md` §3, Finding 3).

### 4.5 Entropy cost and the useful training budget

Mean-reward post-training at 1,000 steps takes expected activity from −0.976 to
−0.653, but the reward gain plateaus around step 400–500 (−0.676 at step 500 vs
−0.653 at step 1000) while the conditional distribution keeps collapsing:

| step | 0 | 200 | 400 | 600 | 800 | 1000 |
|---|---|---|---|---|---|---|
| mean activity | −0.976 | −0.773 | −0.657 | −0.655 | −0.651 | −0.653 |
| effective substitutions / position | 9.18 | 4.07 | 2.68 | 2.42 | 2.24 | 2.23 |

Past ~step 400 the method buys essentially no further reward and keeps paying
diversity: from ~9 plausible substitutions per position down to ~2.2. Expected
unique mutations in 10 draws stays at 9.92, which is exactly the trap the brief
warns about — position coverage is uniform **by construction** and must not be
read as retained diversity.

The practical reading: **the useful budget here is 400–500 steps**, which is also
where best-of-N is still stable. The simplest form of the algorithm, with no KL
term, no reference anchor and no entropy bonus, does eventually collapse the
conditional distribution — which is a result about the simplest form, and the
clearest motivation for the regularizers the brief deliberately deferred.

### 4.6 The 100-step pilots

Reported for completeness; superseded by the full budget above. All five
objectives, seed 42, 65–86 s each on one H200.

| metric | Base | Mean rwd | Best-of-10 | Scalarized | Hypervolume | Mean expr |
|---|---|---|---|---|---|---|
| mean activity | −0.9759 | **−0.8503** | −0.9434 | −0.8692 | −0.9691 | −0.9142 |
| mean expression | −0.7793 | −0.6621 | −0.7581 | −0.6120 | −0.7653 | **−0.6219** |
| E[best-of-10] | 1.0049 | 1.0586 | **1.0910** | 1.0829 | 1.0405 | 1.0359 |
| E[HV of 10] (exact) | 0.4510 | 0.4564 | 0.4567 | **0.4587** | 0.4554 | 0.4553 |
| joint entropy | 8.1143 | 7.5994 | 7.9351 | 7.6920 | 7.9975 | 7.6619 |

Sanity check that held everywhere: `E[best-of-1]` equals `mean activity` to every
printed digit, for every model.

### 4.7 What the pipeline checks confirmed

- Training loss finite throughout; gradient norms stable (3.5–12.1 over 1,000 steps).
- Weights occupied exactly [1.00, 2.00] every step, as η = 1 requires.
- Model probabilities genuinely changed for every objective.
- 203–242 of 256 sampled mutations unique per batch at step 1,000.
- Metrics reproduce **bit-identically** from a saved checkpoint (0.00e+00 on every
  metric), so every number here is recoverable from `checkpoint_last/`.
- The base model was evaluated twice in two independent runs (the 100-step and
  1,000-step sweeps, separate processes). **All 63 metrics agreed to
  0.000e+00.** Because evaluation enumerates the whole 19L distribution rather
  than sampling it, every reported quantity is exactly reproducible, not
  reproducible up to Monte-Carlo error.

---

## 5. Predictor generalization — **verified, and the most important caveat**

The predictor's accuracy depends strongly on whether it has seen the variant:

| fold-0 split | n | Spearman activity | Spearman expression |
|---|---|---|---|
| train | 4,087 | **0.865** | **0.881** |
| val | 1,022 | 0.521 | 0.626 |
| test (held out) | 1,278 | 0.551 | 0.618 |

And the 19L mutation space decomposes as:

| | count | share of 19L |
|---|---|---|
| in fold-0 **train+val** (predictor has seen the label) | 5,109 | **73.9 %** |
| fold-0 **test** (honestly held out) | 1,278 | 18.5 % |
| never measured | 529 | 7.6 % |

**This is the single biggest threat to the biological interpretation of these
runs.** Three quarters of the search space is data the fold-0 predictor was
fitted on, where it correlates at ρ ≈ 0.87, versus ρ ≈ 0.55 where it was not.
Post-training against fold 0 therefore largely climbs a surface the reward model
has partly memorised. That is fine for validating *the method* — which is what
this stage is for — but a reward improvement here is **not** evidence of higher
true biological fitness.

### Per-position accuracy is much worse than the global number — **verified**

This matters more than the global Spearman, because the generator samples
positions uniformly and only learns *which substitution to make at a given
position*. The signal it is trained on is therefore exactly the **within-position**
ranking. On the fold-0 held-out split, across the 97 positions with at least 5
held-out labels:

| | median ρ | IQR | fraction of positions with **ρ < 0** |
|---|---|---|---|
| activity | **0.25** | [−0.26, 0.54] | **37.1 %** |
| expression | **0.20** | — | 33.0 % |

So while the predictor ranks the whole library at ρ ≈ 0.55, *within* a residue it
is near-uninformative on median and actively anti-correlated at more than a third
of positions. This is the quantified version of the collaborator's warning that
"predictor accuracy may vary substantially across different mutation positions",
and it is the main reason not to read these reward gains as biology.
Per-position values are in `results/per_position_accuracy_fold0.csv`.

### The improvement does transfer across folds — **verified, with a caveat**

Every post-trained model was re-scored under all five folds' predictors (all
five are cached over the full 19L space). Fold 0 was the training reward;
folds 1–4 never influenced training. Δ mean activity vs base ESM2, 1,000 steps:

| method | fold 0 (training) | fold 1 | fold 2 | fold 3 | fold 4 | mean of 1–4 | retained |
|---|---|---|---|---|---|---|---|
| scalarized | +0.4186 | +0.3916 | +0.4322 | +0.3761 | +0.4181 | **+0.4045** | 97% |
| mean reward | +0.3226 | +0.2704 | +0.2815 | +0.3003 | +0.2862 | **+0.2846** | 88% |
| best-of-10 | +0.0053 | +0.0066 | +0.0088 | −0.0189 | −0.0303 | −0.0085 | — |
| hypervolume | −0.0330 | −0.0487 | −0.0432 | −0.0805 | −0.0902 | −0.0656 | — |
| **η = 0 null** | **−0.3958** | −0.3823 | −0.4534 | −0.4076 | −0.4286 | **−0.4180** | — |

**88–97% of the reward gain survives evaluation under predictors that were not
used to produce it**, so the improvement is not an artefact of optimizing one
particular fold's idiosyncrasies. Best-of-N's ~zero and hypervolume's slightly
negative mean-activity change also reproduce across folds, as does the null
control's degradation — the method's failures transfer as reliably as its
successes, which is what makes the transfer measurement credible.

**Caveat, and it is a real one:** the five cross-validation folds are splits of
the *same* 6,387 measured variants and share 4/5 of their training data, and
their predictions agree at Spearman 0.94. This is therefore a consistency check
against predictor-fitting noise, **not** independent validation and **not**
evidence about true biological fitness. A higher cross-fold reward does not
establish higher activity in the assay.

### Coverage of the generated distribution — **verified**

Around 96% of generated probability mass lands on mutations that have *some*
measured label, but only ~18–20% on honestly held-out ones. Conditional-on-
measured metrics therefore describe almost the whole distribution;
conditional-on-held-out metrics describe less than a fifth of it, and are
reported with that coverage attached in `results/predictor_analysis_full.json`.
Post-training barely moves these numbers:

| model | mass on measured | mass on held-out | mass on never-measured |
|---|---|---|---|
| base ESM2 | 0.9575 | 0.1849 | 0.0425 |
| mean reward | 0.9584 | 0.1975 | 0.0416 |
| best-of-10 | 0.9663 | 0.1890 | 0.0337 |
| η = 0 null | 0.9448 | 0.1861 | 0.0552 |

Post-training does not move mass into the unmeasured 7.6% of the mutation
space — if anything it moves slightly *away* from it. So the reward gains are
being realised on mutations the predictor has seen, which is exactly where
§5's per-position accuracy numbers say it is least trustworthy at the
within-position level. Any conditional metric above must be read together with
the 18–20% held-out coverage.

Held-out labels were used for analysis only. They were never used during
post-training, and no checkpoint was selected using them (fixed training
budgets throughout).

---

## 6. Figures

`results/figures/` (PDF + PNG), generated from saved results only.

- **Figure A** — training curves for mean activity, expected best-of-10,
  expected hypervolume and entropy, with the pretrained model as a dashed
  baseline. Read the three groups: the **η = 0 null (black)** moves the wrong
  way on every reward panel and *upward* on entropy; the **η = 3 runs (pink,
  cyan)** dominate the best-of-10 and hypervolume panels; the **η = 1
  marginal-reward runs (red, violet)** sit in between, which is the
  signal-strength story of §4.3 in one picture.
- **Figure B** — single-seed view at 1,000 steps. Left: expected best-of-N
  activity against budget. Middle: the gain over base ESM2 crosses over. Right:
  probability-weighted activity distributions on a log scale. Note this is the
  1,000-step endpoint of **one** seed, which §4.1 shows is past the point where
  best-of-N is stable — prefer Figure B2.
- **Figure B2** — **the clearest result in this report.** The same crossover at
  step 500 with all three seeds and bands showing the full seed range. The gain
  from mean-reward training falls monotonically with screening budget
  (+0.309 → +0.144) while the gain from best-of-N training rises monotonically
  (+0.020 → +0.414); the curves cross at N ≈ 5, just below the N = 10 the
  best-of-N model was trained for, and the seed ranges do not overlap at either
  end. Regenerate with:

  ```bash
  python plot_results.py --figures B2 --crossover-step 500 \
      --crossover-group "mean_activity=full_mean_activity,full_mean_activity_seed43,full_mean_activity_seed44" \
      --crossover-group "best_of_n=full_best_of_n,full_best_of_n_seed43,full_best_of_n_seed44" \
      --runs full_mean_activity --base full_base_esm2
  ```
- **Figure C** — multi-objective. The middle panel is the **median attainment
  surface** at N = 10 (for each activity level, the best expression attainable
  in a group of 10, median over 4,000 groups with common random numbers). A
  single sampled Pareto front over a discrete 6,916-point space collapses to two
  or three points and is uninformative, so it was replaced. All four methods
  nearly coincide, with scalarization marginally highest — consistent with the
  metric table.
- **Figure D** — diagnostics: per-position predictor accuracy on held-out labels
  (the scatter above), entropy change by position plotted against where base
  ESM2 was uncertain, and predicted activity across the sequence.

---

## 7. Known bugs and limitations

- **No bugs are currently known.** Two were found and fixed during bring-up: a
  device mismatch in `metrics.reward_quantile` (needle on CPU, data on GPU), and
  float32 literals in hand-computed tests being compared at float64 tolerance.
- The exact expected-hypervolume path builds an `A × B` survival grid
  (6,915 × 6,914 ≈ 47.8 M cells, ~0.4 GB in float64) and returns `None` above
  `max_cells`; the Monte-Carlo estimator is always available as a fallback.
- `--resume` re-instantiates the generator from `checkpoint_last` and restores
  the optimizer state, but the sampling RNG stream is re-seeded from
  `cfg.seed` rather than restored, so a resumed run is not bit-identical to an
  uninterrupted one.
- Mixed precision is bf16 autocast for rollouts and training forwards only;
  `enumerate_probabilities` deliberately runs in fp32 and returns float64, so
  every reported metric is full precision.
- Pilots are single-seed. Seeds 43 and 44 are configured but not run.
- `plot_results.py` Figure D's predictor-accuracy panel needs
  `data/measured_labels_fold0.csv`; it degrades to a placeholder without it.
- The user's global `~/.claude/CLAUDE.md` lists the Slurm accounts
  `-A scavenger-h200` / `-A azhanglab_h200`, which **no longer exist**. The
  working combination as of today is
  `-p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200`. Worth updating.

---

## 8. Outstanding tasks for the enzyme collaborator

1. **Fix the reward model's coverage problem.** The highest-value change. Either
   use the five-fold ensemble (`--folds all`) as the reward, or construct a
   reward model that holds out whole *positions*, so post-training cannot
   exploit memorised variants. All five folds are already scored over the full
   19L space (`data/predictions_fold{0..4}.csv`), so the ensemble reward is a
   one-line change to `predictions_csv`.
2. **Decide what "better" means biologically.** The predictor's two heads are
   relative log-ratio scores on differently normalised assays. The normalization
   bounds, hypervolume reference point `(0, 0)` and the activity/expression
   thresholds are all engineering choices that need a biologist's judgement.
3. **Validate the top candidates.** Export the highest-probability mutations per
   method from `mutation_distribution.csv` and check them against known
   structure/mechanism for OXDA (FAD binding site, catalytic residues) — a
   reward hacker will concentrate on positions the predictor is wrong about.
4. **Report per-position predictor reliability** and consider down-weighting or
   masking positions where held-out ρ is low or negative
   (`data/per_position_accuracy_fold0.csv`).
5. Replace the reward table with experimental measurements where they exist.

---

## 9. Recommended next experiments

Reordered after the full-budget runs. The first two are no longer "nice to
have" — they are needed before the Experiment B comparison means anything.

1. **Center the marginal reward.** Raising η to 3 reversed Experiment B (§4.4)
   and both improved *and* stabilized best-of-N (§4.1), so *something* about the
   reward-to-noise ratio matters. The original justification for this
   recommendation — that the `1` component is a harmful baseline carrying ~97%
   of the gradient — is withdrawn (§4.3): that component has zero population
   gradient. Centering is still worth testing, but now for a different and
   weaker reason: it does not change `Cov(ĝ, ∇CE)` at all, so it cannot change
   the population signal — it can only change the *finite-sample variance* of
   the estimator and how Adam scales it. That is a plausible but unverified
   mechanism. Two variants to test:
   - **center** the marginal reward (use `ĝ − mean(ĝ)`, allowing weights below
     1) so the reward-blind component cancels in expectation; or
   - normalize so the **mean weight is matched** across objectives (already
     logged as `weight_mean` in every `metrics.csv`), making matched-η a
     matched-effort comparison.

   Either one removes the problem at its root. Note that centering means
   allowing negative weights, which the brief deliberately excluded from v1 —
   this result is the argument for revisiting that.
2. **Re-run the Experiment A headline at matched mean weight, with seeds.**
   §4.1's three-seed table is at η = 1, where best-of-N is signal-starved; the
   single η = 3 run suggests the measured advantage is substantially
   understated. The crossover (Figure B2) should also be regenerated this way.
3. **Settle the training budget.** Reward gain plateaus at ~400–500 steps while
   entropy keeps falling (§4.5). Run the main comparison at 500 steps with three
   seeds; it is also where best-of-N is still stable. 1,000 steps costs diversity
   for no reward.
4. **Five-fold ensemble reward** (`configs/ensemble_*.yaml`, table already
   built). Tests whether the ranking of objectives survives a reward model that
   has not memorised three quarters of the search space (§5).
5. **η sweep {0.1, 0.5, 1, 3}** at the chosen budget. The η = 0 end is already
   done (§4.2) and settled the self-distillation question; what remains is
   whether gains are monotone in η or peak somewhere, and the η = 3 re-test
   above is the first point of that curve. Rerun the η = 0 null alongside any
   future change to the algorithm — it is the control the reward gain is
   measured against, and it is not stationary.
6. **Screening-budget ablation** on best-of-N: train with N ∈ {1, 5, 10, 20, 50}
   and evaluate the whole best-of-N curve. If the theory is right, training-N
   should determine where on the curve each model wins. This is the cleanest
   available test of the distribution-level claim and the pilot already shows the
   crossover shape (Figure B, middle panel).
7. **Entropy or KL regularization.** §4.5 shows the simplest form collapses the
   conditional distribution from ~9 to ~2.2 effective substitutions per position.
   The brief deliberately excluded these for v1; the data now motivates adding
   them.
8. **Held-out-only evaluation**: score each post-trained model's probability mass
   against fold-0 **test** labels alone, reporting the 18.4% coverage alongside,
   to see whether predictor-reward gains survive on honest data.

## 10. Reproducing everything

```bash
# 1. reward table (needs the predictor archive + env_multifit)
python scripts/prepare_rewards.py \
    --predictor-dir /path/to/multifit_OXDA_RHOTO_for_fred --fold 0

# 2. tests
./env/bin/python -m pytest tests/ -q

# 3. all pilots + the base ESM2 baseline
bash scripts/run_pilots.sh                        # 100 steps
STEPS=1000 bash scripts/run_pilots.sh             # full budget

# 4. figures
python plot_results.py \
    --runs full_mean_activity full_best_of_n full_scalarized full_hypervolume \
           full_mean_expression full_eta0_null \
    --base full_base_esm2 --out results/figures

# the crossover figure: reads the N sweep at step 500 and bands the seed range
python plot_results.py --figures B2 --crossover-step 500 \
    --crossover-group "mean_activity=full_mean_activity,full_mean_activity_seed43,full_mean_activity_seed44" \
    --crossover-group "best_of_n=full_best_of_n,full_best_of_n_seed43,full_best_of_n_seed44" \
    --runs full_mean_activity --base full_base_esm2

# 5. predictor generalization analysis, scored under all five folds
python scripts/predictor_analysis.py \
    --runs results/full_mean_activity results/full_best_of_n \
           results/full_scalarized results/full_hypervolume results/full_eta0_null \
    --base results/full_base_esm2 --fold 0 --other-folds 0 1 2 3 4 \
    --out results/predictor_analysis_full.json

# 6. cross-seed summary table
python scripts/summarize_runs.py --runs results/full_* \
    --baseline results/full_base_esm2 --markdown
```

Exact per-run provenance (seed, model, predictor checkpoint and fold, reward
table sha256, code version, hardware, dependency versions) is in
`results/<run>/run_metadata.json`.
