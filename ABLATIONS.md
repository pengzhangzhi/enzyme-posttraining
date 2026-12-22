# Ablations: how and why the post-training procedure works

Companion to `REPORT.md`, which covers the original four-objective study.
This report is organised around the scientific questions, not the run list.

**Status: in progress.** Sections are marked **verified** (measured, with the
command that produced the number), **partial** (some arms still running) or
**pending**. Hypotheses are labelled as such and kept separate from
measurements throughout. Every number below is in *predictor* units; see
`REPORT.md` §5 for why a predictor gain is not a biological gain.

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

### Main result -- **verified**

| | previous best | Phase 2 best | config | gain |
|---|---:|---:|---|---:|
| E[best-of-10] | 1.438 | **1.592** | eta=100, lr 1e-5, 500 steps | +10.7% |
| E[HV@10] | 0.49214 | **0.513** | eta=60, lr 1e-5, 500 steps | +4.2% |

eta sweep at step 500, single seed (`scripts/sweep_table.py`):

| eta | 3 | 5 | 10 | 20 | 40 | 60 | 100 |
|---|---|---|---|---|---|---|---|
| E[best-of-10] | 1.401 | 1.487 | 1.495 | 1.562 | 1.554 | 1.566 | **1.592** |
| E[HV@10] | 0.4867 | 0.4934 | 0.5045 | 0.5097 | 0.5096 | **0.5131** | 0.5102 |

Learning rate at eta = 20, step 500:

| lr | 3e-6 | **1e-5** | 3e-5 |
|---|---|---|---|
| E[best-of-10] | 1.490 | **1.562** | 1.527 |
| E[HV@10] | 0.5009 | **0.5097** | 0.5072 |

### Interpretation

Two observations, stated at the strength the evidence supports.

1. **The eta = 3 numbers in the draft were substantially under-tuned.** Most
   of the gain is already reached by eta = 20; going to 60-100 adds little and
   the ordering between 20, 40, 60 and 100 is within what one seed can
   resolve. The honest summary is a **broad plateau above eta ~ 20**, not a
   peak at 100.
2. **lr 1e-5 is correct for both.** It was not tuned to these objectives
   originally, so this is a coincidence rather than a prior result.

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

### Main result -- **partial** (N_train 1, 5, 10 complete; 20 and 50 running)

| N_train | E[best-of-10] | mean activity | joint entropy | frac. of batch with g = 0 |
|---|---:|---:|---:|---:|
| 1 (= mean reward) | 1.369 | **-0.286** | 6.289 | **0.000** |
| 5 | 1.544 | -0.369 | 6.300 | 0.380 |
| 10 | **1.562** | -0.666 | 6.554 | 0.652 |

### Interpretation -- preliminary

A **double dissociation** on the three budgets measured so far: `N_train = 1`
gives the best *mean* activity and the worst *tail*; `N_train = 10` gives the
best tail and the worst mean. Each objective wins on the statistic it was
asked to optimise and loses on the other. That is the controllability claim in
its cleanest form, and it is not an artefact of tuning, since all three share
one configuration.

It also exposes the mechanism cleanly. The fraction of the batch receiving
**zero** marginal reward rises monotonically with `N_train` (0.000, 0.380,
0.652), because a best-of-N candidate scores above zero only if it beats the
maximum of its reference group. Larger `N_train` means a higher bar and a
sparser reward.

### Note on a diagnostic that does not mean what it appears to

`weight_mean` at `N_train = 1` is 9.71 (of a possible 21) against 1.53 at
`N_train = 10`. Read naively that is "6x more signal". It is not: by the
identity `E[g * grad CE] = Cov(g, grad CE)` the *mean* of g contributes
nothing to the population gradient. What `weight_mean` is actually tracking
here is the **density** of g -- `N_train = 1` has no zeros at all. See
`REPORT.md` §4.3 for the correction and Experiment 3 for the direct
measurement.

### Limitations

Single seed. `N_train` 20 and 50 are still running, so the cross-budget matrix
(Figure 1) is not yet meaningful -- in particular, whether each model wins at
*its own* budget is exactly the question, and it is **not** assumed here.

---

## 2. Experiment 2: on-policy versus fixed marginal rewards

**Status: running.** Four arms at eta = 60 on the hypervolume objective,
identical in every respect but the reference distribution: on-policy (ours),
fixed (drawn once from the pretrained generator), and periodic refresh every
25 and every 100 steps. All four keep numbered snapshots every 100 steps so
that `scripts/track_marginal_rewards.py` can recompute the *exact population*
marginal contribution of fixed representative mutations along each trajectory.

---

## 3. Experiment 3: reward strength and optimisation dynamics

**Status: pending.** `scripts/gradient_diagnostics.py` is implemented and
tested; it measures `grad(loss_self)` and `grad(loss_reward)` separately over
independent on-policy batches at full parameter resolution, reporting norms,
batch-to-batch covariance trace, SNR and cosine similarity, without ever
stepping the optimizer.

The two population identities this experiment is built around were verified
numerically on an enumerated 7-way categorical (agreement 3.2e-8 and 1.5e-8):

```
E_{x~p}[ grad CE(x) ]      = 0
E_{x~p}[ g(x) grad CE(x) ] = Cov( g(x), grad CE(x) )
```

The first says the uniform `1` in `1 + eta*g` has **zero population gradient**,
so observed eta = 0 drift must come from finite-sample noise and the optimizer
rather than from a systematically harmful direction. The second says the mean
of g is irrelevant and only its variation carries signal.

---

## 4. Experiment 4: exact versus approximate marginal rewards

**Status: harness complete, runs pending.** `exact_rewards.py` computes the
population marginal reward in closed form on the enumerated landscape:

* best-of-N: `E[max(0, r - max of N-1 draws)] = integral_0^r F(s^-)^(N-1) ds`,
  a finite sum over the distinct support values.
* hypervolume: a 2-D prefix sum of `dx dy (1 - S_ab)^(N-1)` over the survival
  grid, giving every candidate in one pass.

Both were verified against Monte Carlo (agreement < 5e-3 at moderate sample
counts; the best-of-N residual falls as `1/sqrt(T)` to 3.1e-5 at T = 1.6e6),
and both reduce exactly to the N = 1 case.

`scripts/estimator_accuracy.py` scores the M-reference-group estimator against
this ground truth, reporting error **before** min-max normalisation (the
estimation error proper) and **after** (what the loss sees), since min-max is
batch-dependent and contributes error of its own.

---

## 5. Experiment 5: ablation of reward weighting

**Status: pending** (lowest priority, as specified). The `weighting` config
knob is implemented and tested for `affine` (ours), `pure` (g alone, skipping
all-zero batches) and `exp`; `none` reuses the existing eta = 0 null control.

---

## 6. Reproducing this

```bash
# Phase 2 eta sweep
./env/bin/python scripts/gen_sweep.py bon eta=5,10,20,40,60,100
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/bon_eta*.yaml

# Experiment 1
./env/bin/python scripts/gen_sweep.py bon N=1,5,10,20,50 eta=20
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/bon_N*_eta20.yaml

# Experiment 2
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/hv_ref_*.yaml

# tables and figures
./env/bin/python scripts/sweep_table.py --metric bon --step 500 --markdown results/bon_*
./env/bin/python plot_ablations.py eta --runs results/bon_eta* --metric bon
```
