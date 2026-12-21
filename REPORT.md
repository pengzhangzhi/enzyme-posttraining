# Initial report — post-training ESM2 for OXDA_RHOTO discovery objectives

Date: 2026-12-21. Hardware: 1 × NVIDIA H200 (141 GB), Duke DCC
`scavenger-h200`. Code: this repository.

This report separates **verified results** from **hypotheses and speculation**.
Anything not marked as verified is an observation or a guess.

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

## 4. Pilot results

All five objectives were post-trained from the **same** pretrained ESM2-35M
checkpoint with identical budgets, optimizer settings, batch size and η:
100 steps, B = 256, AdamW lr 1e-5 (constant, wd 0), η = 1.0, N = 10, M = 32,
temperature 1.0, seed 42, bf16 rollouts. Each run took 65–86 s on one H200.
Base ESM2 is the same checkpoint with no post-training.

Every number below is **exact** (enumerated over the full 19L distribution),
except `expected_hypervolume_N10`, which is Monte Carlo with 10,000 groups and
common random numbers; its exact counterpart is given beside it and agrees to
~1e-3.

| metric | Base ESM2 | Mean reward | **Best-of-10** | Scalarized | **Hypervolume** | Mean expression |
|---|---|---|---|---|---|---|
| mean activity | −0.9759 | **−0.8503** | −0.9434 | −0.8692 | −0.9691 | −0.9142 |
| mean expression | −0.7793 | −0.6621 | −0.7581 | −0.6120 | −0.7653 | **−0.6219** |
| **E[best-of-10 activity]** | 1.0049 | 1.0586 | **1.0910** | 1.0829 | 1.0405 | 1.0359 |
| E[best-of-100 activity] | 2.2917 | 2.3286 | 2.3533 | **2.3911** | 2.3036 | 2.3261 |
| activity p90 | 0.6793 | 0.7277 | **0.8027** | 0.7509 | 0.7406 | 0.7020 |
| activity p99 | 1.7433 | 1.7319 | **1.8109** | 1.7319 | 1.7433 | 1.7319 |
| **E[HV of 10]** (MC) | 0.4522 | 0.4573 | 0.4576 | **0.4596** | 0.4562 | 0.4560 |
| E[HV of 10] (exact) | 0.4510 | 0.4564 | 0.4567 | **0.4587** | 0.4554 | 0.4553 |
| joint entropy (nats) | 8.1143 | 7.5994 | 7.9351 | 7.6920 | 7.9975 | 7.6619 |
| effective substitutions / position | 9.181 | 5.486 | 7.675 | 6.018 | 8.169 | 5.840 |

Sanity check that held: `E[best-of-1 activity]` equals `mean activity` to every
printed digit for all six models, as it must.

### Experiment A — **the hypothesis is supported** (pilot-scale)

Mean-reward and best-of-N post-training dissociate in exactly the predicted
direction, and the separation is consistent across four independent tail
statistics:

| | mean activity | E[best-of-10] | activity p90 | activity p99 | E[best-of-100] |
|---|---|---|---|---|---|
| Mean reward wins the **mean** | **+0.126** | +0.054 | +0.048 | −0.001 | +0.037 |
| Best-of-10 wins the **tail** | +0.033 | **+0.086** | **+0.123** | **+0.068** | **+0.062** |

*(changes vs Base ESM2)*

Mean-reward post-training produces the largest gain in mean activity and the
*smaller* gain in expected best-of-10; best-of-N post-training does the
opposite, raising the 90th and 99th percentiles and the expected maximum at
every budget N ≥ 2 while moving the mean only a quarter as much. Best-of-N also
retains substantially more entropy (7.94 vs 7.60 nats; 7.7 vs 5.5 effective
substitutions per position) — it concentrates on fewer, higher-reward
substitutions rather than sharpening the bulk of the distribution.

This is the behaviour the distribution-level theory predicts: optimizing the
expected maximum is not the same as optimizing the mean, and the marginal-reward
weighting is enough to tell them apart.

### Experiment B — **the hypothesis is NOT supported** (pilot-scale)

Fixed 0.5/0.5 scalarization achieved the **highest** expected hypervolume of 10
mutants (0.4587 exact) — above the hypervolume objective itself (0.4554), and
above both single-objective runs. Hypervolume post-training produced the
*smallest* distributional change of any objective (entropy 8.00 vs base 8.11).

A hypothesis for why, **not verified**: with reference point (0, 0) and
normalized rewards, a candidate's marginal hypervolume contribution against 9
others is small and concentrated on the few candidates that extend the current
front, so after min-max normalization most of the batch receives weight ≈ 1 and
the effective learning signal is much weaker than for scalarization, where every
sample carries a graded weight. If that is the cause, the fixes to try are a
larger η for this objective, a longer budget, or a reference point placed at the
lower end of the observed range rather than at (0, 0). This needs testing before
anyone believes it.

Two honest framings to keep: the hypervolume spread across all methods is small
(0.4510 → 0.4596, ~1.9% of base), and these are single-seed 100-step pilots. The
Experiment A separation is large and consistent across metrics; the Experiment B
ordering is not something to build a claim on either way yet.

### Two observations from the training curves (Figure A)

- **Every metric was still improving at step 100** for every objective. The
  pilots are budget-limited, not converged, which is the main reason to run the
  full 1,000-step comparison before drawing conclusions.
- **Hypervolume post-training did not raise the individual means.** Its expected
  hypervolume rose monotonically while its mean activity *fell slightly* between
  step 25 and step 100 (−0.9570 → −0.9691). This is the behaviour the brief
  warned against promising: maximizing hypervolume need not increase the mean of
  either property, and here it did not.

### What the pipeline checks confirmed

- Training loss finite throughout; gradient norms stable at ≈4–6 with no spikes.
- Weights occupied exactly [1.00, 2.00] every step, as η = 1 requires.
- The model's probabilities genuinely changed (entropy 8.11 → 7.60–8.00; mean
  activity moved for every objective).
- Entropy declined gradually rather than collapsing; 224–242 of 256 sampled
  mutations were unique per batch at step 100.
- Expected predicted activity improved for **every** objective, including the
  two that do not optimize activity directly.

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

### Coverage of the generated distribution — **verified**

For the mean-reward model, 95.9 % of generated probability mass lands on
mutations that have *some* measured label, but only **18.4 %** on honestly
held-out ones. Conditional-on-measured metrics therefore describe almost the
whole distribution; conditional-on-held-out metrics describe less than a fifth
of it, and are reported with that coverage attached in
`results/predictor_analysis_fold0.json`.

### The improvement does transfer across folds — **verified, with a caveat**

Mean-reward post-training was scored under the other folds' predictors
(all five folds are cached over the full 19L space):

| reward used for evaluation | Δ mean activity vs base | Δ mean expression vs base |
|---|---|---|
| fold 0 (**the training reward**) | +0.1256 | +0.1172 |
| fold 1 | +0.1263 | +0.1023 |
| fold 2 | +0.1415 | +0.1162 |

The gain is not an artefact of the particular fold being optimized. **Caveat:**
the five cross-validation folds share 4/5 of their training data, so this is a
consistency check, not independent validation.

Held-out labels were used for analysis only. They were never used during
post-training, and no checkpoint was selected using them (fixed training
budgets throughout).

---

## 6. Figures

`results/figures/` (PDF + PNG), generated from saved results only.

- **Figure A** — training curves for mean activity, expected best-of-10,
  expected hypervolume and entropy, with the pretrained model as a dashed
  baseline.
- **Figure B** — the clearest result in this report. Left: expected best-of-N
  activity against budget. **Middle: the gain over base ESM2 crosses over.**
  Mean-reward post-training wins at N = 1 and decays with N; best-of-10
  post-training starts lower and peaks at N ≈ 10–20 — the budget it was trained
  for — crossing mean reward at N ≈ 5. Right: probability-weighted activity
  distributions on a log scale.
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

In priority order.

1. **1,000 steps × 3 seeds for all objectives** (~25 GPU-minutes total at the
   measured throughput). This is the main comparison and the pilots are too
   short to separate the methods confidently.
2. **η sweep {0, 0.1, 0.5, 1, 3}** at the full budget. η = 0 is the essential
   null: it isolates how much of any change is reward-driven versus plain
   self-training sharpening.
3. **Five-fold-ensemble reward** vs single fold, same objectives. Directly
   addresses the coverage problem in section 5, and tests whether the ranking of
   objectives is robust to the reward model.
4. **Screening-budget ablation** on the best-of-N objective: train with
   N ∈ {1, 5, 10, 20, 50} and evaluate the whole best-of-N curve. If the theory
   is right, training-N should determine where on the curve a model wins; this
   is the cleanest test of the paper's distribution-level claim.
5. **Reference groups M ∈ {8, 32, 128}** — cheap, and tells you how much
   estimator variance matters.
6. **Held-out-evaluation reward**: evaluate every post-trained model's
   probability mass against the fold-0 **test** labels only, reporting coverage
   alongside, to see whether predictor-reward gains survive on honest data.

---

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
    --runs pilot_mean_activity pilot_best_of_n pilot_scalarized pilot_hypervolume \
    --base pilot_base_esm2 --out results/figures

# 5. predictor generalization analysis
python scripts/predictor_analysis.py \
    --runs results/pilot_mean_activity results/pilot_best_of_n \
           results/pilot_scalarized results/pilot_hypervolume \
    --base results/pilot_base_esm2 --fold 0 \
    --out results/predictor_analysis_fold0.json
```

Exact per-run provenance (seed, model, predictor checkpoint and fold, reward
table sha256, code version, hardware, dependency versions) is in
`results/<run>/run_metadata.json`.
