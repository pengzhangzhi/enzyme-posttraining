# Phase 5 adversarial audit — `/work/zp70/enzyme-posttraining` @ 6c0480b

Read-only. Nothing in the repo was modified. All numbers below were recomputed from the
committed CSV/JSON artifacts or by importing the Phase-5 modules; file:line references are
to the tree at HEAD 6c0480b.

Scratch scripts: `/tmp/claude-1539257/s/433644600866/scratchpad/q1.py`, `q1b.py`, `q2.py`,
`q3.py`, `q4b.py`.

---

## Verdict table

| # | Reviewer concern | Verdict |
|---|---|---|
| 1 | GRPO clipping inactive | **PARTIALLY CONFIRMED** (ratio is not identically 1, but the clip never binds — 0 of 204,800 sample-updates clipped) |
| 2 | Optimizer main effect cancels | **CONFIRMED** (361x -> 7.8x; 2.4x–361x -> 1.8x–9.8x) |
| 3 | Inconsistent seed inclusion changes the OXDA ranking | **REFUTED as to ordering, CONFIRMED as to margin** (ordering survives the common seed set; the winning margins are inside seed noise and ~40–50% of the Table-A margin is a seed-42 artifact) |
| 4 | Step-500 vs step-2000 contamination | **(a) CONFIRMED, (b)+(c) REFUTED** — but the concern as filed is the wrong one: **budget-matched 500-step seed-42 runs of both excluded arms exist, are certified `directly_comparable = yes`, were silently left out, and restoring them flips the OXDA winner of Main Table A away from "Ours"** (§4.3) |
| 5 | Exact vs Monte Carlo mixed | **REFUTED for every Phase-5 table** (all exact), with a live name-collision hazard quantified in §5.3 |

Plus six further problems in §6, three of which (§6.1 GRPO's doubled gradient steps, §6.2
survivorship in "steps to 90%", §6.3 paired-vs-unpaired sign reversal at matched drift)
directly invalidate headline rows of Experiment A.

**Ranked by how much damage they do at review:**

1. §4.3 — the dropped budget-matched seed-42 runs flip Main Table A's OXDA winner.
2. §2 — the 361x / "2.4x–361x" headline is a cancellation artifact; 1.8x–9.8x is the
   non-cancelling answer, and `statistical_summary.csv` in the same directory already
   contradicts it.
3. §6.1 + §7 — GRPO silently gets 2x the gradient steps. Re-running with `n_inner = 1`
   **reverses** GRPO's win over `ours` on best-of-N and hypervolume and collapses its KL
   drift to `ours`' level, so both halves of Experiment A's headline (the GRPO win *and* the
   drift explanation for it) are artifacts of one untuned integer.
4. §6.3 — an unfavourable matched-drift result (ours loses to REINFORCE, p = 1e-5) is
   reported with the opposite sign by switching from paired tests to column means.
5. §6.4 — `ours` searched a 7-point eta grid up to 800; three competitors searched 3–6
   points capped at 100 and selected their boundary value. Never disclosed.
6. §6.2 — "steps to 90%" averages over n = 17 to 54 without showing n.

---

## 1. Inactive GRPO clipping — PARTIALLY CONFIRMED

### 1.1 `n_inner` is real, so `logp_old` *is* stale — on half the updates

`RunConfig.n_inner: int = 2` (`scripts/baselines/optimizers.py:104`) and it is used:

```
optimizers.py:252   logp_old = torch.log_softmax(logits, 0)
optimizers.py:257   n_inner = cfg.n_inner if cfg.arm == "grpo" else 1
optimizers.py:258   for _ in range(n_inner):
optimizers.py:261       loss = _loss(cfg.arm, logp, samples, g, cfg, logp_old=logp_old)
```

`n_inner` is never overridden by `run_benchmark.py` (it only injects the tuned
hyperparameter, `run_benchmark.py:60-62`), so the reported grid ran GRPO at `n_inner = 2`.
The reviewer's premise that every update is fresh on-policy is therefore **wrong for inner
step 2**: `logp_old` is one Adam step stale there.

### 1.2 But the clip is a numerical no-op

Instrumented replay of the exact reported configuration (dense, landscape seed 0, train
seed 0, best_of_n, 400 steps, lr 0.01, batch 256, tuned `clip = 0.1`), `q1.py`:

| inner step | min ratio | max ratio | max \|ratio − 1\| | samples clipped |
|---|---|---|---|---|
| 0 | 1.000000 | 1.000000 | **0.0e+00** (bitwise) | 0 / 102,400 |
| 1 | 0.977816 | 1.022882 | **2.29e-02** | 0 / 102,400 |

Inner step 0 has `ratio == 1` exactly (bitwise), so `min(unclipped, clipped) = unclipped`
and the clip is structurally dead. Inner step 1 wanders at most 2.3% from 1, i.e. a factor
of **4.4 inside the tightest clip on the grid** (0.1). Zero of 204,800 sample-updates were
clipped.

Independent confirmation from the repo's own tuning artifact: `tuned_hyperparameters.json`
records `grpo` grid-mean improvement as `0.42016411696738104` for clip ∈ {0.1, 0.2, 0.4}
— **bit-identical to 17 significant figures across all 120 tuning runs**. That is only
possible if the clip never binds in any tuning run either. BASELINES.md does say this
("GRPO's clip grid was perfectly flat ... clipping is inert here"), so the authors knew;
the problem is what they did *not* draw from it (§1.4).

### 1.3 What the `grpo` arm actually is

With the clip inert, the loss is `-mean(ratio * adv)` with `adv = (g - mean g) / std(g)`.
At inner step 0, `ratio ≡ 1` and `d ratio/dθ = ratio · ∇logp`, so the gradient is exactly
that of `-mean(adv · logp[samples])`. Therefore:

> **The `grpo` arm is std-normalized-advantage REINFORCE, run for two Adam steps per
> rollout, the second step carrying an importance weight that never leaves [0.978, 1.023].**

It contains no PPO mechanism that is active, no KL penalty, and no reference policy. The
only two things separating it from the `reinforce` arm are (i) division of the advantage by
the batch std and (ii) **2x the number of optimizer steps** (§6.1). Calling it "GRPO" in a
baseline table overstates what was implemented; "REINFORCE + advantage z-scoring, 2 inner
epochs" is the honest label.

### 1.4 A second, unreported consequence

`_grad_diagnostics` calls the loss with `logp_old=logp` (`optimizers.py:176`), i.e. with
`ratio ≡ 1` and a single inner step. So every GRPO number in `gradient_alignment.csv` and
in BASELINES.md §4's bias/variance table characterizes **single-step z-scored REINFORCE**,
not the two-inner-step arm that produced the performance numbers. The diagnostics and the
results describe different estimators.

---

## 2. Cancellation in the optimizer main effect — CONFIRMED

### 2.1 The definition does cancel

```
analyze_benchmark.py:169   obj_effect = float(piv.mean(axis=0).max() - piv.mean(axis=0).min())
analyze_benchmark.py:170   opt_effect = float(piv.mean(axis=1).max() - piv.mean(axis=1).min())
```

`piv` is `arm x objective`, so `opt_effect` is the range of **row means averaged over the
three trained objectives**. Signed per-objective gaps recomputed from
`benchmark_summary.csv` (54 paired replicates per cell, `q2.py`):

| downstream metric | gap @ mean_activity | gap @ best_of_n | gap @ hypervolume | reported `opt_effect` |
|---|---|---|---|---|
| PAB@10 | **−0.01979** | +0.00955 | +0.01111 | 0.00029 |
| E[HV@10] | **−0.02594** | +0.01041 | +0.02579 | 0.00342 |
| E[best-of-10] | **−0.03342** | +0.02448 | +0.01778 | 0.00295 |
| E[activity] | **−0.03579** | +0.14846 | +0.08806 | 0.06691 |

(gap = `ours` − `reinforce`.) The sign pattern is perfectly systematic: `ours` loses under
`mean_activity` and wins under both discovery objectives, on all four metrics. The averaging
in line 170 is exactly what annihilates it. For PAB@10 the three gaps sum to +0.00087, and
0.00087/3 = 0.00029 — **the headline 361x denominator is nothing but that cancellation.**

### 2.2 Non-cancelling recomputation

| downstream metric | obj effect | ratio as published | mean \|per-objective gap\| | **ratio** | max \|gap\| | **ratio** |
|---|---|---|---|---|---|---|
| PAB@10 (primary) | 0.10463 | **361.2x** | 0.01348 | **7.8x** | 0.01979 | **5.3x** |
| E[HV@10] | 0.20368 | 59.6x | 0.02071 | **9.8x** | 0.02594 | 7.9x |
| E[best-of-10] | 0.05956 | 20.2x | 0.02522 | **2.4x** | 0.03342 | 1.8x |
| E[activity] | 0.15905 | 2.4x | 0.09077 | **1.8x** | 0.14846 | 1.1x |

(The objective effect is unchanged by the non-cancelling treatment: computing it
within-optimizer and averaging gives bit-identical values, because the objective ordering is
the same under both optimizers. So the asymmetry is entirely in the denominator.)

**The headline range "2.4x to 361x" becomes "1.8x to 9.8x" (mean-abs) or "1.1x to 7.9x"
(max-abs). The claim "the optimizer accounts for almost none of it" does not survive.**
On E[activity] the optimizer effect is 93% of the objective effect; one more percent and the
claim reverses sign.

### 2.3 The repo's own statistics already refute the 361x

`statistical_summary.csv`, family `B-optimizer-effect` — the per-objective optimizer effects
that line 170 averages away:

| cell | mean paired diff | p (paired t) | d_z | wins |
|---|---|---|---|---|
| [mean_activity] ours vs reinforce -> PAB@10 | −0.01979 | 9e-05 | −0.58 | 15 / 39 |
| [hypervolume] ours vs reinforce -> PAB@10 | +0.01111 | 1e-06 | +0.74 | 52 / 2 |
| [mean_activity] ours vs reinforce -> E[activity] | −0.03579 | <1e-5 | −0.84 | 9 / 45 |
| [best_of_n] ours vs reinforce -> E[activity] | +0.14846 | <1e-5 | **+2.21** | 54 / 0 |
| [hypervolume] ours vs reinforce -> E[activity] | +0.08806 | <1e-5 | +1.33 | 52 / 2 |

10 of 12 (objective x metric) optimizer comparisons are significant at p < 0.06, nine at
p < 0.001, with |d_z| up to 2.21. **A Phase-5 artifact committed in the same directory
reports the optimizer effect as large and highly significant while `effect_sizes.json`
reports it as 0.0003 and BASELINES.md calls it "almost none".** A reviewer who opens
`statistical_summary.csv` finds the contradiction in one minute.

### 2.4 The additive model is also the wrong model

BASELINES.md's own numbers make the point: max |interaction| = 0.0100 on PAB@10 against an
"optimizer main effect" of 0.0003 — **35x larger**, not the "roughly 6x" the report
concedes for best-of-N. When the interaction dominates the main effect by 35x, the main
effect is not an interpretable quantity, and the ratio built on it is not a measurement.

### 2.5 The primary metric was never trained

`run_benchmark.py:41` — `OBJECTIVES = ("mean_activity", "best_of_n", "hypervolume")`. The
paper's primary metric, PAB@10, is **not among the trained objectives in the controlled
benchmark**. The 361x headline therefore describes the effect of choosing between
`mean_activity` and `hypervolume` as measured on a third objective nobody optimized. The
paper's own objective (`preference_best_of_n`) has zero runs in the 1,296-run grid, even
though `optimizers.py`/`categorical_benchmark.py` implement it (`exact_pab`,
`categorical_benchmark.py:225`). Describing PAB@10 as "the paper's primary metric" in a
table whose row factor excludes the paper's method is the kind of thing a reviewer circles.

---

## 3. Inconsistent seed inclusion — REFUTED as to ordering, CONFIRMED as to margin

### 3.1 The counts are as the reviewer states

From `retro_per_run.csv`, OXDA column: uniform n=1 (analytic, deterministic), pretrained
n=1, mean-reward n=3 (42/43/44), scalarization n=3 (42/43/44), max@k n=2 (43/44),
hypervolume n=7 (43–49), ours n=8 (42–49). Hard-coded in `retro_cross_enzyme.py:69-81`.

### 3.2 Ordering is robust; the margins are not

Recomputed on the intersection of seeds (`q3.py`). {43,44} is the only seed set common to
every trained arm; {42,43,44} is the reviewer's suggestion.

**Table A (expected best-of-10):**

| method | all seeds | rank | seeds 42/43/44 | rank | seeds 43/44 | rank |
|---|---|---|---|---|---|---|
| Uniform | 0.67333 | 7 | 0.67333 | 7 | 0.67333 | 7 |
| Pretrained | 0.71745 | 6 | 0.71745 | 6 | 0.71745 | 6 |
| Expected reward max. | 0.75460 | 4 | 0.75460 | 4 | 0.75387 | 4 |
| Equal-weight scalarization | 0.75456 | 5 | 0.75456 | 5 | 0.75380 | 5 |
| Max@k / best-of-N | 0.77336 | 2 | 0.77336 | 2 | 0.77336 | 2 |
| Hypervolume FT | 0.77317 | 3 | 0.77196 | 3 | 0.77196 | 3 |
| **Ours** | **0.77418** | **1** | **0.77455** | **1** | **0.77383** | **1** |

**Table B (expected HV@10):** identical conclusion — the order
Uniform < Pretrained < MeanRwd < Scalarized < Max@k < HV-FT < Ours holds on all seeds, on
{42,43,44} and on {43,44}. **No ordering changes. Concern 3 as filed is refuted.**

### 3.3 Why it is still a problem

1. **The margins are inside seed noise.** Table A OXDA: Ours − Max@k = **+0.00082**,
   Welch p = **0.536** (n=8 vs n=2). Table B: Ours − HV-FT = **+0.00152**, Welch
   p = **0.102** (n=8 vs n=7). Both are **bolded as wins** in `main_tables.tex`
   (`cross_enzyme_tables.py:129-132`, bolding by `np.isclose(v, best[t])` with no
   uncertainty test). Neither is a statistically supportable win.
2. **Subset sensitivity dwarfs the margins.** For `ours` (8 seeds), every C(8,2) 2-seed
   subset mean spans [0.77229, 0.77581] on best-of-10 — a spread of 0.00351, **4.3x the
   winning margin**; on HV@10, [0.50906, 0.51343], spread 0.00437, **2.9x the margin**. For
   `hv_eta60` (7 seeds) the C(7,2) span is [0.77154, 0.77487] on best-of-10, which brackets
   Max@k's 0.77336. So yes — the 7- and 8-seed arms absolutely would have different means on
   a different 2 or 3 seeds, by more than the gaps the table is reporting.
3. **The seed asymmetry is not neutral: there is a reproducible seed-42 bonus.** Seed 42
   minus mean(43,44) on best-of-10: mean-reward **+0.00220**, scalarization **+0.00229**,
   ours **+0.00217** — the same +0.0022 for every arm that has a seed-42 run. `ours` keeps
   its seed-42 run; Max@k and HV-FT had theirs removed. On a +0.00082 margin, that
   asymmetry is worth roughly +0.0004 to +0.0011 to `ours`, i.e. **about half to all of the
   Table-A win**. On the common seed set the margin shrinks from +0.00082 to +0.00047.

---

## 4. Step-500 vs step-2000 — (a) CONFIRMED, (b)/(c) REFUTED, plus a worse finding

### 4.1 (a) The two runs really are at 2,000 steps — confirmed

`results/bon_eta100/config.yaml`: `num_steps: 2000`, `seed: 42`, `objective: best_of_n`,
`eta: 100.0`; last row of `metrics.csv` is step 2000 (2,042 rows).
`results/hv_eta60/config.yaml`: `num_steps: 2000`, `seed: 42`, `objective: hypervolume`,
`eta: 60.0`; last metrics step 2000 (2,052 rows). Both exported
`mutation_distribution.csv` is the step-2000 law (only `checkpoint_last` exists on disk).
Exclusion is correct and is recorded (`retro_excluded.json`,
`retro_cross_enzyme.py:91-98`).

### 4.2 (b) and (c) — no leakage, refuted

Cross-checking the 89 run directories used by `retro_per_run.csv` against
`baseline_inventory.csv.directly_comparable`:

* 83 `yes`, 6 `reference`. **Zero `no`, zero `step-pinned`.**
* `retro_per_run.csv.train_steps` takes exactly two values: 500 (83 runs) and 0 (12
  reference rows = 6 analytic uniform + 6 pretrained).
* `train_steps_config == train_steps_reached` for every used run (no resumes).
* All 18 `step-pinned` runs in the inventory (`bon_eta{20,60,100}`, `hv_eta{20,60,100}`,
  `full_*`, `eta3_*`) are absent from the main tables.

Two defects in the inventory itself, though:

* `audit_baselines.py:180` sets `checkpoint_step = 500` for every `step-pinned` run, and
  `notes` says "compare only at step 500". **No step-500 checkpoint exists for any of
  them** — `ls results/bon_eta100` shows only `checkpoint_last`, and only runs like
  `hv_ref_fixed` have `checkpoint_step00500/`. The column asserts an artifact that is not on
  disk, so the "comparable when pinned" category is not actionable for the distribution-based
  metrics the Phase-5 tables use.
* Ordering bug at `audit_baselines.py:136-141`: `steps != 500` first sets `comparable =
  "no"`, then `reached > 500` **overwrites it with `"step-pinned"`**. A run that was
  *configured* for 2,000 steps (never resumed) is therefore labelled "resumed to step N".
  `bon_eta100`/`hv_eta60` have `num_steps: 2000` in config — they were configured long, not
  resumed — yet BASELINES.md, `retro_cross_enzyme.py:17-23` and `retro_excluded.json` all
  describe them as "resumed to 2,000 steps". The stated provenance is wrong (the exclusion
  decision is still right).

### 4.3 The finding that matters: budget-matched seed-42 runs exist and were silently dropped

`baseline_inventory.csv` contains:

| run | objective | eta | seed | num_steps | reached | `directly_comparable` | used in main tables? |
|---|---|---|---|---|---|---|---|
| `results/bon_eta100` | best_of_n | 100 | 42 | 2000 | 2000 | step-pinned | no (excluded, stated) |
| **`results/bon_eta100_seed42`** | best_of_n | 100 | 42 | **500** | **500** | **yes** | **NO — and not mentioned anywhere** |
| `results/hv_eta60` | hypervolume | 60 | 42 | 2000 | 2000 | step-pinned | no (excluded, stated) |
| **`results/hv_eta60_seed42`** | hypervolume | 60 | 42 | **500** | **500** | **yes** | **NO — and not mentioned anywhere** |
| `results/pref_eta200` | preference | 200 | 42 | 500 | 500 | yes | **yes** |

Both seed-42 500-step runs have a `mutation_distribution.csv`. So the stated justification
for the asymmetry in §3 — "seed 42 was resumed to 2,000 steps, the remaining seeds carry
those arms" (`retro_cross_enzyme.py:17-23`, BASELINES.md §1) — is **moot**: a
budget-matched, inventory-certified `directly_comparable = yes` seed-42 replicate of each
competitor exists on disk and was simply left out of the hard-coded `OXDA_ARMS` dict, while
`ours` keeps its own seed-42 run. Given the reproducible +0.0022 seed-42 bonus (§3.3), the
omission moves the OXDA column in `ours`' favour. `retro_excluded.json` records the
exclusion of the 2,000-step runs but says nothing about the 500-step seed-42 runs that could
have replaced them, so a reader of the artifacts cannot discover this.

Recomputed OXDA column with those two runs restored, through the unchanged
`crosseval.evaluate` path (`q4b.py`). The two restored runs evaluate to
`bon_eta100_seed42`: best-of-10 **0.77647**, HV@10 0.49999; `hv_eta60_seed42`: best-of-10
0.77463, HV@10 **0.51284** — both the **best seed of their arm** on the metric the arm
optimizes, consistent with the +0.0022 seed-42 bonus of §3.3.

| OXDA cell | as published | with seed-42 500-step runs restored |
|---|---|---|
| **Table A** Max@k / best-of-N | 0.77336 (n=2) | **0.77440 (n=3)** |
| **Table A** Hypervolume FT | 0.77317 (n=7) | 0.77335 (n=8) |
| **Table A** Ours (preference) | **0.77418 (n=8)** — bolded winner | 0.77418 (n=8) — **rank 2** |
| **Table B** Hypervolume FT | 0.50953 (n=7) | 0.50995 (n=8) |
| **Table B** Ours (preference) | **0.51105 (n=8)** — bolded winner | 0.51105 (n=8) — still rank 1 |

> **Restoring two runs that `baseline_inventory.csv` itself certifies as
> `directly_comparable = yes` flips the OXDA winner of Main Table A from "Ours" to
> "Max@k / Best-of-N" (0.77440 vs 0.77418).**

With that flip, `ours` loses the only cell it wins in the entire Phase-5 cross-enzyme
evaluation: its "Rank (all 6) = 1.00 (1 target), Wins 1/1" row becomes rank 2.00, wins 0/1,
and the LaTeX bold in `main_tables.tex` moves to the Max@k row. Table B's `ours` lead
survives but shrinks from +0.00152 to +0.00110 (Welch p = 0.248). The honest reading of both
cells is a statistical tie — Table A: ours − max@k = −0.00022, Welch p = 0.877 — which is
the conclusion either way, and is not what the published tables say.

This is the finding most likely to embarrass the authors: the one favourable cell for the
proposed method rests on a run-selection rule whose stated justification is contradicted by
files in the same commit.

---

## 5. Exact vs Monte Carlo — REFUTED for the Phase-5 tables

### 5.1 Cross-enzyme tables A and B are exact, everywhere, with a recorded flag

`cross_enzyme_tables.py:45-48` reads `expected_max_activity_N10` and
`expected_hypervolume_N10` from `retro_per_run.csv`, which `retro_cross_enzyme.py:154`
fills from `crosseval.evaluate`:

```
crosseval.py:170   out[f"expected_max_activity_N{n}"] = metrics.exact_expected_max(probs, act, n)
crosseval.py:173   out["best_of_n_is_exact"] = True
crosseval.py:177   hv = metrics.exact_expected_hypervolume_multi(probs, pair, list(n_values), ...)
crosseval.py:182-188  hypervolume_is_exact = False and None-filled if the grid is refused, else True
```

`best_of_n_is_exact` and `hypervolume_is_exact` are **`True` on all 95 rows** of
`retro_per_run.csv` (verified: zero `False`, zero nulls, all six targets). The
`max_cells = 120_000_000` guard (`metrics.py:168`) never fired — the largest target is SRC
with 10,184 mutations. **No mixing within any table, column or cell.**

### 5.2 Synthetic tables are exact by construction

Every reported benchmark number comes from `snapshot()`
(`optimizers.py:203-219`), which calls `cb.exact_objective` for the trained objective **and
for all four downstream metrics** — closed-form throughout
(`exact_mean`, `exact_expected_max` via the order-statistic identity,
`exact_expected_hypervolume` via the survival-grid identity,
`exact_pab`; `categorical_benchmark.py:169-254`). Monte Carlo enters only the *training
signal* `g` (`objectives.marginal_reward` with `M = 32` reference groups), never a reported
value. `budget_sweep.csv` and `gradient_alignment.csv` likewise. No Phase-5 script reads
`metrics.csv` or `final_metrics.json` for a metric value (grep: the only hits are
`audit_baselines.py` using them as existence/step probes).

One caveat worth stating in the paper: `exact_pab` is "exact" only *given* a 16-point
`alpha` quadrature (`categorical_benchmark.py:232`, `n_alpha = 16`), and the tabular PAB@10
metric uses the **same 16-point grid the objective is defined on**, whereas the biological
evaluator uses `n_alpha = 101` (`evaluate.py`, preference block). Calling both "exact" in
one report hides that these are two different functionals of the same family.

### 5.3 The near-miss: `expected_hypervolume_N10` means two different things

This one deserves a sentence in the paper before a reviewer finds it:

* `evaluate.py:133-139` — `out[f"expected_hypervolume_N{N}"] = M.expected_hypervolume_mc(...)`
  with `hv_groups` groups; the exact value is stored under the **different** key
  `exact_expected_hypervolume_N{N}`, and only when `exact_hv` is set.
* `train.py:411` — `exact_hv=ev["exact_hv"] and final`, so intermediate-step rows of
  `metrics.csv` have **only** the MC value (`hv_groups = 2000`,
  `DEFAULT_EVAL`, `train.py:117-125`), and the final row adds the exact one at
  `hv_groups_final = 10000`.
* `crosseval.py:188` — `out[f"expected_hypervolume_N{n}"] = hv[n]`, the **exact** value.

So the identical column name carries MC in Phase 1–3 artifacts and exact in Phase 4–5
artifacts. Measured bias across the 169 runs that hold both keys: MC − exact =
**+0.00041 mean, sd 0.00045, max +0.00156, MC high in 82% of runs**. That bias is
**0.5x to 1.9x the OXDA winning margins in both main tables** (0.00082 and 0.00152). Phase 5
did not mix them, but one `pd.read_csv` of `final_metrics.json` in a future table would flip
the OXDA winner. Note also that BASELINES.md's reproduction check ("SRC pretrained
best-of-10 0.68706 against Phase 4's 0.6871") validates only `expected_max_activity_N10`,
which is exact on both code paths and was therefore never the metric at risk; the HV path is
not cross-checked anywhere.

---

## 6. Other problems a reviewer would raise

### 6.1 "Equal compute" is false: GRPO takes twice the gradient steps (most serious)

`optimizers.py:56-58` states the fairness contract:

> "All stochastic arms consume the same number of reward evaluations per step
> (`batch_size`), so **'equal compute' means equal reward queries as well as equal gradient
> steps**."

`optimizers.py:257-264` breaks the second half: GRPO runs `n_inner = 2` `opt.step()` calls
per rollout, every other arm exactly 1. Over the reported 400-step grid that is **800 Adam
updates for GRPO against 400 for `ours`, `reinforce`, `exp_rwr` and `rejection`**, at equal
reward queries (`reward_evals_mean = 102400` for every stochastic arm — the first half of
the claim does hold). `optimizer_comparison.csv` shows the cost: GRPO's `train_time_s_mean`
is 1.22 s vs 0.93 s (best-of-N) and 0.46 s vs 0.18 s (mean reward) — ~1.3x to 2.6x the
others.

It is also **invisible in every artifact**: `benchmark_summary.csv` records `hp_clip`,
`hp_eta`, `hp_beta`, `hp_top_q` but **no `hp_n_inner`** (only tuned hyperparameters are
written, `run_benchmark.py:73`), `step` is 400 for every arm, and no column counts optimizer
updates. A reader of `results/baselines/` cannot discover that GRPO took twice as many.

This is the single most load-bearing confound in Experiment A, because **the GRPO result is
the entire "our optimizer is not the best optimizer" narrative** and the fix for it (the
matched-drift analysis) is a different fix: KL-matching does not undo a doubled step budget,
it only reports where each arm ended up along its own path. BASELINES.md attributes GRPO's
super-ceiling 1.050 on mean reward to advantage z-scoring inflating the effective step size,
which is half the story; the other half is literally 2x the steps, and it is nowhere
disclosed in the report. §7 below reports the direct test.

### 6.2 "Steps to 90%" is survivorship-biased, and the n is not shown

`steps_to_frac` (`analyze_benchmark.py:72-79`) returns `np.nan` when a run never reaches 90%
of its replicate's `exact` ceiling, and `.agg(["mean", ...])` then drops those runs. The
counts are wildly unequal and BASELINES.md's "Steps to 90%" column prints only the mean:

| objective | grpo | ours | reinforce | exp_rwr | rejection |
|---|---|---|---|---|---|
| best_of_n | 138.1 (**n=54**) | 242.6 (n=53) | 223.8 (**n=32**) | 245.6 (n=54) | 236.6 (n=53) |
| hypervolume | 194.8 (**n=42**) | 298.0 (**n=30**) | 320.0 (**n=17**) | 309.4 (n=32) | 305.3 (n=34) |
| mean_activity | 194.8 (n=54) | 342.2 (**n=27**) | 337.6 (n=33) | 377.0 (n=27) | 391.4 (**n=21**) |

Arms that fail to reach the threshold are scored only on the replicates where they
succeeded. On hypervolume, REINFORCE's "320 steps" is the mean over the **31% easiest
replicates**; `ours` 298 over 56%; GRPO 194.8 over 78%. The only defensible reading is a
censored one (e.g. report the 90%-attainment *rate* alongside, or a median with censoring),
and the published table is biased **against** whichever arm attains most often, i.e. against
GRPO — but the direction is not the point; the column as printed is not interpretable and
carries no n.

### 6.3 The matched-drift table mixes paired and unpaired means, in the direction that helps

`obj_at_kl_1.0` is NaN for any run whose trajectory never reaches KL = 1.0. Dropout rates on
best_of_n: `reinforce` **24%**, `exact` **11%**, `grpo` 0%, `ours` 0%. BASELINES.md's "At
KL = 1.0" row prints column means over those different subsets, while
`statistical_summary.csv` (family `A-matched-drift`) does the comparison properly:

| comparison | n_pairs | mean(ours) on the pairs | mean(other) | paired diff | p |
|---|---|---|---|---|---|
| ours vs grpo [best_of_n] @KL=1 | 54 | 0.94356 | 0.94118 | **+0.00237** | 0.002 |
| **ours vs reinforce [best_of_n] @KL=1** | **41** | **0.93937** | 0.94316 | **−0.00379** | **1e-05** |
| ours vs exact [best_of_n] @KL=1 | 48 | 0.93651 | 0.95498 | −0.01847 | <1e-5 |
| ours vs exp_rwr [best_of_n] @KL=1 | 54 | 0.94356 | 0.97022 | −0.02666 | <1e-5 |
| ours vs reinforce [hypervolume] @KL=1 | 54 | 0.73625 | 0.73629 | −0.00004 | 0.986 |
| ours vs rejection [hypervolume] @KL=1 | 54 | 0.73625 | 0.74873 | −0.01248 | <1e-5 |

The published table reads `ours 0.9436` > `reinforce 0.9432` on best-of-N, implying `ours`
wins at matched drift. Those two cells are means over **different replicate sets**:
`optimizer_comparison.csv` gives `obj_at_kl_1.0_count` = **54 for `ours` but 41 for
`reinforce`** (and 48 for `exact`). The **paired** test on the 41 replicates where both arms
reach KL = 1 says `ours` **loses** by 0.00379 at p = 1e-05 (5 wins, 36 losses). The direction
of the bias is visible in the file: `ours`' own mean on the shared 41 is **0.93937**, below
its all-54 mean of 0.94356 — i.e. the 13 replicates REINFORCE never reached are
disproportionately ones where `ours` scores high, and dropping them from REINFORCE's column
but not from `ours`' column manufactures the win. The report then quotes the *favourable*
paired numbers for GRPO ("+0.0024, p = 0.002") out of the very same file — paired statistics
where they help, column means where they do not.

Minor: "the spread across optimizers collapses ... to under 0.04" — on mean reward the
KL = 1.0 row spans 0.6440 − 0.6008 = 0.0432.

### 6.4 `ours` is the most heavily tuned arm on both substrates; the report says the opposite

*Tabular.* `tune_arms.py:38-43` gives `ours`, `exp_rwr`, `rejection` a 4-point grid and
`grpo` a 3-point grid; `reinforce` gets none (disclosed,
`tuned_hyperparameters.json._protocol.note`). But GRPO's only tuned knob is **provably
inert** (§1.2 — bit-identical objective at all three clips), so in effect **two arms were
untuned, not one**, and the untuned pair is exactly the two RL baselines. Meanwhile
`n_inner` — the knob that actually drives GRPO's behaviour (§6.1) — was never swept.

*Enzyme.* The eta sweeps in `baseline_inventory.csv` are not of equal size:

| objective | eta values searched on OXDA | selected | at grid edge? |
|---|---|---|---|
| `preference_best_of_n` (**ours**) | 5, 20, 60, 100, **200**, 400, 800 | 200 | no (interior) |
| `best_of_n` (max@k) | 5, 10, 20, 40, 60, **100** | 100 | **yes** |
| `hypervolume` (EHVFT) | 5, 10, 20, 40, 60, 100 | 60 | no |
| `mean_activity` | 1, 20, **100** | 100 | **yes** |
| `scalarized` | 20, 60, **100** | 100 | **yes** |

`ours` searched 7 values up to eta = 800; three competitors searched 3–6 values capped at
100 and **selected the largest value they tried**, i.e. they are plausibly still improving
at the boundary and were never given the 200–800 range that `ours` needed to find its own
optimum. BASELINES.md presents the OXDA column as a like-for-like comparison and never
mentions the unequal search. This is precisely "a tuned arm compared against an untuned one
without saying so".

*Tabular, same pathology in the other direction:* `ours` eta grid means are monotone up to
the grid edge (5 -> 0.38307, 20 -> 0.39911, 60 -> 0.40087, **200 -> 0.40209**), as is
`rejection`'s `top_q` (0.5 -> 0.30858 ... **0.05 -> 0.40172**). Both selections are at the
boundary, so Experiment A's *unfavourable* result for `ours` is itself partly a tuning
artifact — an honest report would say the grid did not bracket the optimum.

*Also:* `tune_arms.py:34-35` tunes on 3 of 6 landscapes and 2 of 3 objectives (no
`mean_activity`), then applies the winners to all 6 landscapes and all 3 objectives
— including the objective on which `ours` comes last. And `tuned_hyperparameters.json`
records `reported_landscape_seeds: [0,1,2,3,4]` (`tune_arms.py:93`) while the grid uses only
`(0,1,2)` (`run_benchmark.py:42`).

### 6.5 `minmax_norm` on `ours` but not `reinforce`/`grpo`: an unmatched effective step — PARTIALLY CONFIRMED

The mechanism is real but it is **not** the raw-gradient-norm story, because Adam is
invariant to a constant rescaling of the gradient. Measured at the initial distribution
(`gradient_alignment.csv`, batch 1024, 32 replicates), `grad_mean_norm` relative to
`reinforce`:

| objective | exp_rwr | grpo | **ours** | rejection |
|---|---|---|---|---|
| best_of_n | 126x | 23x | **623x** | 89x |
| hypervolume | 152x | 27x | **738x** | 112x |
| mean_activity | 18x | 5x | **207x** | 21x |

So `ours` injects a gradient 207–738x larger than REINFORCE's and 23–30x larger than GRPO's.
BASELINES.md invokes step-size inflation **only** to explain away GRPO exceeding the `exact`
ceiling ("z-scoring the advantage inflates the effective step size relative to exact gradient
ascent at the same learning rate") and never mentions that `ours` inflates it by an order of
magnitude more. The confound is named when it is convenient and omitted when it is not.

How much survives Adam: a *constant* factor is absorbed, so the inflation does not translate
one-for-one — but it is not nothing either. `eta` is demonstrably doing step-size work, not
only "shape" work (§6.4: a 40x change in eta moves the tuning objective by 0.019 nats of
improvement, monotonically), and the arms end at systematically different KL
(`ours` 2.46–3.01, `reinforce` 1.34–2.79, `grpo` 4.13–4.80), which is the confound the
matched-drift analysis exists to remove. Verdict: **the arms are not matched on effective
step size, the report knows this, and it discloses the asymmetry for one arm only.**

Related: `exp_rwr` divides its weights by the batch mean "so beta sets the shape of the
weighting and not the effective learning rate" (`optimizers.py:28-31`, code at
`optimizers.py:137`). **`ours` receives no such normalization** (`optimizers.py:131-133`:
`w = 1.0 + cfg.eta * minmax_norm(g)`, mean weight ~ 1 + eta·E[minmax(g)]). The report
explicitly argues that failing to mean-normalize "unfairly penalises" an arm, then does not
apply that correction to its own arm. Whichever direction it cuts, it is an asymmetry the
authors already named as unfair.

### 6.6 Smaller, but embarrassing

* **`provenance.json` records the wrong support size and the wrong commit.**
  `scripts/baselines/provenance.py:74` hard-codes `"K": 256`; the grid ran at **`K = 512`**
  (`run_benchmark.py:44`), which is also what BASELINES.md §3 states. The file BASELINES.md
  advertises as recording "the full protocol constants ... so any number in this report can
  be reproduced" misstates the benchmark's support by 2x. Same file: `git_commit`
  = `ecadbaf…` — the **Phase 4** commit, not the Phase 5 commit 6c0480b the artifacts belong
  to — and `git_status_clean: false`.
* **The `exact` ascent direction is wrong at `grad_cos_to_exact` for the trained objective
  only.** Not a defect, but note `_grad_diagnostics` (`optimizers.py:184`) compares each
  arm's gradient against the exact gradient of **its own** objective, which is the right
  choice and should be stated, since a reader may assume a common reference.
* **The budget sweep is a different benchmark than the one it is reported beside.**
  `budget_sweep.py:63-66` uses `K = 256` (not 512) and `eta = 20.0` (not the tuned 200), and
  couples `landscape_seed = seed` so only 3 landscape instances exist and the landscape and
  training seeds are not crossed. BASELINES.md §5 presents the 432 runs without noting any of
  it. (The reported gap numbers do reproduce from `budget_sweep.csv` exactly.)
* **`audit_baselines.py` can no longer reproduce its own inventory.** The 6
  `results/pilot_*` directories counted in the 175-run inventory have been **deleted from
  the working tree** (`git status`: 27 deletions under `results/pilot_*`). Re-running the
  first line of BASELINES.md §9 now yields 169 runs and different comparability counts.
  BASELINES.md also claims "No existing experiment directory was modified"; six were removed.
  (Everything else in BASELINES.md's counts does check out: 175 runs, 131/19/18/7
  comparability, the per-method run counts, 1,296 benchmark runs, 95 retro evaluations, 432
  budget-sweep runs, and the budget-sweep and Experiment-A/B table values.)
* **What does check out, for the record.** `equivalence_checks.json` reproduces BASELINES.md
  §2 exactly (max non-constancy 3.3e-16 vs stated 2.2e-16 for the max@k offset, max weight
  difference 9.16e-16 and 2.89e-07 vs stated 9.2e-16 and 2.9e-07). So do the inventory counts
  (175 runs; 131 yes / 19 no / 18 step-pinned / 7 reference; the per-method run table), the
  1,296-run grid size, the 95 retro evaluations, the 432 budget-sweep runs, the artifact count
  (16 CSV + 5 JSON = the claimed 21), and every value I spot-checked in the Experiment A,
  Experiment B, matrix and budget-sweep tables. The problems are not fabricated numbers; they
  are definitional and selection choices.
* **Row-count honesty in the main tables is good and should be kept**: the `--` cells, the
  "1/1" win count, the uniform-vs-pretrained point, the explicit "our method is not the best
  optimizer" framing, and `retro_excluded.json` are all genuinely more candid than typical.
  The problems above are concentrated in (i) the effect-size denominator, (ii) GRPO's step
  budget, (iii) unequal tuning, and (iv) subset-dependent aggregates — not in the
  narrative framing.

---

## 7. Direct test of the GRPO compute confound — the whole Experiment-A result is the step count

`q1b.py` re-ran the benchmark with `n_inner` as the only change, plus step-doubled controls.
Protocol identical to `run_benchmark.py` (K = 512, lr 0.01, batch 256, tuned `clip = 0.1`,
`eta = 200`, 6 landscapes x 3 landscape seeds) except **training seed 0 only** — 18
replicates per cell instead of 54, so absolute values differ slightly from the published
table (e.g. my `grpo` best-of-N improvement 0.3362 vs the published 0.3431) but the
within-run comparisons are paired on identical landscapes.

Mean final exact objective value:

| objective | `grpo` n_inner=2 (as reported) | **`grpo` n_inner=1** | `ours` 400 steps | `reinforce` 400 steps | `ours` 800 steps | `reinforce` 800 steps |
|---|---|---|---|---|---|---|
| best_of_n | 0.9962 | **0.9770** | **0.9795** | 0.9629 | **0.9969** | 0.9831 |
| hypervolume | 0.8670 | **0.8250** | **0.8350** | 0.8025 | 0.8666 | 0.8526 |
| mean_activity | 0.9565 | **0.8488** | 0.8007 | 0.8415 | 0.9154 | 0.9499 |
| **gradient steps** | **800** | 400 | 400 | 400 | 800 | 800 |
| reward evals | 102,400 | 102,400 | 102,400 | 102,400 | 204,800 | 204,800 |

Final KL from the initial distribution — the quantity the entire matched-drift section
exists to correct for:

| objective | `grpo` n_inner=2 | **`grpo` n_inner=1** | `ours` 400 | `reinforce` 400 | `ours` 800 | `reinforce` 800 |
|---|---|---|---|---|---|---|
| best_of_n | 4.66 | **2.33** | 2.60 | 1.35 | 4.67 | 2.53 |
| hypervolume | 4.37 | **2.53** | 2.75 | 1.75 | 4.39 | 3.22 |
| mean_activity | 5.08 | **3.05** | 2.31 | 2.86 | 4.38 | 4.72 |

(Final entropy likewise: GRPO's dramatic collapse to 0.08 nats on mean reward becomes 1.68
nats at `n_inner = 1`, against `reinforce`'s 1.88 and `ours`' 2.15 — i.e. the collapse is
not a property of z-scoring, it is a property of 800 updates.)

**Conclusions, all of which contradict BASELINES.md:**

1. **"GRPO wins on raw objective value on all three objectives" is a step-count effect.**
   At one gradient step per rollout GRPO **loses to `ours`** on best-of-N (0.9770 vs 0.9795)
   and on hypervolume (0.8250 vs 0.8350), and keeps an advantage only on mean reward
   (0.8488 vs 0.8007 — the z-scoring effect, which is real but confined to one objective).
   The report's framing — "our method is last among the trained arms on two of them" — is a
   statement about GRPO's extra 400 Adam steps.
2. **The "distributional drift" explanation is also a step-count effect.** At `n_inner = 1`
   GRPO's KL (2.33 / 2.53 / 3.05) is *at or below* `ours`' (2.60 / 2.75 / 2.31) on two of
   three objectives. The claimed mechanism — "GRPO reaches those values from much further
   away ... KL 4.1–4.8 against 2.5–3.0 for ours" — is simply the gap between 800 updates and
   400 updates. The entire matched-drift apparatus of §4 of BASELINES.md is a sophisticated
   correction for an artifact that would disappear by setting one integer to 1, or by giving
   every arm 800 steps.
3. **Step-doubling reproduces the "GRPO advantage" for every arm.** `ours` at 800 steps
   reaches 0.9969 / 0.8666 / 0.9154 and `reinforce` at 800 steps reaches 0.9831 / 0.8526 /
   0.9499, i.e. `ours`-at-800 **matches or beats GRPO-at-`n_inner`=2** on best-of-N and
   hypervolume and `reinforce`-at-800 nearly matches it on mean reward. Whatever GRPO has,
   any arm gets by taking the same number of updates.

The correct experiment is either (a) GRPO at `n_inner = 1`, or (b) every arm at 800 updates
per 400 rollouts, or (c) report compute in optimizer steps as well as reward queries. None
of the three was run, and the report asserts the opposite of what each would show. Note this
cuts *against* the paper's own modesty: with the confound removed, "our optimizer is not the
best optimizer in the comparison" is not supported by these data either — the honest
statement remains that the optimizers are close, but the evidence offered for GRPO's
superiority does not exist.

(Wall-clock figures from this run are unreliable — a concurrent job shared the node — and
should be ignored; `optimizer_comparison.csv`'s own `train_time_s_mean` already shows GRPO
at 1.3x–2.6x the others, consistent with the doubled update count.)
