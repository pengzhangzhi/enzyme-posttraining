# Phase 6 — Comprehensive Post-Training Benchmark

Reference commit for the prior phase: `6c0480b`. Everything here is new work on
top of it; no earlier result was overwritten.

**What this answers.** Q1: how much of the improvement comes from the choice of
*discovery objective*? Q2: how competitive is simple affine reward-weighted
learning against the alternative post-training *algorithms*? The benchmark is
built so those two questions can be separated, and so that a win for our method
is falsifiable.

**What changed since Phase 5, and why.** Phase 5 compared *objectives* under two
optimizers and reported that the objective accounted for 2.4x-361x more of the
improvement than the optimizer. That claim does not survive contact with this
phase's protocol and is not repeated here. Three things were wrong with it:

1. **GRPO's clip never bound.** Phase 5 did run `n_inner = 2`, so the
   importance ratio was genuinely stale on the second inner step --- but
   instrumented replay of that code shows the ratio deviated from 1 by at most
   0.0229, and **0 of 204,800 sample-updates were clipped**. The tuning grid is
   bit-identical at `clip` in {0.1, 0.2, 0.4}: the clip was a tuned
   hyperparameter with no effect on any number. Phase 5's GRPO is therefore
   std-normalised-advantage REINFORCE taking two Adam steps per rollout, and
   `tests/test_algorithms.py` pins the `n_inner = 1` limit of that equivalence
   numerically (`test_grpo_with_one_inner_step_is_exactly_std_normalised_reinforce`).
   Worse, Phase 5's gradient diagnostics passed `logp_old = logp`, so every
   published GRPO diagnostic describes a *different* estimator than the one
   that was trained. Phase 6 keeps `n_inner = 2` for the headline GRPO row,
   records the realised clip fraction, and reports a separate
   **matched-gradient-step** GRPO row at `n_inner = 1` --- because re-running
   the Phase 5 grid with `n_inner = 1` as the only change reverses GRPO's win,
   which means that win rested on one untuned, unrecorded integer.
2. **The algorithm main effect was defined so that it could cancel.** Averaging
   an algorithm's performance over objectives before taking a range lets a
   win under one objective erase a loss under another. Phase 6 reports the
   algorithm effect three ways -- marginal (cancelling), mean per-objective
   range (non-cancelling), and worst single objective -- and quotes every
   ratio against all three.
3. **The unit of replication was wrong on the enzyme side.** Three training
   seeds on one enzyme are three draws from one landscape, not three
   independent targets. Phase 6 averages seeds within a target first and
   pairs every test across the six enzymes (n = 6, or n = 5 excluding the
   development target).

4. **Competitor runs were silently omitted, and restoring them flips a
   headline cell.** `results/bon_eta100_seed42` and `results/hv_eta60_seed42`
   exist at 500 steps, are certified `directly_comparable = yes`, and have
   exported distributions, yet Phase 5's Table A left them out while keeping
   our own seed-42 run. Restoring them raises Max@k from 0.77336 to 0.77440,
   above our 0.77418 --- **the OXDA winner of Phase 5's Main Table A flips away
   from our method**, erasing the only cell our method won in the whole
   cross-enzyme evaluation. Table B's lead shrinks to +0.00110 (p = 0.248).
   Phase 6 enumerates every run that matches a cell's protocol and takes all
   of them; the five-way classification in `missing_experiments.csv` is the
   only mechanism by which a run is absent.

A difference that is merely non-significant is reported as **inconclusive**,
never as equivalence.

**Scope.** The Phase 6 brief also asked for a non-biological controlled
synthetic benchmark (brief section 5). At the user's explicit direction
("lets not work on synthetic benchmark just benchmark them on the enzyme")
that section was dropped and its partial artifacts were deleted. Every number
in this document is measured on a real enzyme generator; there is no synthetic
result anywhere in it, and `synthetic_benchmark.csv` is deliberately absent
from `results/benchmark/`. The consequence is recorded in the final report:
the objective-versus-algorithm question is answered only on six enzymes with
predictor-derived rewards, and not under a landscape whose ground truth we
control.
---

## 1. The methods in the benchmark

Every learned arm shares one generator, one rollout mechanism, one reward, and
one step budget. A run differs from every other run in exactly one file,
`algorithms.py`, which maps a rollout and its marginal reward `g` to a loss.
This is deliberate: it makes the algorithm comparison an ablation of the loss
and nothing else.

| Method | Supervision it consumes from `g` | Loss | Backward passes per rollout |
|---|---|---|---|
| Uniform sampling | none | none (analytic reference) | 0 |
| Pretrained generator | none | none (reference) | 0 |
| Rejection fine-tuning | the **rank** of `g` only | cross entropy on the top `q` fraction | `q·B` |
| DPO (after Widatalla et al. 2026) | the **sign** of a pairwise gap only | `-log σ(β[Δ_win − Δ_lose])` against a frozen reference | `B` (+ `B` reference forwards) |
| REINFORCE | the **centred value** of `g` | `(g − ḡ)·nll`, optionally `/σ(g)` | `B` |
| GRPO | the standardised value of `g` | clipped ratio objective, `n_inner = 2` inner steps per rollout | `2B` |
| GRPO (matched grad. steps) | same | same at `n_inner = 1`, which makes the ratio exactly 1 | `B` |
| Affine RWR (ours) | the **min--max normalised value** of `g` | `(1 + η·g̃)·nll`, weights detached, in `[1, 1+η]` | `B` |

**The supervision column is the honest statement of what differs.** These arms
are not five implementations of one idea at five levels of sophistication.
Rejection FT sees only an ordering, so it is invariant to any monotone
transform of the reward --- `tests/test_algorithms.py` pins that invariance
under `exp(3g)`. DPO sees only which of two candidates is better, never by how
much, so a pair separated by 0.001 and a pair separated by 1.0 produce the same
target; it is also the only arm that needs a frozen reference model, and
therefore the only arm whose memory footprint forces a halved micro-batch.
REINFORCE, GRPO and affine RWR all see the magnitude. Any difference between
them is a difference in how the magnitude is turned into a step size, not in
how much information reached the learner.

**Affine RWR is not a policy-gradient method and we do not claim it is one.**
Its weight is a detached scalar in `[1, 1+η]` multiplying a likelihood term, so
at `η = 0` it is plain maximum likelihood on the rollout and at large `η` it is
a soft, smooth version of rejection fine-tuning. It has no baseline, no
importance ratio, and no reference model. The interesting claim is precisely
that something this simple is competitive --- which is a claim this benchmark
is set up to refute if it is false.

## 2. Evaluation protocol

* **Exact, not Monte Carlo.** The generator's support is the `19L` single
  substitutions of one wild type and is enumerated in closed form. Expected
  best-of-10 is `Σ r_(i)(F_i^N − F_{i−1}^N)` and expected hypervolume@10 comes
  from a 2-D suffix-sum survival grid. No table in this document contains a
  sampled estimate. (Phase 5's tables were also exact; the measured Monte-Carlo
  bias on the same runs was +0.00041 mean, +0.00156 max, and positive in 82% of
  169 runs --- small, but the same order as several reported margins, which is
  why it is excluded by construction rather than bounded.)
* **A live naming hazard, recorded.** `expected_hypervolume_N10` means a Monte
  Carlo estimate in `evaluate.py` and `train.py` but the exact value in
  `crosseval.py`. Every number here comes through `crosseval.evaluate`. The
  collision is not renamed in this phase because renaming it would silently
  change the meaning of every historical `metrics.csv`; it is instead asserted
  on, via the `*_is_exact` flags carried in `enzyme_per_run.csv`.
* **Seeds are separated.** Tuning used seeds 900/901; evaluation uses 42/43/44.
  No evaluation seed appears in any tuning run.
* **No label leakage.** Selection used the training predictor's objective
  value only. No held-out experimental measurement entered tuning, checkpoint
  selection, or arm selection, at any point in any phase.
* **One checkpoint per run.** The final step, always. No run contributes a
  checkpoint chosen for its score.
* **The replication unit is the enzyme.** Seeds are averaged within a target
  before any test; tests are paired across the six targets, with complete
  blocks enforced. Three seeds on one enzyme are three draws from one
  landscape.
* **Nothing is averaged across targets.** The six assay scores are log-ratios
  with no shared scale. Cross-target aggregation is by average rank and win
  count only. KL and entropy *are* pooled, because nats are comparable where
  assay log-ratios are not.
* **OXDA_RHOTO is the development target** and is marked `*`. Every aggregate
  appears twice: over all six targets, and over the five evaluation targets.
  Every arm's hyperparameters were selected on OXDA, so the five-target
  aggregate is the one to read for generalisation.

## 3. Budgets, and where they are not matched

| Quantity | Matched? |
|---|---|
| Reward evaluations | **Yes, exactly.** 256 candidates x 500 steps = 128,000 per run, every arm. |
| Training steps | **Yes.** 500 optimizer-visible steps, every arm. |
| Gradient evaluations | **No.** See the table in section 1 and `computational_cost.csv`. |
| Tuning budget, this phase | **Yes.** Four grid points x two seeds per (objective, algorithm) cell, 160 runs. |
| Tuning budget, historically | **No.** Affine RWR's `η` was searched over seven values in Phase 2, before this phase existed. This is an advantage to our method that cannot be undone retrospectively and is stated wherever our method wins. |
| Wall clock | **No, and not comparable.** Runs are spread over A100-80GB and H200 nodes with a per-target micro-batch. The per-run GPU model is carried alongside every timing. |

GRPO at `n_inner = 2` spends twice the backward passes of every other arm at
the same reward budget. That is not a flaw in GRPO --- it is what the algorithm
is --- but it means a GRPO win is not automatically an algorithmic win. The
`n_inner = 1` row exists so the reader can see both readings, and it is
reported as a row of the main tables rather than buried, because in Phase 5
that single integer was the difference between GRPO winning and losing.

---

## 4. ProteinDPO: what we can and cannot compare

The full assessment is `results/benchmark/proteindpo_comparison.md`. The short
version, and the distinction the brief asks for:

**A. The original published ProteinDPO model** (Widatalla et al., *Nature
Methods* 2026) is an **ESM-IF1** backbone --- a GVP structure encoder with an
autoregressive transformer decoder, ~142M parameters --- fine-tuned on
**structure-conditioned** inputs. Its scoring script requires a `WT_name`
column holding a PDB path; it cannot score a sequence without a structure. It
was trained on the Tsuboyama megascale dataset, on **ΔG** (not ΔΔG), restricted
to domains of **40--72 residues**, ~660,000 variants over 403--405 domains
after filtering, split 90/5/5 by FoldSeek cluster at 50% identity. **The split
assignments were never released** (upstream issue #7). Only the `paired`
checkpoint is public (Zenodo 10.5281/zenodo.11218181, MIT); the `ranked` and
`weighted` checkpoints are not downloadable, and some of the paper's reported
upper bounds belong to those. The GitHub repository contains no training code
despite its README; the training code *is* published, as Nature Methods
Supplementary Code 1, and we read it. It ships zero data files, so **no
leakage audit against our targets is possible**.

**B. Our DPO row** is a DPO-style adaptation of that objective to this
benchmark. It is labelled throughout as *"DPO-style objective (our
implementation, after Widatalla et al. 2026)"*. It is **not** a reproduction of
ProteinDPO and is never described as one. What transfers is the loss: their
`utils/loss.py::dpo_pair_loss` is
`-F.logsigmoid(beta*(policy_logratios - ref_logratios)).mean()`, which is
term-for-term what our `_dpo` computes, at their published `beta = 0.1`. What
does not transfer is everything else --- backbone, modality, data, supervision
signal, protein length regime, and the fact that our preference pairs are
generated on-policy from a reward model rather than read from a measured
thermodynamic dataset.

**Can the published numbers be compared to ours? No, and we do not.** Four
independent incompatibilities, any one of which is sufficient:

1. **Modality.** ProteinDPO requires a structure; our generator is a
   sequence-only masked LM over single substitutions.
2. **Length.** Their training and evaluation regime is 40--72 residue domains.
   Our six targets are 163--536 residues. The shortest of ours is more than
   twice the longest of theirs.
3. **Objective.** They model stability (ΔG). We optimise predicted catalytic
   activity and expression. These are different properties of different
   proteins.
4. **Protocol.** They report rank correlations against measured labels on held-
   out clusters. We report expected best-of-10 and hypervolume@10 of a
   *generative distribution*. There is no shared statistic.

**Overlap.** None of our six targets is Tsuboyama-derived; all come from
unrelated studies. ProteinGym does contain 64 Tsuboyama_2023 assays (37--72 aa)
that would overlap --- we include none of them, and ProteinGym is never
mentioned in the ProteinDPO paper, so there is no published ProteinDPO number
on any ProteinGym assay either. One residual concern cannot be closed: SRC_HUMAN
contains SH3 and SH2 domains and the megascale set includes SH3-class domains,
so a fragment of SRC could in principle sit in their training clusters. Because
the splits are unpublished, this is **unverifiable**, and we record it as such
rather than asserting no overlap.

**Verdict: a head-to-head table row against the published ProteinDPO is not
justified, and we do not run the released checkpoint.** What we report is a DPO
objective evaluated under our protocol, which is a fair statement about the
*objective* and says nothing about the published *model*.

---

## 5. Main results

Full tables: `results/benchmark/enzyme_best_of_n.csv`,
`enzyme_hypervolume.csv`, `main_tables.tex`. Per-target means over evaluation
seeds 42/43/44; ranks over all 14 rows; `*` marks the development target.

### 5.1 The objective helps every method on every enzyme

Switching from the individual-reward objective to the matched discovery
objective, holding the algorithm fixed, improves the downstream metric in
**6 of 6 enzymes for 9 of the 10 (algorithm, metric) combinations**. The single
exception is DPO on hypervolume (5 of 6, +0.0032, p = 0.18).

| Algorithm held fixed | Delta E[best-of-10] (mean activity -> best-of-N) | Delta E[HV@10] (scalarization -> hypervolume) |
|---|---|---|
| Rejection FT | +0.0103 (6/6, p = 0.0008) | +0.0123 (6/6, p = 0.0002) |
| DPO | +0.0036 (6/6, p = 0.024) | +0.0032 (5/6, p = 0.18) |
| REINFORCE | +0.0059 (6/6, p = 0.016) | +0.0128 (6/6, p = 0.0024) |
| GRPO | +0.0078 (6/6, p = 0.009) | +0.0130 (6/6, p = 0.0095) |
| **Affine RWR** | **+0.0247 (6/6, p = 0.0002)** | **+0.0323 (6/6, p = 0.0009)** |

Our method gains **2.5x to 10x more from the objective switch than any
competitor**. That is a favourable result and also a diagnostic one: it says
the method's advantage *is* the objective, and implies it should be weak when
the objective is dense. It is.

### 5.2 Our method is the worst of five on the individual-reward objectives

Every other arm beats affine RWR under mean activity and under scalarization,
on all or nearly all six enzymes, and the gaps are significant:

| Contrast under the **individual-reward** objective | Delta best-of-10 | Delta HV@10 |
|---|---|---|
| REINFORCE - Affine RWR | **+0.0183** (6/6, p = 9e-06) | **+0.0210** (6/6, p = 0.0014) |
| GRPO - Affine RWR | +0.0152 (6/6, p = 2e-05) | +0.0174 (6/6, p = 0.0045) |
| DPO - Affine RWR | +0.0095 (6/6, p = 0.0017) | +0.0105 (5/6, p = 0.021) |
| Rejection FT - Affine RWR | +0.0070 (5/6, p = 0.048) | +0.0092 (5/6, p = 0.051) |

This is the clearest negative result in the benchmark and it is not a
borderline one. The mechanism is visible in the method's own form: the weight
is `1 + eta*g_norm`, detached, so on a dense reward where every candidate has a
middling normalised score the update is close to plain maximum likelihood on
the rollout, which drifts the generator without sharpening it.

### 5.3 Under the discovery objectives it is competitive, and that is the honest ceiling

| Contrast under the **discovery** objective | Delta best-of-10 | Delta HV@10 |
|---|---|---|
| REINFORCE - Affine RWR | -0.0005 (2/6, p = 0.29) | +0.0015 (5/6, p = 0.055) |
| GRPO - Affine RWR | -0.0018 (0/6, p = 0.042) | -0.0019 (2/6, p = 0.40) |
| Rejection FT - Affine RWR | -0.0075 (0/6, p = 0.0019) | -0.0108 (0/6, p = 0.0014) |
| DPO - Affine RWR | -0.0117 (0/6, p = 6e-05) | -0.0186 (0/6, p = 0.0008) |

Affine RWR beats rejection FT and DPO decisively under both discovery
objectives. Against REINFORCE and GRPO it is **indistinguishable**: on
best-of-10 it edges REINFORCE by 0.0005 (not significant, p = 0.29) and GRPO by
0.0018; on hypervolume **REINFORCE beats it** by 0.0015 (p = 0.055, 5 of 6
enzymes).

By average rank over all 14 rows, affine RWR under best-of-N is first (1.50,
4 wins of 6; 1.40 and 4 of 5 excluding the development target). On hypervolume
it is **third** (2.67), behind REINFORCE (1.50, 3 wins) and GRPO (2.83 -- ours
is ahead of GRPO but behind REINFORCE). **We do not win the hypervolume
table.**

### 5.4 A hardware noise floor that several of these margins sit inside

Under mean activity and scalarization the independent tunings of REINFORCE and
GRPO(`n_inner=1`) selected the *same loss at the same learning rate*, so those
runs are the same computation at the same seed. **10 of 18 pairs are
bit-identical; the other 8 differ by up to 0.0049 (best-of-10) and 0.0087
(HV@10)** from GPU nondeterminism alone, because the sweep ran across A100 and
H200 nodes.

Every margin quoted in 5.3 against REINFORCE and GRPO -- 0.0005, 0.0015,
0.0018, 0.0019 -- is **smaller than that floor**. The paired tests across six
enzymes are still meaningful, because a systematic effect survives averaging
where noise does not, but no single-target comparison at this scale should be
read as real. `consistency_check.csv` carries the floor.

### 5.5 GRPO's second inner step costs double and buys nothing

| Objective | GRPO(n_inner=2) - GRPO(n_inner=1) | p |
|---|---|---|
| mean activity | **-0.0026** | 0.0019 |
| scalarization | **-0.0038** | 0.013 |
| best-of-N | -0.0005 | 0.66 |
| hypervolume | -0.0009 | 0.71 |

Doubling the backward passes at a fixed reward budget makes GRPO *worse*,
significantly so under both dense objectives. Phase 5's GRPO advantage does not
survive once this integer is reported.

### 5.6 Cost

| Arm | Gradient evals / affine | Wall clock / affine | Reference forwards |
|---|---|---|---|
| Rejection FT | 0.19 | 0.49 | 0 |
| REINFORCE | 1.00 | 1.10 | 0 |
| Affine RWR | 1.00 | 1.00 | 0 |
| GRPO (`n_inner=1`) | 1.00 | 1.39 | 0 |
| DPO | 0.89 | 1.38 | 114,097 |
| GRPO (`n_inner=2`) | 2.00 | 1.95 | 0 |

Reward evaluations are matched at 128,000 for every arm. Rejection FT is by far
the cheapest and reaches within 0.008 of the best method under the discovery
objectives, which is worth stating plainly: on a cost-adjusted basis it is a
strong baseline, not a straw man.

---

## 6. Does the objective matter more than the algorithm?

**Under every reading available on this benchmark: no. The hypothesis is
CONTRADICTED.**

The replicate unit is the enzyme (n = 6, or n = 5 excluding the development
target). The algorithm main effect is reported three ways, because the Phase 5
definition let opposite-signed per-objective gaps cancel.

| Scope | Objective effect | Algorithm (cancelling) | Algorithm (non-cancelling) | Algorithm (worst objective) | Ratio range | Verdict |
|---|---|---|---|---|---|---|
| best-of-10, all 6 | 0.0105 | 0.0100 | 0.0150 | 0.0183 | 0.6x--1.0x | contradicted |
| HV@10, all 6 | 0.0147 | 0.0153 | 0.0206 | 0.0210 | 0.7x--1.0x | contradicted |
| best-of-10, 5 eval | 0.0107 | 0.0100 | 0.0155 | 0.0190 | 0.6x--1.1x | contradicted |
| HV@10, 5 eval | 0.0154 | 0.0167 | 0.0222 | 0.0227 | 0.7x--0.9x | contradicted |

Restricting the algorithm axis to the three arms that consume the reward's
*magnitude* (REINFORCE, GRPO, affine RWR) -- which is close to the comparison
set Phase 5 actually used -- raises the ratio but does not reverse the verdict:

| Scope | Objective effect | Ratio range | Verdict |
|---|---|---|---|
| best-of-10, magnitude-only, all 6 | 0.0128 | 0.7x--1.4x | contradicted |
| HV@10, magnitude-only, all 6 | 0.0194 | 0.9x--1.7x | contradicted |

**Phase 5 reported 2.4x--361x. The corrected non-cancelling reading of Phase 5's
own data was 1.8x--9.8x. On the full tuned benchmark it is 0.6x--1.7x.** Three
things moved it:

1. **The competitors are now tuned.** Phase 5 compared our tuned method against
   untuned baselines. Four grid points x two held-out seeds per cell closed
   much of the gap.
2. **The algorithm axis is wider and honestly populated.** Adding rank-only and
   sign-only methods adds arms that are genuinely much worse, which enlarges
   the algorithm effect. Whether that is fair depends on whether you think
   DPO and rejection FT belong in the comparison set --- we think they do,
   because the paper's claim is about post-training algorithms in general.
3. **Our own method's weakness under dense rewards is itself a large algorithm
   effect.** The single biggest algorithm gap in the benchmark, +0.0210, is
   REINFORCE beating us under scalarization. We contribute most of the effect
   that refutes our own hypothesis.

### What survives

The objective effect is **smaller than the algorithm effect but far more
consistent**: positive in 59 of 60 (enzyme x algorithm x block) cells, whereas
the algorithm effect reverses sign between objectives for our method. A claim
of the form *"choosing the discovery objective reliably helps, whatever
algorithm you use"* is supported by this data. A claim of the form *"the
objective matters more than the algorithm"* is not, and should be removed from
the manuscript.

### What is not claimed

A non-significant difference is reported as **inconclusive**, never as
equivalence. The REINFORCE-vs-ours comparisons under the discovery objectives
(p = 0.29 and p = 0.055) are inconclusive at n = 6: this benchmark cannot
establish that the two are equal, only that it did not separate them.

---

## 9. Final report: the eight questions, answered

### Which baselines have been evaluated on real generators?
**All of them.** Uniform sampling, the pretrained generator, rejection
fine-tuning, a DPO-style objective, REINFORCE, GRPO (at two gradient budgets)
and affine RWR were each trained and evaluated on all six enzyme targets at
three evaluation seeds, under one protocol: 256 candidates per step, 500 steps,
128,000 reward evaluations, final checkpoint, exact metrics over the enumerated
`19L` support.

### Which have only been evaluated synthetically?
**None, and nothing was evaluated synthetically at all.** The synthetic
controlled benchmark of brief section 5 was dropped at the user's direction and
its partial artifacts deleted. This is a real gap and not a neutral
simplification: without a landscape whose ground truth we control, every
statement here is conditional on the fitness predictor, and the
objective-versus-algorithm question is answered on six correlated
predictor-derived landscapes rather than on a designed one.

### How comparable is ProteinDPO to our setup?
**Not comparable enough for a shared table row, and we do not attempt one.**
See section 4. Four independent incompatibilities --- modality (structure vs
sequence), length regime (40--72 aa vs 163--536 aa), property (stability ΔG vs
activity and expression), and statistic (rank correlation against measured
labels vs expected best-of-10 of a generative distribution). Our DPO row shares
the *loss* with ProteinDPO, term for term at its published `beta = 0.1`, and
shares nothing else.

### Where does our method outperform competing approaches?
Under the **discovery** objectives, against the arms that consume only an
ordering of the reward: it beats rejection FT by 0.0075 (best-of-10) and 0.0108
(HV@10) and DPO by 0.0117 and 0.0186, on 6 of 6 enzymes each, all significant.
It has the best average rank in the best-of-10 table (1.50 over all six
targets, 1.40 over the five evaluation targets) and gains far more from the
objective switch than any competitor (+0.0247 and +0.0323).

### Where does it underperform?
Three places, stated without hedging.

1. **Under the individual-reward objectives it is the worst of the five
   algorithms**, beaten by REINFORCE (+0.0183, p = 9e-06), GRPO (+0.0152),
   DPO (+0.0095) and even rejection FT (+0.0070), on all or nearly all six
   enzymes. This is the largest single algorithm effect in the benchmark.
2. **It does not win the hypervolume table.** REINFORCE ranks first (1.50,
   3 wins); we rank third (2.67, 1 win), and REINFORCE beats us head to head by
   0.0015 on 5 of 6 enzymes (p = 0.055).
3. **At the selection stage on the development target it placed fourth of five
   on expected activity** and third of five on hypervolume inside a 0.002
   span.

Against REINFORCE and GRPO under the discovery objectives it is competitive but
not better: the margins (0.0005 to 0.0019) are inside the measured hardware
noise floor and none is significant at n = 6.

### How much improvement comes from objective choice?
+0.0036 to +0.0247 on expected best-of-10 and +0.0032 to +0.0323 on
hypervolume@10, depending on the algorithm, averaging 0.0105 and 0.0147 across
the algorithm set. Positive in 59 of 60 enzyme-level cells.

### How much comes from the learning algorithm?
0.0100 to 0.0183 on best-of-10 and 0.0153 to 0.0210 on hypervolume@10,
depending on which of the three definitions is used --- **the same size as the
objective effect or larger**. It is less consistent, however: it changes sign
between objectives for our method, which is why it is large.

### What evidence is missing for the intended paper claims?
1. **No synthetic or ground-truth benchmark.** Dropped at the user's direction.
   Every claim is conditional on the fitness predictor; nothing here
   establishes a biological improvement.
2. **No wet-lab validation, and none is implied.** A higher predicted reward is
   not a higher measured fitness. No held-out experimental label was used
   anywhere, by design, which also means none corroborates these rankings.
3. **n = 6 enzymes is too few to separate the top three algorithms.** The
   margins between affine RWR, REINFORCE and GRPO under the discovery
   objectives are inside the hardware noise floor. Separating them needs more
   enzymes, not more seeds --- seeds within a target are not independent
   replicates.
4. **Hyperparameters for every arm were selected on one target (OXDA).**
   Aggregates excluding it barely move, which is reassuring but not the same as
   tuning on a held-out enzyme.
5. **Affine RWR's historical tuning budget is still the largest.** Its eta was
   searched over seven values in Phase 2, before this phase's protocol existed.
   This phase equalised the *current* budget; it cannot undo the earlier
   advantage.
6. **One target may overlap ProteinDPO's training clusters** (SRC_HUMAN
   contains SH3/SH2 domains). Unverifiable, because the splits were never
   released. It does not affect our DPO row, which is trained from scratch
   here, but it would block any future comparison against the released
   checkpoint.
7. **Only two of four objectives were run for every algorithm pair in the
   factorial**; `preference_best_of_n` (composability) was deprioritised by the
   brief and is not evaluated here at all.

---

## 10. Artifacts

Everything below is regenerated by `bash scripts/benchmark/run_all.sh` from the
saved run directories; the script does not train.

```
results/benchmark/
  baseline_inventory.csv        every run in the repository, with a verdict
  tuning_sweep.csv              all 160 tuning runs
  tuning_selection.csv          what each arm selected, and its grid spread
  tuned_hyperparameters.json    the selections, consumed by plan_runs.py
  enzyme_per_run.csv            444 exact evaluations, one row per run
  enzyme_best_of_n.csv          Table A
  enzyme_hypervolume.csv        Table B
  missing_experiments.csv       the five-way classification; nothing imputed
  enzyme_excluded.json          runs excluded, with the reason
  objective_effects.csv         paired objective effects, algorithm held fixed
  algorithm_effects.csv         all pairwise algorithm contrasts per objective
  interaction_effects.csv       objective x algorithm interactions
  budget_effects.csv            GRPO n_inner=2 vs n_inner=1
  consistency_check.csv         the hardware noise floor
  effect_verdicts.json          supported / contradicted / inconclusive
  computational_cost.csv        budgets, with the GPU model per row
  weighting_ablation.csv        affine vs exponential vs pure weighting
  main_tables.tex               Tables A and B, booktabs, 3 decimals
  appendix_tables.tex           weighting, tuning, drift, cost
  algorithm_diagnostics.md      what each arm actually did
  proteindpo_comparison.md      the literature assessment
  phase5_audit.md               the audit of the previous phase
  affine_path_regression.md     did the refactor change the affine path
  provenance.json               sha256 of every file above, plus the caveats
  figures/                      five figures, PDF + PNG + source CSV each
```

**Not published, deliberately.** Per-candidate predictor outputs, measured
labels, mutation distributions and checkpoints stay out of the repository:
they are a collaborator's unpublished data. Every aggregate here is derived
from them, and none of them is reproducible from this repository alone without
that data.

## 11. The caveat that bounds everything above

Every number in this document is in **predictor units**. The reward is a
fitness predictor's output, and a higher predicted reward does not establish
higher true biological fitness. No held-out experimental measurement was used
in training, tuning, or checkpoint selection --- which is the correct protocol,
and which also means no experimental measurement corroborates any ranking here.
The benchmark compares post-training algorithms against each other on a fixed
predictor. It does not show that any of them produces a better enzyme.
