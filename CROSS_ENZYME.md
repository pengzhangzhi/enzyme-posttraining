# Phase 4 — Cross-Enzyme Generalization

**Status: both primary comparisons are complete on all six targets, with
three training seeds per target and method.** Every table marks how many
seeds stand behind each number.

Two questions were asked, and both have the same answer on every enzyme:

| Question | Answer |
|---|---|
| **A.** Does optimizing expected best-of-N beat conventional expected-reward maximization? | **Yes — on 6/6 targets, 5/5 excluding the development target.** |
| **B.** Does distribution-level multi-objective optimization beat scalarized reward? | **Yes — on 6/6 targets, 5/5 excluding the development target.** |

The single most important caveat is in §5: **these are predictor margins, not
measured biology**, and on three of the six targets the majority of the
generator's probability mass sits on variants nobody has ever measured.

---

## 1. What was available, and what had to be built

The collaborator's Drive folder contains DMS data, predictor checkpoints,
predictor code and training logs. It contains **no post-training generator
outputs for the five new targets**. Experiments A and B could therefore not be
assembled from existing artifacts. What was built:

| Step | Artifact |
|---|---|
| Dataset audit | `results/cross_enzyme/dataset_summary.csv` |
| 19L reward tables, fold-0 predictor | `results/cross_enzyme/rewards/<T>_predictions_fold0.csv` |
| 20 post-training runs (5 targets × 4 methods) | `results/ce_<T>_<method>/` |
| 5 pretrained-baseline evaluations | `results/ce_<T>_base/` |

All existing OXDA Phase 1–3 results are untouched; the development target is
read from its original run directories.

## 2. Datasets

Every README claim was re-derived from the files. Row counts, the five-fold
split sizes and all 11 published per-head fold-0 Spearman values reproduce
exactly; the folds partition each dataset with no train/val/test overlap, no
duplicate mutants and no missing measurements.

| Target | Enzyme | Variants | Activity head | Positions | 19L measured |
|---|---|---|---|---|---|
| OXDA_RHOTO *(dev)* | D-amino-acid oxidase | 6,387 | A | 364/364 | 92.4% |
| CP2C9_HUMAN | Cytochrome P450 2C9 | 4,421 | **B** | 464/490 | 47.5% |
| HXK4_HUMAN | Glucokinase | 8,255 | A | 463/465 | 93.4% |
| PTEN_HUMAN | PTEN phosphatase | 4,839 | **B** | 379/403 | 63.2% |
| VKOR1_HUMAN | Vitamin-K epoxide reductase | 692 | **B** | 151/163 | 22.3% |
| SRC_HUMAN | Src tyrosine kinase | 3,356 | A | 246/536 | 33.0% |

**Assay definitions and property order are not consistent across targets.**
Activity is head **B** for CP2C9, PTEN and VKOR1 and head **A** for HXK4 and
SRC. Nothing in the evaluation code assumes a fixed head index: the activity
property is taken from `scripts/cross_enzyme/targets.py` and recorded in every
generated config.

SRC has three assays. The pairing used here is (activity, dasatinib binding),
because the collaborator documents that its two growth-based assays correlate
strongly and the binding head carries the distinct information. **The
three-objective SRC setting is not reported: no completed evaluation artifact
for it exists, and it was not fabricated.**

## 3. Protocol

Identical across all targets and methods: ESM2-35M generator, 500 steps, batch
256, lr 1e-5, N=10, M=32, seed 42, weights `1 + eta * minmax_norm(g)`.

**η was transferred from the development target, not re-tuned per enzyme**
(mean reward / best-of-N / scalarized 100, hypervolume 60). Re-tuning on each
evaluation target would make every target a development target and would turn
the cross-target comparison partly into a comparison of tuning budgets. The
cost is that no new target sits at its own optimum — so these are *lower*
bounds on each method's achievable performance, measured under one fixed
transferred setting.

CP2C9 (L=490), HXK4 (L=465), SRC (L=536) and PTEN (L=403) exceed or sit at
the 80 GB limit at batch 256 and were run with gradient accumulation. (PTEN's
seed-42 run predates that change and used a single 256 chunk; the two are
equivalent up to float32 accumulation rounding, which `train.py` measures at
relative L2 3e-7.) This does not change the method: the batchwise
min-max weights are computed on the full batch of 256 first, and each
microbatch then contributes `(w·ce).sum()/B`, which is the full-batch mean
exactly.

Metrics are **exact, not Monte Carlo**: `E[max]` by the order-statistic sum and
`E[HV@10]` by the 2-D survival grid, both over the complete categorical
distribution. Normalization is per-target fixed min-max over that target's own
complete 19L table and is never shared across targets. The evaluator
reproduces Phase 1's OXDA numbers to all 16 digits.

## 4. Results

### Experiment A — expected best-of-10 activity

| Target | Base | Mean reward | Best-of-N | seeds |
|---|---|---|---|---|
| OXDA_RHOTO *(dev)* | 0.7175 | 0.7546 ± 0.0013 | **0.7744 ± 0.0020** | 1/3/3 |
| CP2C9_HUMAN | 0.8299 | 0.8472 ± 0.0029 | **0.8687 ± 0.0016** | 1/3/3 |
| HXK4_HUMAN | 0.6729 | 0.6993 ± 0.0038 | **0.7224 ± 0.0021** | 1/3/3 |
| PTEN_HUMAN | 0.8362 | 0.8628 ± 0.0020 | **0.8951 ± 0.0026** | 1/3/3 |
| VKOR1_HUMAN | 0.7718 | 0.8090 ± 0.0068 | **0.8280 ± 0.0011** | 1/3/3 |
| SRC_HUMAN | 0.6871 | 0.7082 ± 0.0038 | **0.7408 ± 0.0028** | 1/3/3 |
| **Average rank** | 3.00 | 2.00 | **1.00** | |
| **Wins (all / excl. OXDA)** | 0/6, 0/5 | 0/6, 0/5 | **6/6, 5/5** | |

### Experiment B — exact expected hypervolume@10

| Target | Base | Scalarization | Hypervolume | seeds |
|---|---|---|---|---|
| OXDA_RHOTO *(dev)* | 0.4510 | 0.4892 ± 0.0004 | **0.5099 ± 0.0018** | 1/3/8 |
| CP2C9_HUMAN | 0.6869 | 0.7132 ± 0.0037 | **0.7442 ± 0.0026** | 1/3/3 |
| HXK4_HUMAN | 0.5229 | 0.5682 ± 0.0016 | **0.6004 ± 0.0024** | 1/3/3 |
| PTEN_HUMAN | 0.6491 | 0.7026 ± 0.0045 | **0.7515 ± 0.0012** | 1/3/3 |
| VKOR1_HUMAN | 0.5771 | 0.6506 ± 0.0050 | **0.6707 ± 0.0008** | 1/3/3 |
| SRC_HUMAN | 0.4800 | 0.5112 ± 0.0033 | **0.5525 ± 0.0039** | 1/3/3 |
| **Average rank** | 3.00 | 2.00 | **1.00** | |
| **Wins (all / excl. OXDA)** | 0/6, 0/5 | 0/6, 0/5 | **6/6, 5/5** | |

**Sensitivity to individual targets.** `aggregate_statistics.csv` also
reports every leave-one-target-out subset. In all twelve of them (six
exclusions × two experiments) the proposed method still ranks first on 5/5
remaining targets. No single enzyme carries either conclusion, and that
includes the development target.

Raw activity scores are **never averaged across targets** — different assays,
no shared unit. Aggregates are ranks and win counts only, and enzymes, not
seeds, are the independent unit. Both tables are reported with and without the
development target; removing OXDA changes nothing.

The ordering is not merely unanimous but large relative to run-to-run noise,
and this now rests on a per-target variance estimate rather than one borrowed
from the development target. Each margin, in pooled standard deviations of
its own target's seeds:

| Target | A: best-of-N over mean reward | B: hypervolume over scalarization |
|---|---|---|
| OXDA_RHOTO *(dev)* | +0.0198 (11.7σ) | +0.0208 (16.4σ) |
| CP2C9_HUMAN | +0.0215 (9.1σ) | +0.0310 (9.6σ) |
| HXK4_HUMAN | +0.0231 (7.6σ) | +0.0322 (15.7σ) |
| PTEN_HUMAN | +0.0323 (13.8σ) | +0.0488 (14.8σ) |
| VKOR1_HUMAN | +0.0190 (3.9σ) | +0.0201 (5.6σ) |
| SRC_HUMAN | +0.0326 (9.9σ) | +0.0413 (11.5σ) |

The weakest separation is VKOR1 — the smallest dataset, with the weakest
activity predictor and the least measurement coverage — and even there the
margin is roughly four to six standard deviations.

## 5. What these numbers are, and what they are not

Every value above is a **predictor score**. `predictor_validation.csv` asks
what that is worth.

**Predictor agreement with real measurements**, fold-0, split by whether the
predictor was fitted on the row:

| Target | Activity head | ρ (train rows) | ρ (unseen test rows) | gap |
|---|---|---|---|---|
| OXDA_RHOTO *(dev)* | A | 0.865 | **0.551** | 0.314 |
| CP2C9_HUMAN | B | 0.995 | **0.880** | 0.115 |
| HXK4_HUMAN | A | 0.866 | **0.679** | 0.188 |
| PTEN_HUMAN | B | 0.908 | **0.587** | 0.321 |
| VKOR1_HUMAN | B | 0.437 | **0.406** | 0.031 |
| SRC_HUMAN | A | 0.995 | **0.833** | 0.162 |

These test values reproduce the collaborator's logged numbers to four decimals
through an independent path. Two things stand out. **The development target
has the second-weakest activity predictor of the six** (ρ=0.55) — every Phase
1–3 conclusion rests on that signal. And VKOR1's activity head never fitted
its data at all (train 0.437 ≈ test 0.406) rather than overfitting it.

**Where the generators actually put their mass:**

| Target | on measured variants | on fold-0 test variants | extrapolated |
|---|---|---|---|
| OXDA_RHOTO *(dev)* | 0.96 | 0.19 | 0.04 |
| HXK4_HUMAN | 0.95 | 0.18 | 0.05 |
| PTEN_HUMAN | 0.65 | 0.13 | 0.35 |
| CP2C9_HUMAN | 0.51 | 0.10 | 0.49 |
| SRC_HUMAN | 0.35 | 0.07 | 0.65 |
| VKOR1_HUMAN | 0.25 | 0.04 | **0.75** |

This is the sharpest limit on Phase 4. On the development target almost all of
the generator's mass sits on variants somebody measured. On VKOR1 three
quarters of it sits on variants nobody has, scored by the weakest predictor in
the set. Across every target only 4–20% of the mass lands where predictor
accuracy has been independently checked.

The comparisons stay valid **as comparisons** — all methods are scored by the
same predictor over the same support, so the ranking is not an artifact of
predictor error unless that error is correlated with the objective being
optimized. But a margin in this table is a predictor margin. **No result here
demonstrates improved biological fitness.** Held-out measurements were read
only after training and checkpoint selection were complete and never fed back
into either.

## 6. Limitations

1. **Predictor-based throughout** — see §5. The dominant limitation.
2. **One η per method, transferred from the development target.** No new
   target is at its own optimum; results are lower bounds.
3. **Single predictor fold (fold 0).** No ensemble or cross-fold uncertainty.
4. **Single training budget (500 steps).** Phase 3 found budget-dependent
   effects on OXDA; that was not re-examined per target.
5. **Six enzymes** is a small sample, and five share a predictor architecture
   and training recipe, so they are not fully independent.
6. **SRC's three-objective setting is not evaluated**, and its 3-head
   architecture is a reconstruction by the collaborator (it loads `strict=True`
   and reproduces the logged numbers, but the original trainer was lost).
7. **Stage-1 predictor provenance is missing** for PTEN, SRC and VKOR1.
8. The best-of-N and hypervolume objectives were compared **against untuned
   baselines at a transferred η**; treat the magnitudes, not the orderings, as
   preliminary.

## 7. Reproducing this

```bash
# 1. audit the datasets
./env/bin/python scripts/cross_enzyme/dataset_audit.py \
    --data-dirs /work/zp70/multifit_additional/data \
                /work/zp70/multifit_extracted/multifit_OXDA_RHOTO_for_fred/data \
    --logs /work/zp70/multifit_additional/training_logs

# 2. build the 19L reward table for one target (GPU, env_multifit)
./env/bin/python scripts/cross_enzyme/prepare_rewards_multi.py \
    --target CP2C9_HUMAN --predictor-dir /work/zp70/multifit_additional \
    --fold 0 --device cuda:0 --batch-size 64

# 3. generate configs, then train (long proteins need --micro-batch)
./env/bin/python scripts/cross_enzyme/gen_cross_configs.py
./env/bin/python train.py --config configs/cross_enzyme/ce_CP2C9_HUMAN_best_of_n.yaml \
    --num-steps 500 --micro-batch 64 --max-forward-batch 64

# 4. tables, predictor validation, figures
./env/bin/python scripts/cross_enzyme/run_tables.py
./env/bin/python scripts/cross_enzyme/predictor_validation.py
./env/bin/python scripts/cross_enzyme/plot_cross_enzyme.py

# 5. check every reported entry against the run artifacts
./env/bin/python scripts/cross_enzyme/verify_tables.py
```

`verify_tables.py` currently runs **262 checks, all passing**. It does not
simply re-run `run_tables.py` — that would only prove determinism. Each check
reaches the same number by a different route: the exact order-statistic
`E[max]` and the exact survival-grid `E[HV@10]` are each compared against a
large Monte Carlo estimate that shares no code with them; the entropy stored
in every run's own `final_metrics.json` is reproduced from the exported
distribution, which ties each distribution file back to the training run that
wrote it rather than trusting a filename; every arm is confirmed to sit at
step 500 (step 0 for the pretrained baselines), so no entry compares models
trained for different budgets; and probabilities are confirmed to sum to one.

Provenance — commit, reward-table checksums, run ids, seeds, metric
definitions and exact-vs-approximate flags — is in
`results/cross_enzyme/provenance.json`. Predictor weights and the
collaborator's unpublished measurements are **not** committed.
