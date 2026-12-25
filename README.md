# Post-training generative models for scientific discovery — enzyme engineering

Reward-weighted post-training of ESM2 for **single-point enzyme mutation
design**, where the *same* algorithm optimizes different scientific-discovery
objectives and only the per-sample reward weight changes.

Target: **OXDA_RHOTO** (D-amino acid oxidase, *Rhodotorula toruloides*), two
objectives — enzyme **activity** and **expression**.

Supporting experiments for the manuscript *How to Post-Train Generative Models
for Scientific Discovery?*

---

## 1. The hypotheses we are testing

Different downstream applications want different *properties of the generated
distribution*, not just a higher mean:

| Experiment | Objective | Hypothesis |
|---|---|---|
| **A** | expected best-of-$N$ activity | Best-of-$N$ post-training produces a more favourable **upper tail** of the activity distribution than mean-reward post-training, which is what matters when you screen $N$ candidates. |
| **B** | expected hypervolume of $N$ mutants | Hypervolume post-training captures **complementary activity/expression trade-offs** better than a fixed 0.5/0.5 scalarization. |

Neither is assumed. Both are tested, and mean-reward maximization is the
baseline that has to be beaten.

### The whole method

```python
x    = generator.sample(B)                                  # fresh on-policy rollout
g    = objective.marginal_reward(reward_fn(x))              # objective-specific
loss = ((1 + eta * minmax_norm(g)) * generator.ce_loss(x)).mean()
```

That is all of it (`train.py::train_step`). Weights always lie in
$[1, 1+\eta]$ and are always detached. There is deliberately **no** KL
regularizer, PPO/GRPO, replay buffer, negative weight, reference anchor or
entropy bonus — we are testing the simplest form first. Everything else in this
repository is predictor integration, evaluation and experiment infrastructure.

---

## 2. How the predictor is integrated

The reward is the collaborator's frozen **MultiFit 2-head joint model** (shared
`esm2_t33_650M_UR50D` encoder, one LM head per assay), distributed as
`multifit_OXDA_RHOTO_for_fred.zip` with five cross-validation folds.

It is **never imported**. `scripts/prepare_rewards.py` shells out to the
collaborator's own `code/predict.py` in a separate, pinned environment
(`transformers==4.42.4` — `model.py` subclasses transformers' internal ESM
classes, so the pin is load-bearing), scores every mutant once, and writes a
CSV. Post-training then only reads that table.

```
scripts/prepare_rewards.py  ->  data/predictions_fold0.csv  ->  rewards.RewardTable
         (env_multifit)                  (cached)                    (env)
```

Because generation is restricted to single substitutions, the search space is
only $19L = 19 \times 364 = 6{,}916$ sequences, so caching is exact and
complete — the predictor never runs during ESM2 training.

### Reward interface

```python
class RewardTable:
    def __call__(self, positions, amino_acids) -> Tensor:   # [B, 2] activity, expression
    def normalize(self, rewards)             -> Tensor      # fixed min-max bounds
```

To swap in a different fold, a five-fold ensemble, improved predictors,
experimental measurements, or another enzyme target, replace the CSV. Nothing
in `generator.py`, `objectives.py`, `metrics.py` or `train.py` changes.

---

## 3. Setup

```bash
# post-training environment (ESM2-35M, torch 2.6, transformers 4.54.1)
micromamba create -y -p ./env -c conda-forge python=3.11 pip
./env/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
./env/bin/pip install transformers==4.54.1 pandas numpy scipy matplotlib pyyaml pytest tqdm pymoo biopython

# predictor environment (pinned; only needed to build the reward table)
micromamba create -y -p ./env_multifit -c conda-forge python=3.10 pip
./env_multifit/bin/pip install torch --index-url https://download.pytorch.org/whl/cu121
./env_multifit/bin/pip install "transformers==4.42.4" "numpy<2" "pandas>=2.1,<3" \
    "scikit-learn>=1.3,<1.7" "scipy>=1.11" pyyaml tqdm
```

`requirements.txt` lists the post-training dependencies.

---

## 4. Preparing or replacing the reward table

```bash
python scripts/prepare_rewards.py \
    --predictor-dir /path/to/multifit_OXDA_RHOTO_for_fred \
    --fold 0
```

This enumerates all 6,916 single mutants, scores them with that fold's
checkpoint, and writes:

| file | contents |
|---|---|
| `data/predictions_fold0.csv` | `mutation,position,wt_aa,mut_aa,sequence,activity,expression,activity_normalized,expression_normalized` |
| `data/predictions_fold0.meta.json` | wild-type checksum, checkpoint + its sha256, fold, score directions, fixed normalization bounds, counts, environment, split recipe |
| `data/raw_predictor_output_fold0.csv` | the predictor's own output, unmodified |
| `data/measured_labels_fold0.csv` | ProteinGym labels + that fold's train/val/test membership (**never used during post-training**) |

Useful flags: `--fold {0..4}`, `--device`, `--batch-size`,
`--skip-predict` (rebuild the table from an existing raw output).

### Five-fold ensemble reward

Any single fold has already seen ~74% of the 19L search space as training data
(see [`REPORT.md`](REPORT.md) section 5), so a single-fold reward is partly a
memorised surface. After scoring all five folds, build the ensemble:

```bash
for f in 0 1 2 3 4; do
    python scripts/prepare_rewards.py --predictor-dir /path/to/predictor --fold $f
done
python scripts/make_ensemble_rewards.py          # -> data/predictions_ensemble.csv
python train.py --config configs/ensemble_mean_activity.yaml
python train.py --config configs/ensemble_best_of_n.yaml
```

The ensemble table also carries `activity_std_across_folds` /
`expression_std_across_folds` — the only uncertainty handle available. The folds
share 4/5 of their training data, so that spread understates true uncertainty.

**The prediction CSVs are gitignored** — they are the collaborator's
unpublished predictor output. Regenerate them locally with the command above.

### What is validated before training can start

`RewardTable` refuses to load a table that fails any of:

- every sequence exactly one substitution from wild type, at the annotated position;
- `wt_aa` annotations consistent with the wild-type sequence (catches off-by-one indexing);
- mutation ids consistent with their own fields;
- all 19L mutations present — **missing predictions raise, they are never
  silently given zero reward**;
- no duplicate mutation ids, no wild-type "mutations", no non-canonical residues;
- all rewards finite.

Normalization bounds are computed once from the full table and stay fixed; the
two properties are never normalized per batch.

---

## 5. How mutation sampling works

$p(\text{position},\text{aa}) = p(\text{position}) \cdot p_\theta(\text{aa}\mid\text{position})$
with $p(\text{position}) = 1/L$ **fixed by construction**. Post-training learns
*which substitution* to propose at a position, never which position to mutate.

Per sample: pick a position uniformly → replace it with `<mask>` → run ESM2 →
take the logits at the masked token → exclude the wild-type residue and all
non-canonical tokens → softmax over the remaining **19** amino acids → sample.

Implementation details that matter:

- the residue→token offset is **inferred and verified**, not assumed (BOS/EOS);
- sampling and `ce_loss` use the identical amino-acid restriction and temperature,
  so the cross entropy is the exact NLL of the sampling distribution;
- cross entropy is computed only at the masked residue and returned **per sample**;
- sampling runs under `no_grad`; logits are recomputed with gradients for training;
- dropout is disabled permanently (`model.eval()`) so sampling and training
  distributions match;
- no gradient flows through the sampled amino-acid identity;
- repeated positions in a batch are deduplicated for the forward pass while the
  multiplicity of sampled mutations is preserved in the objective.

---

## 6. Running each objective

```bash
python train.py --config configs/mean_activity.yaml     # expected activity
python train.py --config configs/best_of_n.yaml         # expected best-of-10 activity
python train.py --config configs/scalarized.yaml        # 0.5 activity + 0.5 expression
python train.py --config configs/hypervolume.yaml       # expected hypervolume of 10
python train.py --config configs/mean_expression.yaml   # expression-only diagnostic
```

All pilots plus the base-ESM2 baseline in one go:

```bash
bash scripts/run_pilots.sh                     # 100 steps, seed 42
STEPS=1000 bash scripts/run_pilots.sh          # full budget
STEPS=1000 SEED=43 bash scripts/run_pilots.sh  # replicate seeds: 43, 44
```

CLI overrides: `--run-name`, `--seed`, `--num-steps`, `--eta`, `--resume`.

Every run writes `results/<run_name>/`:

```
config.yaml              run_metadata.json     metrics.csv
final_metrics.json       summary.md            mutation_distribution.csv
checkpoint_last/         figures/
```

`metrics.csv` logs step, weighted loss, gradient norm, weight mean/min/max,
batch activity and expression, number of unique sampled mutations, wall-clock
time, and every evaluation metric at the evaluation interval.
`run_metadata.json` records seed, model id, predictor checkpoint and fold,
reward-table sha256, code version, hardware and dependency versions.

---

### Comparing runs across seeds

```bash
python scripts/summarize_runs.py --runs results/full_* \
    --baseline results/full_base_esm2 --markdown
```

Runs whose names differ only by a `_seed<NN>` suffix are grouped and reported as
`mean ± half-range`, so a gap between methods can be read against the
seed-to-seed spread of the same method. Tail statistics in particular
(`activity_p99`) are noisy enough across seeds that single-run differences
should not be trusted.

---

## 7. Evaluating a checkpoint

```bash
python evaluate.py --checkpoint results/best_of_n/checkpoint_last --exact-hv \
    --out metrics.json --export-distribution dist.csv
python evaluate.py --base          # the pretrained ESM2 baseline
```

The mutation space is small enough to enumerate, so **most metrics are exact**,
with no sampling noise:

- `generator.enumerate_probabilities()` → the full $[L, 20]$ conditional
  distribution, asserted to sum to one per position, to sum to one jointly, to
  put exactly zero mass on wild-type substitutions, and to keep the position
  marginal uniform;
- **expected reward** — $\sum p\cdot r$;
- **expected best-of-$N$** — exactly, via $\sum_i r_{(i)}(F_i^N - F_{i-1}^N)$,
  for $N \in \{1,2,5,10,20,50,100\}$, in float64;
- **discovery probability** — $1-(1-p_{\text{success}})^N$ at thresholds taken
  from the *pretrained* model's reward quantiles before training, so they are
  identical across methods;
- **expected hypervolume** — Monte Carlo with ≥10,000 groups and **common random
  numbers** across models, plus an exact finite-landscape computation
  ($\mathbb{E}[\mathrm{HV}] = \sum_{a,b} \Delta x_a \Delta y_b (1-(1-S_{ab})^N)$);
- **diversity** — joint entropy, mean conditional amino-acid entropy, effective
  support size, expected unique mutations within a budget, substitution
  frequencies. The position distribution is fixed, so uniform position coverage
  is *not* learned diversity and is reported only as the constant $\log L$ term.

---

## 8. Figures

```bash
python plot_results.py \
    --runs pilot_mean_activity pilot_best_of_n pilot_scalarized pilot_hypervolume \
    --base pilot_base_esm2 \
    --out results/figures
```

PDF and PNG are written for each: **A** training curves, **B** best-of-$N$
results, **C** multi-objective results and Pareto fronts, **D** distribution
diagnostics (predictor accuracy by position, entropy change by position,
predicted fitness across positions).

---

## 9. Changing hyperparameters

Edit `configs/default.yaml` (all objective configs inherit from it via `_base_`)
or override on the CLI. Initial settings:

| parameter | value | | parameter | value |
|---|---|---|---|---|
| generator | ESM2-35M, full fine-tune | | reward weight $\eta$ | 1.0 |
| mutations / sequence | 1 | | screening budget $N$ | 10 |
| position sampling | uniform | | reference groups $M$ | 32 |
| temperature | 1.0 | | pilot / full steps | 100 / 1000 |
| rollout batch $B$ | 256 | | log / eval / ckpt interval | 10 / 25 / 100 |
| learning rate | 1e-5 constant | | seeds | 42, 43, 44 |
| optimizer | AdamW, wd 0 | | mixed precision | bf16 rollouts+training |

Ablations are config changes only. `scripts/gen_sweep.py` writes one config
per point:

```bash
./env/bin/python scripts/gen_sweep.py bon eta=5,10,20,40    # best-of-N family
./env/bin/python scripts/gen_sweep.py hv  M=1,8 eta=60      # cross product
```

| ablation | values | notes |
|---|---|---|
| `eta` | 0, 1, 3, 5, 10, 20, 40, 60, 100 | broad plateau above ~20 |
| `N` (budget) | 1, 5, 10, 20, 50 | `N=1` *is* mean-reward exactly |
| `batch_size` | 64, 128, 256, 512 | |
| `M` | 1, 8, 32, 128, 512 | reference groups |
| `learning_rate` | 3e-6, 1e-5, 3e-5 | 1e-5 best for both objectives |
| `reference_mode` | `onpolicy`, `fixed`, `periodic` | + `reference_update_interval` |
| `weighting` | `affine`, `pure`, `exp` | `affine` is the method |
| `snapshot_interval` | 0 (off), or e.g. 100 | numbered checkpoints |
| `predictions_csv` | single fold vs five-fold ensemble | |

Every default reproduces the original algorithm; the ablation knobs are inert
unless set.

`micro_batch_size` controls gradient accumulation; it must divide
`batch_size`, and accumulation reproduces the full weighted batch mean exactly
(tested).

**GPU memory.** ESM2 attention is O(B · heads · L²) and L = 366 here, so a
training step holds roughly 60 GB at `micro_batch_size: 256`. That fits one
H200 or A100-80GB comfortably but only one run per GPU. Both knobs can be
overridden on the CLI without editing a config:

```bash
./env/bin/python train.py --config configs/best_of_n.yaml \
    --micro-batch 32 --max-forward-batch 32      # fits a 24 GB card
```

Both are **memory only**. `micro_batch_size` changes gradient-accumulation
chunking, and the accumulated gradient was verified identical across chunk
sizes {1, 2, 4, 8} to float32 rounding (max abs 1.1e-6, relative L2 3.5e-7 on
a gradient of norm 27.9). `max_forward_batch` only chunks rollout forward
passes. Measured: micro-batch 32 needs ~10 GB, so an 11 GB card is not enough
— use 16 or less there, or let `scripts/run_batch.sh` halve it for you on OOM.

### Running many configs on a shared cluster

```bash
# one Slurm job per config
STEPS=500 bash scripts/submit_sweep.sh configs/sweep/bon_eta*.yaml

# several configs sequentially in ONE job -- much better when queue wait
# dominates compute, which it usually does for these ~6-minute runs
STEPS=500 MICRO=32 bash scripts/submit_batch.sh mytag configs/sweep/a.yaml configs/sweep/b.yaml

# continue finished runs instead of retraining
STEPS=2000 RESUME=1 bash scripts/submit_sweep.sh configs/sweep/bon_eta20.yaml
```

`run_batch.sh` takes a per-config lock in `.locks/`, so the same batch can be
submitted to several partitions at once and whichever job gets a GPU first
does the work; the others skip it. A config that fails releases its lock so a
later job retries it. It also halves the micro-batch and retries on CUDA OOM,
which matters on scavenger partitions that hand out anything from an 11 GB
2080 to a 141 GB H200.

---

## 10. Tests

```bash
./env/bin/python -m pytest tests/ -q
```

147 tests. Covers mutation validity, uniform positions, wild-type exclusion,
sampling/loss agreement, reward lookup and every validation failure mode,
weight bounds, best-of-$N$ reduction at $N=1$ and monotonicity, hypervolume
against hand-computed examples and **pymoo**, exact-vs-Monte-Carlo agreement,
gradient finiteness and detachment, gradient-accumulation equivalence, and the
$\eta = 0$ null.

`tests/test_ablations.py` additionally pins the Phase-3 knobs: that every
default reproduces the original algorithm, that a fixed reference pool
decouples a candidate's reward from its batch-mates while the on-policy pool
does not, that the exact population marginal rewards agree with Monte Carlo
and reduce correctly at $N=1$, and that a descent step on the reward-weighted
CE loss is exactly a REINFORCE ascent step on $E_p[g]$.

Synthetic cases validate the implementation only — they are never used as
scientific results.

---

### Reproducibility: the seed is not enough

`seed` is recorded in every run's config, but on its own it does **not**
reproduce a run. `train.py` sets `torch.manual_seed`, while CUDA reductions
and atomics stay non-deterministic by default. Measured: `bon_eta100` at
seed 42 gave E[best-of-10] = 1.59222 on one run and 1.57898 on another, with
identical config, seed, torch build and GPU model. That gap is two thirds of
the three-seed standard deviation, so most of the apparent seed variance in
the reported numbers is run-to-run non-determinism, not seed.

Set `deterministic: true` to pin a run. It sets `CUBLAS_WORKSPACE_CONFIG`,
enables `torch.use_deterministic_algorithms(..., warn_only=True)` and disables
`cudnn.benchmark`:

```bash
./env/bin/python train.py --config configs/sweep/dettest.yaml \
    --num-steps 30 --run-name dettest_A
./env/bin/python train.py --config configs/sweep/dettest.yaml \
    --num-steps 30 --run-name dettest_B
diff <(cut -d, -f1,2 --complement results/dettest_A/metrics.csv) \
     <(cut -d, -f1,2 --complement results/dettest_B/metrics.csv)
```

Verified on an H200: the two runs' metrics are byte-identical apart from
`step` and `wall_clock_s`, and no `warn_only` fallback was triggered, so every
op used had a deterministic kernel. It is **off by default** so that existing
results stay comparable and nothing gets slower; turn it on when you need a
run to be reproducible rather than merely seeded.

---

## 11. Current limitations

- **Predictor rewards are not measured fitness.** A higher training-predictor
  reward does not establish higher true biological fitness.
- **The predictor has seen most of the search space.** All 6,387 measured
  variants are single mutants inside the 19L space (92.3% coverage), and 5,109
  of them are in fold 0's train+val split. Post-training reward is therefore
  largely an in-distribution quantity for the reward model. Held-out labels are
  never used for training or checkpoint selection, but the honest
  generalization check is the fold-0 **test** split (1,278 variants) and the
  other folds.
- Predictor accuracy varies by residue position; `evaluate.py`/Figure D report
  it per position where ≥5 held-out labels exist.
- Cross-validation folds share training data, so cross-fold agreement is **not**
  independent validation.
- Single substitutions only; no indels or length changes.
- Position distribution is uniform and fixed — this framework does not learn
  where to mutate.
- One seed per objective in the pilots; the Phase 2 headline configurations
  are reported over three seeds (`ABLATIONS.md` §0), the exploratory ablation
  arms are single-seed and labelled as such.
- A run is not reproducible from its seed alone unless `deterministic: true`
  is set; see above.

---

## 12. Layout

```
generator.py    ESM2 init, mutation sampling, masked CE, exact enumeration
rewards.py      cached landscape, coverage validation, fixed normalization
objectives.py   mean / best-of-N / scalarized / hypervolume marginal rewards,
                reference sampling, exact 2-D hypervolume
metrics.py      expected reward, exact best-of-N, discovery probability,
                expected hypervolume, entropy and diversity
train.py        shared post-training loop, config, checkpointing, logging
evaluate.py     full checkpoint evaluation, distribution export
plot_results.py figures A-D from saved results
scripts/        prepare_rewards.py (predictor integration),
                make_ensemble_rewards.py, predictor_analysis.py, run_pilots.sh
configs/        default.yaml + one per objective
tests/          unit tests
```

See [`REPORT.md`](REPORT.md) for what has been run, what was verified, the pilot
results and the outstanding tasks.

### Experiment C: discovery under unknown preferences

Scores saved candidate distributions under a downstream preference that is
revealed only *after* the pool is generated. Purely retrospective and CPU-only
-- it reads each run's exported `mutation_distribution.csv` and loads no model:

```bash
./env/bin/python scripts/preference_eval.py --N 10 --out results/preference
./env/bin/python plot_ablations.py preference \
    --preference results/preference/preference_curves.json
```

The metric is `metrics.preference_averaged_best_of_n`, validated by
`tests/test_preference.py`. See `EXPERIMENT_C.md` for results.

### Phase 4: cross-enzyme generalization

Repeats the two primary comparisons on five additional targets (CP2C9, HXK4,
PTEN, VKOR1, SRC) alongside the OXDA development dataset. Needs GPU: the
collaborator shipped no post-training outputs for the new targets, so both the
19L reward tables and the runs are built here.

```bash
./env/bin/python scripts/cross_enzyme/dataset_audit.py \
    --data-dirs /work/zp70/multifit_additional/data \
                /work/zp70/multifit_extracted/multifit_OXDA_RHOTO_for_fred/data \
    --logs /work/zp70/multifit_additional/training_logs
./env/bin/python scripts/cross_enzyme/prepare_rewards_multi.py --target CP2C9_HUMAN \
    --predictor-dir /work/zp70/multifit_additional --fold 0 --device cuda:0
./env/bin/python scripts/cross_enzyme/gen_cross_configs.py
./env/bin/python train.py --config configs/cross_enzyme/ce_CP2C9_HUMAN_best_of_n.yaml \
    --num-steps 500 --micro-batch 64 --max-forward-batch 64
./env/bin/python scripts/cross_enzyme/run_tables.py
./env/bin/python scripts/cross_enzyme/predictor_validation.py
./env/bin/python scripts/cross_enzyme/plot_cross_enzyme.py
./env/bin/python scripts/cross_enzyme/verify_tables.py
```

Best-of-N beats mean reward and hypervolume beats scalarization on 6/6 targets
(5/5 excluding the development target). Every number is a predictor score --
see `CROSS_ENZYME.md` §5 for how far that reaches on each target.

### Baseline comparisons

```bash
./env/bin/python -I scripts/baselines/audit_baselines.py
./env/bin/python -I scripts/baselines/retro_cross_enzyme.py
./env/bin/python -I scripts/baselines/cross_enzyme_tables.py
./env/bin/python -I scripts/baselines/tune_arms.py
./env/bin/python -I scripts/baselines/run_benchmark.py
./env/bin/python -I scripts/baselines/analyze_benchmark.py
./env/bin/python -I scripts/baselines/plot_baselines.py
./env/bin/python -I scripts/baselines/provenance.py
```

Eleven methods audited across 175 runs, three published methods reviewed and two
of their objectives verified identical to ours after normalization, a 1,296-run
controlled categorical benchmark comparing six optimizers, and a 2 x 3
objective-versus-optimizer matrix. Phase 5 reported that the objective accounts for
2.4x to 361x more of the improvement than the optimizer does. **That claim is
withdrawn.** A Phase 6 audit found the definition let opposite-signed
per-objective gaps cancel (1.8x to 9.8x once corrected), that GRPO's clip never
bound once in 204,800 sample-updates, and that two competitor runs certified
directly comparable were omitted in a way that flips a headline cell. On the
fully tuned Phase 6 benchmark the ratio is **0.6x to 1.7x and the hypothesis is
contradicted** -- see `BASELINE_BENCHMARK.md`. Retained here for the method
audit and the controlled categorical benchmark: see `BASELINES.md`, the
correction notice at its top, and `results/benchmark/phase5_audit.md`;
artifacts in `results/baselines/`.

## Phase 6: comprehensive post-training benchmark

```bash
./env/bin/python scripts/benchmark/plan_runs.py tune > .tasks/tune.tsv
N=8 bash scripts/benchmark/submit_sweep.sh .tasks/tune.tsv tune
./env/bin/python scripts/benchmark/select_hparams.py
./env/bin/python scripts/benchmark/plan_runs.py main > .tasks/main.tsv
N=8 bash scripts/benchmark/submit_sweep.sh .tasks/main.tsv main
bash scripts/benchmark/run_all.sh          # CPU; rebuilds every artifact
```

Seven methods -- uniform, pretrained, rejection fine-tuning, a DPO-style
objective, REINFORCE, GRPO at two gradient budgets, and affine RWR -- each
tuned on a common grid with held-out tuning seeds and trained on all six enzyme
targets at three evaluation seeds, at a matched reward budget of 128,000
evaluations per run. 360 training runs, 444 exact evaluations.

The objective helps every method on nearly every enzyme (59 of 60 cells), and
helps affine RWR 2.5x to 10x more than any competitor. But affine RWR is the
**worst of the five learned arms** under the individual-reward objectives
(REINFORCE beats it by 0.0183, p = 9e-06) and **does not win the hypervolume
table** (REINFORCE ranks first). Under the discovery objectives the three
leading arms are separated by margins inside the measured hardware noise floor.
See `BASELINE_BENCHMARK.md`; artifacts in `results/benchmark/`.

## Experiment E: predicted vs. experimental discovery

```bash
./env/bin/python results/experimental_transfer/scripts/reproduce_d.py   # gate
./env/bin/python results/experimental_transfer/scripts/verify_e.py      # 34 checks
```

Retrospective, OXDA only, nothing trained. Across the 322 frozen OXDA runs
that share one reward table, a run's improvement in **predicted** Best@N
predicts its improvement in **measured** Best@N at N = 1 (Spearman **+0.74**)
and not at N = 10 (**+0.10**, CI spanning zero). Mean measured change runs
from +0.009 at N = 1 to **-0.054** at N = 500: post-training raises average
measured activity and lowers large-budget discovery, for every objective and
every optimizer.

The mechanism: the reward predictor's rank agreement with measurement falls
from 0.55 overall to **+0.03** among its own top decile -- below a
correlation-matched tail-neutral null -- while the expected maximum weights
exactly that region with weight `N*F(r)^(N-1)`. The apparent tail optimism is
*not* evidence of surrogate bias; it matches the attenuation null exactly.
See `EXPERIMENT_E.md`; artifacts in `results/experimental_transfer/`.

## Experiment F: where the measured mean gain comes from

```bash
./env/bin/python results/experimental_mean_analysis/verify.py   # 49 checks
```

Retrospective, OXDA only, nothing trained. N = 1 is the mean, so Experiment E's
one strong transfer point is the mean -- and because the mean is *linear* in the
proposal distribution, its change decomposes **exactly** over any partition of
the 6916 enumerated candidates (verified to 1e-16).

Decomposed that way, post-training raises measured mean activity mostly by
**avoiding failures, not by finding winners**. Mean-reward training takes the
bottom measured-activity quintile from 0.158 to **0.069** of its proposal mass;
the bottom two quintiles supply **89%** of its measured gain and the top
quintile **11%**. Across all 322 frozen runs: **61%** from the bottom two, 13%
from the top.

The predictor's reliability has the matching shape. Bottom-vs-top quintile
concordance is **0.90**; adjacent quintiles **0.62**; mean within-quintile
Spearman **+0.12**. Mean measured activity rises monotonically across predicted
deciles 1-9 and then stops (decile 10 - decile 9 = +0.007, CI [-0.022, +0.036]),
**3.5 SD below** a correlation-matched tail-neutral null. A reward model that
separates failures from successes but cannot order successes among themselves is
exactly a model that raises the mean and not the maximum.

Negative result: **20.5%** of runs improve the predicted mean and worsen the
measured one. See `EXPERIMENT_F.md`; artifacts in
`results/experimental_mean_analysis/`.

> **Qualified by Experiment G.** Replicated on 5109 disjoint variants with
> out-of-fold predictions, the coarse-versus-fine result above holds to three
> decimals, but the *saturation* result does not: the top decile rises by
> +0.044 (CI [+0.029, +0.058], z = -1.96 vs the same null), not the +0.007 and
> z = -3.5 measured here on n = 128. Attenuation at the top is real but modest;
> the flatness was partly small-sample noise. See `EXPERIMENT_G.md` §3.

## Experiment G: post-training with calibrated rewards

Does correcting the reward model's known limitations give post-training a
better learning signal? **No — and the experiment can say so as a measured
null rather than an unresolved one.**

| Method | Experimental Mean |
|---|---|
| Uniform | 0.208 |
| Pretrained | 0.229 |
| Standard reward optimization | 0.248 ± 0.007 |
| Calibrated reward (binned, pre-registered) | 0.248 ± 0.010 |

Six reward representations were compared — original, linear, binary, binned,
isotonic, and an LSC transform — plus the published LSC variant, at eight seeds
each. None beat the raw reward.

What makes the null interpretable is the `linear` arm. A positive affine
rescaling of the reward is an **exact no-op** for `train.py`'s weights, so that
arm's true effect is zero by construction. It moves the experimental mean by up
to **0.020** across seeds — more than any difference between actual methods.
The cause is pinned down: the `1e-8` epsilon in `objectives.py`'s
`minmax_norm` leaves a `4e-6` residual in the weights, which 500 training steps
amplify ~5000× into the endpoint. On fixed hardware the pipeline is otherwise
bit-reproducible.

Three other findings:

- **Calibration does improve the predictor** (out-of-sample R² 0.232 → 0.254,
  paired CI excluding zero) — it just doesn't improve post-training.
- **It makes outcome estimates worse.** The two best calibration maps are the
  two worst estimators of a post-trained model's measured mean. An exact
  decomposition shows the raw score only looks better through error
  cancellation.
- **The 5-fold ensemble predictor is unusable for evaluation** — four of its
  five members trained on the held-out labels (Spearman +0.81 vs +0.55
  out-of-fold). No existing run uses it.

Practical consequence for this repo: **three-seed arms differing by less than
~0.03 cannot be distinguished**, which covers several objective comparisons in
Experiments D and F. Findings that involve no training are unaffected.

See `EXPERIMENT_G.md`; artifacts in `results/calibrated_rewards/`, protocol
pre-registered in `results/calibrated_rewards/PROTOCOL.md`.

### Machine-readable results for papers and figures

The tables in `REPORT.md` and `ABLATIONS.md` are hand-written prose. Do not
build figures from them. Regenerate the CSVs instead:

```bash
./env/bin/python scripts/paper_tables.py --step 500 --out results/paper
```

This writes `results/paper/`: one `master_runs_step<N>.csv` with every run x
every evaluation metric at a matched, pinned step, one `table_*.csv` per
results table, and a `provenance.json` recording the git SHA, the pinned step
and whether the working tree was dirty. Values are emitted unrounded, so
rounding stays a formatting decision made once in the paper.

Two things the script is careful about, both of which have already bitten this
project:

* It pins from `metrics.csv`, never `final_metrics.json`. Several runs were
  resumed to 2,000 steps, so final metrics compare different budgets.
* It never substitutes the Monte Carlo hypervolume for the exact one. Both
  columns are emitted side by side, and any metric that had to be pinned at a
  step other than the one requested is listed in `offstep_metrics`.

What is **not** in Git, by design: `results/*/mutation_distribution.csv` (the
full learned distribution over all 6,916 mutants, which also carries the
collaborator's unpublished predictor columns) and `results/*/checkpoint_last/`
(26 GB of weights). Both live on disk under `results/`. For handing the
numbers to a collaborator without the checkpoints:

```bash
tar czf distributions_and_tables.tar.gz \
    results/*/mutation_distribution.csv results/paper/ results/*.json
```
