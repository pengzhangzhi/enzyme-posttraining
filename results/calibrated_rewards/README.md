# Experiment G — post-training with calibrated rewards

Does replacing a frozen, imperfect predicted reward with an estimate of
`E[measured | predicted]` give a better learning signal for reward-weighted
post-training?

Read [`PROTOCOL.md`](PROTOCOL.md) first: it is a pre-registration, written and
committed before any calibrated reward table was built or any evaluation number
was computed. [`LITERATURE.md`](LITERATURE.md) is the §5 review.
[`../../EXPERIMENT_G.md`](../../EXPERIMENT_G.md) is the report.

## Layout

```
PROTOCOL.md      pre-registration: data roles, metrics, selection rule
LITERATURE.md    the five-paper review
provenance.json  inputs with checksums, design record, limitations
verify.py        independent re-derivation of every load-bearing number
scripts/         g0 .. g6, figures_g.py, provenance_g.py, common_g.py
tables/          every exported aggregate table (CSV)
figures/         four figures, each as PDF + PNG + source CSV
```

## Reproducing

```bash
cd /path/to/enzyme-posttraining
for s in g0_protocol_audit g1_characterize g2_calibration_compare \
         g3_build_reward_tables g4_retrospective; do
  ./env/bin/python results/calibrated_rewards/scripts/$s.py
done
sbatch slurm/g_calibrated.sh      # 6 arms x 3 seeds
sbatch slurm/g_lsc_paper.sh       # the published-LSC arm
sbatch slurm/g_seeds.sh           # 5 further seeds for every arm
sbatch slurm/g_repro.sh           # identical-config replicates
./env/bin/python results/calibrated_rewards/scripts/g5_evaluate_runs.py
./env/bin/python results/calibrated_rewards/scripts/g6_reproducibility.py
./env/bin/python results/calibrated_rewards/scripts/figures_g.py
./env/bin/python results/calibrated_rewards/scripts/provenance_g.py
./env/bin/python results/calibrated_rewards/verify.py
```

`g3` writes `data/predictions_calibrated_*.csv`. Those are transformed
proprietary predictor output, are gitignored, and must not be committed; `g3`
rebuilds them from `data/predictions_fold0.csv` in a few seconds.

## Data roles

The MultiFit predictor was fit five times under
`KFold(n_splits=5, shuffle=True, random_state=0)`, so the five test sets
**partition** the 6387 measured variants. That gives three disjoint roles:

| Role | Population | n | Predictions |
|---|---|---|---|
| `FIT` | each fold's train + val | 5109 | — |
| `DEV` | fold-1..4 test sets | 5109 | out-of-fold |
| `EVAL` | fold-0 test set | 1278 | fold-0 (out-of-sample there) |

No calibration map ever sees an `EVAL` label. `EVAL` was nonetheless inspected
by Experiments D, E and F, so every `EVAL` number here is **exploratory**.

## What not to repeat

* The 5-fold **ensemble** table looks far more accurate than any single fold on
  `EVAL` (+0.81 vs +0.55 Spearman) purely because four of its five members
  trained on those labels. It must not be used as a reward for anything
  evaluated on `EVAL`. No frozen run in this repository does.
* `train.py` is **not** bit-reproducible (`train.py:102`). Two executions of an
  identical configuration at an identical seed differ in experimental mean by
  up to ~0.018 — larger than any difference between reward representations
  measured here. Seed-to-seed spread in this repository is mostly
  nondeterminism, not the seed.
