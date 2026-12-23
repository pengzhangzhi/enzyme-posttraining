# Run `tune_OXDA_RHOTO_scalarized_affine_rwr_eta100_learning_rate1e-05_seed900`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.308827 | +0.6671 |
| Mean expression (exact) | -0.779331 | -0.200526 | +0.5788 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.37433 | +0.3694 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.489214 | +0.03583 |
| Joint entropy (nats) | 8.11427 | 6.36716 | -1.747 |
| Effective substitutions / position | 9.18079 | 1.6 | -7.581 |
| Expected unique mutations in 10 | 9.97672 | 9.9016 | -0.07512 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
