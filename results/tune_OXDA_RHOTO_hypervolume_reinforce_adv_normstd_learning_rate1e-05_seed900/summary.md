# Run `tune_OXDA_RHOTO_hypervolume_reinforce_adv_normstd_learning_rate1e-05_seed900`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.57947 | +0.3964 |
| Mean expression (exact) | -0.779331 | -0.322512 | +0.4568 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.52255 | +0.5176 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.508835 | +0.05545 |
| Joint entropy (nats) | 8.11427 | 6.35881 | -1.755 |
| Effective substitutions / position | 9.18079 | 1.5867 | -7.594 |
| Expected unique mutations in 10 | 9.97672 | 9.90129 | -0.07543 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
