# Run `tune_OXDA_RHOTO_mean_activity_reinforce_adv_normstd_learning_rate1e-05_seed900`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.105051 | +0.8708 |
| Mean expression (exact) | -0.779331 | -0.217256 | +0.5621 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.52626 | +0.5214 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.501647 | +0.04827 |
| Joint entropy (nats) | 8.11427 | 6.05964 | -2.055 |
| Effective substitutions / position | 9.18079 | 1.17643 | -8.004 |
| Expected unique mutations in 10 | 9.97672 | 9.88506 | -0.09165 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
