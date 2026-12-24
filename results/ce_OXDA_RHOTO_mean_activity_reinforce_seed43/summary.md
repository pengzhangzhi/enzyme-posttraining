# Run `ce_OXDA_RHOTO_mean_activity_reinforce_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.100551 | +0.8753 |
| Mean expression (exact) | -0.779331 | -0.232547 | +0.5468 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.50089 | +0.496 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.497723 | +0.04434 |
| Joint entropy (nats) | 8.11427 | 6.06606 | -2.048 |
| Effective substitutions / position | 9.18079 | 1.18401 | -7.997 |
| Expected unique mutations in 10 | 9.97672 | 9.88544 | -0.09128 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
