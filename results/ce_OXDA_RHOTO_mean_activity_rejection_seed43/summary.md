# Run `ce_OXDA_RHOTO_mean_activity_rejection_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.523765 | +0.4521 |
| Mean expression (exact) | -0.779331 | -0.515121 | +0.2642 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.4299 | +0.425 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.489665 | +0.03628 |
| Joint entropy (nats) | 8.11427 | 6.71803 | -1.396 |
| Effective substitutions / position | 9.18079 | 2.2725 | -6.908 |
| Expected unique mutations in 10 | 9.97672 | 9.91996 | -0.05676 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
