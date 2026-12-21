# Run `full_mean_activity_seed43`

- objective: **mean_activity** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `bae5da9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.576417 | +0.3995 |
| Mean expression (exact) | -0.779331 | -0.610688 | +0.1686 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.22612 | +0.2212 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.469273 | +0.01589 |
| Joint entropy (nats) | 8.11427 | 6.49809 | -1.616 |
| Effective substitutions / position | 9.18079 | 1.82382 | -7.357 |
| Expected unique mutations in 10 | 9.97672 | 9.9087 | -0.06801 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
