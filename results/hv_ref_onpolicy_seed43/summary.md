# Run `hv_ref_onpolicy_seed43`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `a003536-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.532096 | +0.4438 |
| Mean expression (exact) | -0.779331 | -0.29606 | +0.4833 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53445 | +0.5295 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.508095 | +0.05471 |
| Joint entropy (nats) | 8.11427 | 6.42407 | -1.69 |
| Effective substitutions / position | 9.18079 | 1.69371 | -7.487 |
| Expected unique mutations in 10 | 9.97672 | 9.90396 | -0.07275 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
