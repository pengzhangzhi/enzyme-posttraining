# Run `full_mean_expression`

- objective: **mean_expression** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `a2e092b-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.819557 | +0.1563 |
| Mean expression (exact) | -0.779331 | -0.371191 | +0.4081 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.12283 | +0.1179 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.467823 | +0.01444 |
| Joint entropy (nats) | 8.11427 | 6.78759 | -1.327 |
| Effective substitutions / position | 9.18079 | 2.43619 | -6.745 |
| Expected unique mutations in 10 | 9.97672 | 9.92341 | -0.05331 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
