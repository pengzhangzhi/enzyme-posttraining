# Run `full_best_of_n`

- objective: **best_of_n** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ede33f5-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.97062 | +0.005268 |
| Mean expression (exact) | -0.779331 | -0.923315 | -0.144 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.32962 | +0.3247 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.471142 | +0.01776 |
| Joint entropy (nats) | 8.11427 | 6.98369 | -1.131 |
| Effective substitutions / position | 9.18079 | 2.96398 | -6.217 |
| Expected unique mutations in 10 | 9.97672 | 9.93158 | -0.04514 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
