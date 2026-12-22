# Run `scal_eta20`

- objective: **scalarized** (eta=20.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `caec5f9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.351016 | +0.6249 |
| Mean expression (exact) | -0.779331 | -0.187855 | +0.5915 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.34128 | +0.3364 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.484953 | +0.03157 |
| Joint entropy (nats) | 8.11427 | 6.41371 | -1.701 |
| Effective substitutions / position | 9.18079 | 1.67625 | -7.505 |
| Expected unique mutations in 10 | 9.97672 | 9.90454 | -0.07217 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
