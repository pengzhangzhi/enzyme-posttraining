# Run `full_eta0_null`

- objective: **mean_activity** (eta=0.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `b5f4902-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -1.37172 | -0.3958 |
| Mean expression (exact) | -0.779331 | -1.32305 | -0.5437 |
| Expected best-of-10 activity (exact) | 1.00491 | 0.711945 | -0.293 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.420255 | -0.03313 |
| Joint entropy (nats) | 8.11427 | 8.69166 | +0.5774 |
| Effective substitutions / position | 9.18079 | 16.3546 | +7.174 |
| Expected unique mutations in 10 | 9.97672 | 9.99125 | +0.01453 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
