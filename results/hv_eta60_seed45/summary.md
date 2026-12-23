# Run `hv_eta60_seed45`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 45
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `cd24b46-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.514146 | +0.4617 |
| Mean expression (exact) | -0.779331 | -0.287258 | +0.4921 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55424 | +0.5493 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.511497 | +0.05812 |
| Joint entropy (nats) | 8.11427 | 6.331 | -1.783 |
| Effective substitutions / position | 9.18079 | 1.54318 | -7.638 |
| Expected unique mutations in 10 | 9.97672 | 9.8991 | -0.07762 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
