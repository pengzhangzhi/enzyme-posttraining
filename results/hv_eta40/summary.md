# Run `hv_eta40`

- objective: **hypervolume** (eta=40.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `5b404fa-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.559917 | +0.416 |
| Mean expression (exact) | -0.779331 | -0.30335 | +0.476 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55069 | +0.5458 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.510133 | +0.05675 |
| Joint entropy (nats) | 8.11427 | 6.3705 | -1.744 |
| Effective substitutions / position | 9.18079 | 1.60536 | -7.575 |
| Expected unique mutations in 10 | 9.97672 | 9.90147 | -0.07525 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
