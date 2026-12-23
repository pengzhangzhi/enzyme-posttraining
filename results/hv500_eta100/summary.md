# Run `hv500_eta100`

- objective: **hypervolume** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `0425fc6-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.49294 | +0.4829 |
| Mean expression (exact) | -0.779331 | -0.251427 | +0.5279 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.56344 | +0.5585 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.514385 | +0.061 |
| Joint entropy (nats) | 8.11427 | 6.48282 | -1.631 |
| Effective substitutions / position | 9.18079 | 1.79619 | -7.385 |
| Expected unique mutations in 10 | 9.97672 | 9.90674 | -0.06997 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
