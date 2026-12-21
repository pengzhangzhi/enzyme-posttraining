# Run `eta3_hypervolume`

- objective: **hypervolume** (eta=3.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `eb16db9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.854699 | +0.1212 |
| Mean expression (exact) | -0.779331 | -0.616555 | +0.1628 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.39929 | +0.3944 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.492693 | +0.03931 |
| Joint entropy (nats) | 8.11427 | 6.65665 | -1.458 |
| Effective substitutions / position | 9.18079 | 2.1372 | -7.044 |
| Expected unique mutations in 10 | 9.97672 | 9.91523 | -0.06149 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
