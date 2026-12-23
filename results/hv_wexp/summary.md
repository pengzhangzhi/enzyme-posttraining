# Run `hv_wexp`

- objective: **hypervolume** (eta=4.382, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `64e3f1c-dirty`, GPU: NVIDIA RTX A5000

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.82067 | +0.1552 |
| Mean expression (exact) | -0.779331 | -0.55666 | +0.2227 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.44274 | +0.4378 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.500973 | +0.04759 |
| Joint entropy (nats) | 8.11427 | 6.73618 | -1.378 |
| Effective substitutions / position | 9.18079 | 2.31411 | -6.867 |
| Expected unique mutations in 10 | 9.97672 | 9.91958 | -0.05713 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
