# Run `hv_eta5`

- objective: **hypervolume** (eta=5.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `5b404fa-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.750689 | +0.2252 |
| Mean expression (exact) | -0.779331 | -0.611463 | +0.1679 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.43022 | +0.4253 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.494011 | +0.04063 |
| Joint entropy (nats) | 8.11427 | 6.73068 | -1.384 |
| Effective substitutions / position | 9.18079 | 2.30141 | -6.879 |
| Expected unique mutations in 10 | 9.97672 | 9.92095 | -0.05576 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
