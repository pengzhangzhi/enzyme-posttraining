# Run `hv_eta10`

- objective: **hypervolume** (eta=10.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `5b404fa-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.681048 | +0.2948 |
| Mean expression (exact) | -0.779331 | -0.437249 | +0.3421 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.48314 | +0.4782 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.505176 | +0.0518 |
| Joint entropy (nats) | 8.11427 | 6.68402 | -1.43 |
| Effective substitutions / position | 9.18079 | 2.19651 | -6.984 |
| Expected unique mutations in 10 | 9.97672 | 9.91848 | -0.05824 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
