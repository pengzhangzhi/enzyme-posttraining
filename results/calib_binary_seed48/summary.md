# Run `calib_binary_seed48`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 48
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `0682d60dfe342fae...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.619365 | 0.898375 | +0.279 |
| Mean expression (exact) | -0.779331 | -0.547813 | +0.2315 |
| Expected best-of-10 activity (exact) | 0.999936 | 1 | +6.384e-05 |
| Expected hypervolume of 10 (MC) | 0.622334 | 0.635099 | +0.01277 |
| Joint entropy (nats) | 8.11427 | 6.34836 | -1.766 |
| Effective substitutions / position | 9.18079 | 1.57021 | -7.611 |
| Expected unique mutations in 10 | 9.97672 | 9.90014 | -0.07658 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
