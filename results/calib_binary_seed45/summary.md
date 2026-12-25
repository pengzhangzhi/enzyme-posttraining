# Run `calib_binary_seed45`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 45
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `0682d60dfe342fae...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.619365 | 0.896806 | +0.2774 |
| Mean expression (exact) | -0.779331 | -0.480924 | +0.2984 |
| Expected best-of-10 activity (exact) | 0.999936 | 1 | +6.384e-05 |
| Expected hypervolume of 10 (MC) | 0.622334 | 0.636801 | +0.01447 |
| Joint entropy (nats) | 8.11427 | 6.3445 | -1.77 |
| Effective substitutions / position | 9.18079 | 1.56415 | -7.617 |
| Expected unique mutations in 10 | 9.97672 | 9.89998 | -0.07673 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
