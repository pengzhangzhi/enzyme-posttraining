# Run `calib_original_seed47`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 47
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `6210e86ccb2b2cdd...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.33572 | 0.816849 | +0.4811 |
| Mean expression (exact) | -0.779331 | -0.334686 | +0.4446 |
| Expected best-of-10 activity (exact) | 1.73393 | 2.00672 | +0.2728 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.488493 | +0.03511 |
| Joint entropy (nats) | 8.11427 | 6.31087 | -1.803 |
| Effective substitutions / position | 9.18079 | 1.51242 | -7.668 |
| Expected unique mutations in 10 | 9.97672 | 9.89838 | -0.07833 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
