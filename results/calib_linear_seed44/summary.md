# Run `calib_linear_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `7ba537dfff1eabc7...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.223215 | 0.251376 | +0.02816 |
| Mean expression (exact) | -0.779331 | -0.348565 | +0.4308 |
| Expected best-of-10 activity (exact) | 0.307669 | 0.320294 | +0.01262 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.481449 | +0.02807 |
| Joint entropy (nats) | 8.11427 | 6.41899 | -1.695 |
| Effective substitutions / position | 9.18079 | 1.68513 | -7.496 |
| Expected unique mutations in 10 | 9.97672 | 9.90499 | -0.07173 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
