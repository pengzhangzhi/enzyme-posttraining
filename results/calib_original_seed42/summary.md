# Run `calib_original_seed42`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `6210e86ccb2b2cdd...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.33572 | 0.837892 | +0.5022 |
| Mean expression (exact) | -0.779331 | -0.316393 | +0.4629 |
| Expected best-of-10 activity (exact) | 1.73393 | 2.01515 | +0.2812 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.489891 | +0.03651 |
| Joint entropy (nats) | 8.11427 | 6.34498 | -1.769 |
| Effective substitutions / position | 9.18079 | 1.56491 | -7.616 |
| Expected unique mutations in 10 | 9.97672 | 9.90031 | -0.0764 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
