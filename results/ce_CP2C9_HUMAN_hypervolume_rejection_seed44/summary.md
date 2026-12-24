# Run `ce_CP2C9_HUMAN_hypervolume_rejection_seed44`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.19426 | +0.5389 |
| Mean expression (exact) | -2.00704 | -1.63067 | +0.3764 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.47022 | +0.8343 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.733073 | +0.04495 |
| Joint entropy (nats) | 8.11032 | 7.24527 | -0.8651 |
| Effective substitutions / position | 6.79317 | 2.86013 | -3.933 |
| Expected unique mutations in 10 | 9.97647 | 9.94904 | -0.02743 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
