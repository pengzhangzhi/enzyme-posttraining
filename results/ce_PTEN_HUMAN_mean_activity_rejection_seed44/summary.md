# Run `ce_PTEN_HUMAN_mean_activity_rejection_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -1.01227 | +0.634 |
| Mean expression (exact) | -2.71566 | -2.31575 | +0.3999 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.40189 | +0.5776 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.691975 | +0.04493 |
| Joint entropy (nats) | 8.28444 | 6.8005 | -1.484 |
| Effective substitutions / position | 9.83059 | 2.22903 | -7.602 |
| Expected unique mutations in 10 | 9.97942 | 9.92565 | -0.05377 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
