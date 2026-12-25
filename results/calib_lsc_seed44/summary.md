# Run `calib_lsc_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `61aa65f891f369ef...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -9.65916 | -6.11798 | +3.541 |
| Mean expression (exact) | -0.779331 | -0.35509 | +0.4242 |
| Expected best-of-10 activity (exact) | -0.84952 | -0.333262 | +0.5163 |
| Expected hypervolume of 10 (MC) | 0.613926 | 0.63608 | +0.02215 |
| Joint entropy (nats) | 8.11427 | 6.39045 | -1.724 |
| Effective substitutions / position | 9.18079 | 1.63771 | -7.543 |
| Expected unique mutations in 10 | 9.97672 | 9.90294 | -0.07378 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
