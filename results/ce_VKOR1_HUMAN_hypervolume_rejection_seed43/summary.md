# Run `ce_VKOR1_HUMAN_hypervolume_rejection_seed43`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -2.04869 | +0.6229 |
| Mean expression (exact) | -1.79121 | -1.1305 | +0.6607 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.46973 | +1.098 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.660914 | +0.07913 |
| Joint entropy (nats) | 7.47296 | 5.93253 | -1.54 |
| Effective substitutions / position | 10.7964 | 2.31355 | -8.483 |
| Expected unique mutations in 10 | 9.96325 | 9.82605 | -0.1372 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
