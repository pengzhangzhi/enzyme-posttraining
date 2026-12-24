# Run `ce_VKOR1_HUMAN_hypervolume_rejection_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -2.01636 | +0.6552 |
| Mean expression (exact) | -1.79121 | -1.146 | +0.6452 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.4583 | +1.086 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.661617 | +0.07984 |
| Joint entropy (nats) | 7.47296 | 5.94235 | -1.531 |
| Effective substitutions / position | 10.7964 | 2.33638 | -8.46 |
| Expected unique mutations in 10 | 9.96325 | 9.82561 | -0.1376 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
