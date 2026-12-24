# Run `ce_VKOR1_HUMAN_hypervolume_dpo_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -1.34497 | +1.327 |
| Mean expression (exact) | -1.79121 | -0.593064 | +1.198 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.33851 | +0.9663 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.655587 | +0.07381 |
| Joint entropy (nats) | 7.47296 | 5.56584 | -1.907 |
| Effective substitutions / position | 10.7964 | 1.60334 | -9.193 |
| Expected unique mutations in 10 | 9.96325 | 9.78421 | -0.179 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
