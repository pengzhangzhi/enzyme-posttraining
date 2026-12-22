# Run `bon_N10_eta20`

- objective: **best_of_n** (eta=20.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3d66226-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.684519 | +0.2914 |
| Mean expression (exact) | -0.779331 | -0.571233 | +0.2081 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53759 | +0.5327 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.496537 | +0.04316 |
| Joint entropy (nats) | 8.11427 | 6.5048 | -1.609 |
| Effective substitutions / position | 9.18079 | 1.8361 | -7.345 |
| Expected unique mutations in 10 | 9.97672 | 9.90947 | -0.06724 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
