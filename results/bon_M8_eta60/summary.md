# Run `bon_M8_eta60`

- objective: **best_of_n** (eta=60.0, N=10, M=8, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3d66226-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.552282 | +0.4236 |
| Mean expression (exact) | -0.779331 | -0.47542 | +0.3039 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.57211 | +0.5672 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.500079 | +0.0467 |
| Joint entropy (nats) | 8.11427 | 6.51131 | -1.603 |
| Effective substitutions / position | 9.18079 | 1.8481 | -7.333 |
| Expected unique mutations in 10 | 9.97672 | 9.9087 | -0.06801 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
