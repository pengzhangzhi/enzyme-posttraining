# Run `bon_eta100`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3a89f03-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.498886 | +0.477 |
| Mean expression (exact) | -0.779331 | -0.422189 | +0.3571 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.59222 | +0.5873 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.502824 | +0.04944 |
| Joint entropy (nats) | 8.11427 | 6.52946 | -1.585 |
| Effective substitutions / position | 9.18079 | 1.88194 | -7.299 |
| Expected unique mutations in 10 | 9.97672 | 9.91003 | -0.06668 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
