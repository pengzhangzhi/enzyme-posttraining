# Run `pref_eta200_seed45`

- objective: **preference_best_of_n** (eta=200.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 45
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `cd24b46-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.51547 | +0.4604 |
| Mean expression (exact) | -0.779331 | -0.238119 | +0.5412 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55873 | +0.5538 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.511769 | +0.05839 |
| Joint entropy (nats) | 8.11427 | 6.4464 | -1.668 |
| Effective substitutions / position | 9.18079 | 1.73194 | -7.449 |
| Expected unique mutations in 10 | 9.97672 | 9.90538 | -0.07133 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
