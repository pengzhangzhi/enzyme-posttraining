# Run `bon_eta60`

- objective: **best_of_n** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 2000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `8594946-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.467914 | +0.508 |
| Mean expression (exact) | -0.779331 | -0.438717 | +0.3406 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.58264 | +0.5777 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.501933 | +0.04855 |
| Joint entropy (nats) | 8.11427 | 6.12659 | -1.988 |
| Effective substitutions / position | 9.18079 | 1.25789 | -7.923 |
| Expected unique mutations in 10 | 9.97672 | 9.88873 | -0.08798 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
