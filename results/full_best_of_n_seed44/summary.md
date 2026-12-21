# Run `full_best_of_n_seed44`

- objective: **best_of_n** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `a2e092b-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.893826 | +0.08206 |
| Mean expression (exact) | -0.779331 | -0.83316 | -0.05383 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.27744 | +0.2725 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.470623 | +0.01724 |
| Joint entropy (nats) | 8.11427 | 7.14651 | -0.9678 |
| Effective substitutions / position | 9.18079 | 3.48808 | -5.693 |
| Expected unique mutations in 10 | 9.97672 | 9.93885 | -0.03786 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
