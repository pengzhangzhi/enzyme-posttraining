# Run `eta3_best_of_n`

- objective: **best_of_n** (eta=3.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `6ac1426-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.796212 | +0.1797 |
| Mean expression (exact) | -0.779331 | -0.812739 | -0.03341 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.43763 | +0.4327 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.482766 | +0.02938 |
| Joint entropy (nats) | 8.11427 | 6.69634 | -1.418 |
| Effective substitutions / position | 9.18079 | 2.22372 | -6.957 |
| Expected unique mutations in 10 | 9.97672 | 9.91723 | -0.05948 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
