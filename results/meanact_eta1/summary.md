# Run `meanact_eta1`

- objective: **mean_activity** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `f5761f9-dirty`, GPU: NVIDIA RTX A5000

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -1.05349 | -0.0776 |
| Mean expression (exact) | -0.779331 | -0.888933 | -0.1096 |
| Expected best-of-10 activity (exact) | 1.00491 | 0.975631 | -0.02928 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.445896 | -0.007485 |
| Joint entropy (nats) | 8.11427 | 8.07729 | -0.03698 |
| Effective substitutions / position | 9.18079 | 8.8475 | -0.3333 |
| Expected unique mutations in 10 | 9.97672 | 9.97607 | -0.0006425 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
