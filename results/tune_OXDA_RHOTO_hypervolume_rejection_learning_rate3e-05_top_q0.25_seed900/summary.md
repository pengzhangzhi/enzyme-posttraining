# Run `tune_OXDA_RHOTO_hypervolume_rejection_learning_rate3e-05_top_q0.25_seed900`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `68e65b9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.579022 | +0.3969 |
| Mean expression (exact) | -0.779331 | -0.327237 | +0.4521 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.47159 | +0.4667 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.5002 | +0.04682 |
| Joint entropy (nats) | 8.11427 | 6.4735 | -1.641 |
| Effective substitutions / position | 9.18079 | 1.77953 | -7.401 |
| Expected unique mutations in 10 | 9.97672 | 9.90722 | -0.0695 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
