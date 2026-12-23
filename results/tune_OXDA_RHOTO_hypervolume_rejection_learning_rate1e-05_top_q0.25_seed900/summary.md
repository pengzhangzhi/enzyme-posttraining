# Run `tune_OXDA_RHOTO_hypervolume_rejection_learning_rate1e-05_top_q0.25_seed900`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `68e65b9-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.50842 | +0.4675 |
| Mean expression (exact) | -0.779331 | -0.275769 | +0.5036 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.4692 | +0.4643 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.502714 | +0.04933 |
| Joint entropy (nats) | 8.11427 | 6.63352 | -1.481 |
| Effective substitutions / position | 9.18079 | 2.08833 | -7.092 |
| Expected unique mutations in 10 | 9.97672 | 9.91499 | -0.06172 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
