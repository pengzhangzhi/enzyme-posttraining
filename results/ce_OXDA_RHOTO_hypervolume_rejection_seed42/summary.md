# Run `ce_OXDA_RHOTO_hypervolume_rejection_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.652963 | +0.3229 |
| Mean expression (exact) | -0.779331 | -0.445701 | +0.3336 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.51704 | +0.5121 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.508237 | +0.05486 |
| Joint entropy (nats) | 8.11427 | 6.93812 | -1.176 |
| Effective substitutions / position | 9.18079 | 2.83196 | -6.349 |
| Expected unique mutations in 10 | 9.97672 | 9.93024 | -0.04648 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
