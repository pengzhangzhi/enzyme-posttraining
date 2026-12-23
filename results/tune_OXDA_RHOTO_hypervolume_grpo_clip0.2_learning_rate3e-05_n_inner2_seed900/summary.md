# Run `tune_OXDA_RHOTO_hypervolume_grpo_clip0.2_learning_rate3e-05_n_inner2_seed900`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `68e65b9-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.708894 | +0.267 |
| Mean expression (exact) | -0.779331 | -0.487382 | +0.2919 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.5554 | +0.5505 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.512497 | +0.05912 |
| Joint entropy (nats) | 8.11427 | 6.55283 | -1.561 |
| Effective substitutions / position | 9.18079 | 1.92645 | -7.254 |
| Expected unique mutations in 10 | 9.97672 | 9.90927 | -0.06745 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
