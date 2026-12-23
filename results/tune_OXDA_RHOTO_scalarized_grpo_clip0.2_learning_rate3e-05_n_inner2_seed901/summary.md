# Run `tune_OXDA_RHOTO_scalarized_grpo_clip0.2_learning_rate3e-05_n_inner2_seed901`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.165435 | +0.8105 |
| Mean expression (exact) | -0.779331 | -0.0192085 | +0.7601 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.48735 | +0.4824 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.503051 | +0.04967 |
| Joint entropy (nats) | 8.11427 | 5.99634 | -2.118 |
| Effective substitutions / position | 9.18079 | 1.10427 | -8.077 |
| Expected unique mutations in 10 | 9.97672 | 9.88252 | -0.0942 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
