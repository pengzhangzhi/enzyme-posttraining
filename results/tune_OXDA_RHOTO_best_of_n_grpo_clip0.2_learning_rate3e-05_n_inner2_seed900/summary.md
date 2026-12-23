# Run `tune_OXDA_RHOTO_best_of_n_grpo_clip0.2_learning_rate3e-05_n_inner2_seed900`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.728867 | +0.247 |
| Mean expression (exact) | -0.779331 | -0.747788 | +0.03154 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.57469 | +0.5698 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.495931 | +0.04255 |
| Joint entropy (nats) | 8.11427 | 6.61195 | -1.502 |
| Effective substitutions / position | 9.18079 | 2.04378 | -7.137 |
| Expected unique mutations in 10 | 9.97672 | 9.91122 | -0.0655 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
