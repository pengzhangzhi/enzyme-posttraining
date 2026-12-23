# Run `tune_OXDA_RHOTO_best_of_n_grpo_clip0.1_learning_rate3e-05_n_inner2_seed900`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.799688 | +0.1762 |
| Mean expression (exact) | -0.779331 | -0.781645 | -0.002314 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.54957 | +0.5447 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.495888 | +0.04251 |
| Joint entropy (nats) | 8.11427 | 6.87044 | -1.244 |
| Effective substitutions / position | 9.18079 | 2.64662 | -6.534 |
| Expected unique mutations in 10 | 9.97672 | 9.92273 | -0.05398 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
