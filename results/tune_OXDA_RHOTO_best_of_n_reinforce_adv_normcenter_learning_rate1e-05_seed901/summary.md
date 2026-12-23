# Run `tune_OXDA_RHOTO_best_of_n_reinforce_adv_normcenter_learning_rate1e-05_seed901`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.626067 | +0.3498 |
| Mean expression (exact) | -0.779331 | -0.595855 | +0.1835 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.54719 | +0.5423 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.496391 | +0.04301 |
| Joint entropy (nats) | 8.11427 | 6.56156 | -1.553 |
| Effective substitutions / position | 9.18079 | 1.94333 | -7.237 |
| Expected unique mutations in 10 | 9.97672 | 9.91116 | -0.06556 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
