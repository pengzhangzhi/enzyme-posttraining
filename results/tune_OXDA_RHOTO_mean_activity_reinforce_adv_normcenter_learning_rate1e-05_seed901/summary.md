# Run `tune_OXDA_RHOTO_mean_activity_reinforce_adv_normcenter_learning_rate1e-05_seed901`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.108407 | +0.8675 |
| Mean expression (exact) | -0.779331 | -0.231311 | +0.548 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53687 | +0.532 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.502133 | +0.04875 |
| Joint entropy (nats) | 8.11427 | 6.10113 | -2.013 |
| Effective substitutions / position | 9.18079 | 1.22626 | -7.955 |
| Expected unique mutations in 10 | 9.97672 | 9.8873 | -0.08942 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
