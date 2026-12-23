# Run `tune_OXDA_RHOTO_hypervolume_reinforce_adv_normcenter_learning_rate3e-05_seed901`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.604158 | +0.3717 |
| Mean expression (exact) | -0.779331 | -0.348757 | +0.4306 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53332 | +0.5284 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.509465 | +0.05608 |
| Joint entropy (nats) | 8.11427 | 6.13851 | -1.976 |
| Effective substitutions / position | 9.18079 | 1.27297 | -7.908 |
| Expected unique mutations in 10 | 9.97672 | 9.88952 | -0.0872 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
