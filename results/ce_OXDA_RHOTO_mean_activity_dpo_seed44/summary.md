# Run `ce_OXDA_RHOTO_mean_activity_dpo_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.271088 | +0.7048 |
| Mean expression (exact) | -0.779331 | -0.326008 | +0.4533 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.39289 | +0.388 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.489076 | +0.0357 |
| Joint entropy (nats) | 8.11427 | 6.38184 | -1.732 |
| Effective substitutions / position | 9.18079 | 1.62366 | -7.557 |
| Expected unique mutations in 10 | 9.97672 | 9.90213 | -0.07459 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
