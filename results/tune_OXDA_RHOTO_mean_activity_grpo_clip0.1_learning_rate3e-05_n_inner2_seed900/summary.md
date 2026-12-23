# Run `tune_OXDA_RHOTO_mean_activity_grpo_clip0.1_learning_rate3e-05_n_inner2_seed900`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `6c0480b-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.100063 | +0.8758 |
| Mean expression (exact) | -0.779331 | -0.269965 | +0.5094 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.49553 | +0.4906 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.495785 | +0.0424 |
| Joint entropy (nats) | 8.11427 | 6.02987 | -2.084 |
| Effective substitutions / position | 9.18079 | 1.14193 | -8.039 |
| Expected unique mutations in 10 | 9.97672 | 9.8839 | -0.09282 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
