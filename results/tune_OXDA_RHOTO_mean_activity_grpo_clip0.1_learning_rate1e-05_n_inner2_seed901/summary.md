# Run `tune_OXDA_RHOTO_mean_activity_grpo_clip0.1_learning_rate1e-05_n_inner2_seed901`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `6c0480b-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.107507 | +0.8684 |
| Mean expression (exact) | -0.779331 | -0.257117 | +0.5222 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.46164 | +0.4567 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.492673 | +0.03929 |
| Joint entropy (nats) | 8.11427 | 6.07554 | -2.039 |
| Effective substitutions / position | 9.18079 | 1.19528 | -7.986 |
| Expected unique mutations in 10 | 9.97672 | 9.88641 | -0.09031 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
