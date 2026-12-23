# Run `tune_OXDA_RHOTO_hypervolume_rejection_learning_rate3e-05_top_q0.25_seed901`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `68e65b9-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.569542 | +0.4063 |
| Mean expression (exact) | -0.779331 | -0.370261 | +0.4091 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.41942 | +0.4145 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.496561 | +0.04318 |
| Joint entropy (nats) | 8.11427 | 6.46622 | -1.648 |
| Effective substitutions / position | 9.18079 | 1.76661 | -7.414 |
| Expected unique mutations in 10 | 9.97672 | 9.90682 | -0.06989 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
