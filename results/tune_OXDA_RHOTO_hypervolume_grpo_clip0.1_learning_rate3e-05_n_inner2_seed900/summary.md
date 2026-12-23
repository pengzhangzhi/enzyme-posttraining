# Run `tune_OXDA_RHOTO_hypervolume_grpo_clip0.1_learning_rate3e-05_n_inner2_seed900`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `68e65b9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.721415 | +0.2545 |
| Mean expression (exact) | -0.779331 | -0.525245 | +0.2541 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.5577 | +0.5528 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.51236 | +0.05898 |
| Joint entropy (nats) | 8.11427 | 6.73788 | -1.376 |
| Effective substitutions / position | 9.18079 | 2.31805 | -6.863 |
| Expected unique mutations in 10 | 9.97672 | 9.91741 | -0.0593 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
