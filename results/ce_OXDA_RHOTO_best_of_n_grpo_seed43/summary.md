# Run `ce_OXDA_RHOTO_best_of_n_grpo_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.696648 | +0.2792 |
| Mean expression (exact) | -0.779331 | -0.757117 | +0.02221 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53322 | +0.5283 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.494447 | +0.04107 |
| Joint entropy (nats) | 8.11427 | 6.47444 | -1.64 |
| Effective substitutions / position | 9.18079 | 1.7812 | -7.4 |
| Expected unique mutations in 10 | 9.97672 | 9.9056 | -0.07111 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
