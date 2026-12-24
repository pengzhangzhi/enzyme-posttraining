# Run `ce_OXDA_RHOTO_best_of_n_reinforce_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.57709 | +0.3988 |
| Mean expression (exact) | -0.779331 | -0.548959 | +0.2304 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.52146 | +0.5165 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.495065 | +0.04168 |
| Joint entropy (nats) | 8.11427 | 6.1751 | -1.939 |
| Effective substitutions / position | 9.18079 | 1.32041 | -7.86 |
| Expected unique mutations in 10 | 9.97672 | 9.89208 | -0.08464 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
