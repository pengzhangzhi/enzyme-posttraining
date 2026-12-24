# Run `ce_OXDA_RHOTO_best_of_n_grpo_n1_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.629339 | +0.3465 |
| Mean expression (exact) | -0.779331 | -0.573935 | +0.2054 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55906 | +0.5541 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.494138 | +0.04076 |
| Joint entropy (nats) | 8.11427 | 6.1283 | -1.986 |
| Effective substitutions / position | 9.18079 | 1.26005 | -7.921 |
| Expected unique mutations in 10 | 9.97672 | 9.88891 | -0.0878 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
