# Run `ce_OXDA_RHOTO_best_of_n_dpo_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.528159 | +0.4477 |
| Mean expression (exact) | -0.779331 | -0.51545 | +0.2639 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.47144 | +0.4665 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.491163 | +0.03778 |
| Joint entropy (nats) | 8.11427 | 6.35097 | -1.763 |
| Effective substitutions / position | 9.18079 | 1.57432 | -7.606 |
| Expected unique mutations in 10 | 9.97672 | 9.90164 | -0.07508 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
