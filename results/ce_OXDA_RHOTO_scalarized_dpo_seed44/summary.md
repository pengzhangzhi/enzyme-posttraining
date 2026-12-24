# Run `ce_OXDA_RHOTO_scalarized_dpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.259099 | +0.7168 |
| Mean expression (exact) | -0.779331 | -0.108715 | +0.6706 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.43822 | +0.4333 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.495412 | +0.04203 |
| Joint entropy (nats) | 8.11427 | 6.3966 | -1.718 |
| Effective substitutions / position | 9.18079 | 1.64781 | -7.533 |
| Expected unique mutations in 10 | 9.97672 | 9.90349 | -0.07323 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
