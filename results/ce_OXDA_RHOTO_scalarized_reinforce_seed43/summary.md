# Run `ce_OXDA_RHOTO_scalarized_reinforce_seed43`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.12907 | +0.8468 |
| Mean expression (exact) | -0.779331 | -0.0108032 | +0.7685 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.4745 | +0.4696 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.501919 | +0.04854 |
| Joint entropy (nats) | 8.11427 | 5.97415 | -2.14 |
| Effective substitutions / position | 9.18079 | 1.08003 | -8.101 |
| Expected unique mutations in 10 | 9.97672 | 9.88065 | -0.09607 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
