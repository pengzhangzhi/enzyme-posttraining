# Run `ce_OXDA_RHOTO_hypervolume_grpo_seed44`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.631203 | +0.3447 |
| Mean expression (exact) | -0.779331 | -0.446721 | +0.3326 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55595 | +0.551 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.511754 | +0.05837 |
| Joint entropy (nats) | 8.11427 | 6.23377 | -1.881 |
| Effective substitutions / position | 9.18079 | 1.4002 | -7.781 |
| Expected unique mutations in 10 | 9.97672 | 9.89517 | -0.08154 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
