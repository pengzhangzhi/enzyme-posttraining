# Run `ce_OXDA_RHOTO_scalarized_grpo_seed43`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.159665 | +0.8162 |
| Mean expression (exact) | -0.779331 | -0.0308232 | +0.7485 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.41354 | +0.4086 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.494805 | +0.04142 |
| Joint entropy (nats) | 8.11427 | 6.027 | -2.087 |
| Effective substitutions / position | 9.18079 | 1.13865 | -8.042 |
| Expected unique mutations in 10 | 9.97672 | 9.88364 | -0.09308 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
