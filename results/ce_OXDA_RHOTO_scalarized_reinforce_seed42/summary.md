# Run `ce_OXDA_RHOTO_scalarized_reinforce_seed42`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.162135 | +0.8138 |
| Mean expression (exact) | -0.779331 | 0.00313408 | +0.7825 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.49557 | +0.4907 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.503431 | +0.05005 |
| Joint entropy (nats) | 8.11427 | 5.99881 | -2.115 |
| Effective substitutions / position | 9.18079 | 1.107 | -8.074 |
| Expected unique mutations in 10 | 9.97672 | 9.88218 | -0.09454 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
