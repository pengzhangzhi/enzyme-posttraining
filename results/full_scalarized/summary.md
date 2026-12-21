# Run `full_scalarized`

- objective: **scalarized** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `bae5da9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.557262 | +0.4186 |
| Mean expression (exact) | -0.779331 | -0.415184 | +0.3641 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.29054 | +0.2856 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.477009 | +0.02363 |
| Joint entropy (nats) | 8.11427 | 6.47887 | -1.635 |
| Effective substitutions / position | 9.18079 | 1.7891 | -7.392 |
| Expected unique mutations in 10 | 9.97672 | 9.90779 | -0.06892 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
