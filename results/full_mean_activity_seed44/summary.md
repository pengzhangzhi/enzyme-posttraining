# Run `full_mean_activity_seed44`

- objective: **mean_activity** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `a2e092b-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.583707 | +0.3922 |
| Mean expression (exact) | -0.779331 | -0.576066 | +0.2033 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.26222 | +0.2573 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.474892 | +0.02151 |
| Joint entropy (nats) | 8.11427 | 6.53313 | -1.581 |
| Effective substitutions / position | 9.18079 | 1.88886 | -7.292 |
| Expected unique mutations in 10 | 9.97672 | 9.91137 | -0.06535 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
