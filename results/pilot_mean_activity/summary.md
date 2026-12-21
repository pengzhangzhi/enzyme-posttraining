# Run `pilot_mean_activity`

- objective: **mean_activity** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 100 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `b3df07c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.850264 | +0.1256 |
| Mean expression (exact) | -0.779331 | -0.662116 | +0.1172 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.05859 | +0.05368 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.457247 | +0.003866 |
| Joint entropy (nats) | 8.11427 | 7.59941 | -0.5149 |
| Effective substitutions / position | 9.18079 | 5.4863 | -3.694 |
| Expected unique mutations in 10 | 9.97672 | 9.95759 | -0.01913 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
