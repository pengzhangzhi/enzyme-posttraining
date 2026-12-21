# Run `pilot_scalarized`

- objective: **scalarized** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 100 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `b3df07c-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.869174 | +0.1067 |
| Mean expression (exact) | -0.779331 | -0.611964 | +0.1674 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.08285 | +0.07794 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.459627 | +0.006247 |
| Joint entropy (nats) | 8.11427 | 7.69199 | -0.4223 |
| Effective substitutions / position | 9.18079 | 6.01846 | -3.162 |
| Expected unique mutations in 10 | 9.97672 | 9.96117 | -0.01554 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
