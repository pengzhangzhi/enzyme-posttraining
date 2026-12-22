# Run `scal_eta60`

- objective: **scalarized** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `d7fb4e0-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.363927 | +0.612 |
| Mean expression (exact) | -0.779331 | -0.150564 | +0.6288 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.37849 | +0.3736 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.489462 | +0.03608 |
| Joint entropy (nats) | 8.11427 | 6.28984 | -1.824 |
| Effective substitutions / position | 9.18079 | 1.48096 | -7.7 |
| Expected unique mutations in 10 | 9.97672 | 9.89743 | -0.07928 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
