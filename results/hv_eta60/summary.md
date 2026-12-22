# Run `hv_eta60`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3a89f03-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.554531 | +0.4214 |
| Mean expression (exact) | -0.779331 | -0.267077 | +0.5123 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.54937 | +0.5445 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.513565 | +0.06018 |
| Joint entropy (nats) | 8.11427 | 6.47483 | -1.639 |
| Effective substitutions / position | 9.18079 | 1.78189 | -7.399 |
| Expected unique mutations in 10 | 9.97672 | 9.90696 | -0.06975 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
